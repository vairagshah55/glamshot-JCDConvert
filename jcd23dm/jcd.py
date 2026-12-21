"""Structured reader for JewelCAD .jcd ("SILKIDEASIGN") scene files.

Worked out from real files; undocumented format, so every step is validated and the caller
falls back to the heuristic scanner (scan.py) when nothing is found.

Layout (little endian):
  node    = ':' u32 type, u16 state, u16 version, M(4x4 f32), u32, M(4x4 f32), body
  type 3  = surface: name, u32 n, n x (x,y,z,0) f32, u32 a, u32 b (a*b == n, a rows of b points),
            10 x u32 flags, i32 mirror, u16, i32
  type 2  = curve, type 0x20 = group
  type 0x63 = stone: name (its material), then a 4x4 placement matrix. The shape is not stored:
            it is JewelCAD's round brilliant with radius 1, girdle at z = 0 and table towards +z,
            placed by the matrix (row vectors, translation in the last row). A stone can be the
            cutter of a boolean group; it then cuts a gem-shaped seat.
  '%'     = closes the innermost open group
  group   = 3 matrices, then u16 kind: 2 = plain group (any number of children),
            4 = boolean "first child minus all the other children". Usually two children; a
            body cut by several cutters at once (a cutter and its mirror copy, say) has more.
            JewelCAD applies the subtraction only when it renders, so the file (and its IGES
            export) holds the cutter shapes as ordinary surfaces.
Points are stored in world coordinates. Surfaces are uniform cubic B-splines over the net:
  closed direction  -> periodic over the n points
  open direction    -> ends at the first/last point with zero curvature (phantom points), or
                       floats like a plain uniform spline when the end flag is set (the profile
                       then crosses the axis, used for pointed ends / poles)
Top-level nodes carry a state word; bit 1 marks objects JewelCAD does not show or export
(hidden copies kept in the file).
"""
from __future__ import annotations

import re
import struct
import numpy as np

from .iges import Model

MAGIC = b"SILKIDEA"
_HDR = re.compile(rb"\x3a[\x02\x03\x20\x63]\x00\x00\x00[\x00-\x07]\x00[\x00-\xff]\x00")
SURFACE, CURVE, GROUP, STONE = 3, 2, 0x20, 0x63
BOOL_SUBTRACT = 4
METAL, CUTTERS, CURVES = "Metal_Components", "Cutters", "Curves"


def _nodes(raw: bytes):
    out = []
    for m in _HDR.finditer(raw):
        o = m.start()
        if o + 141 > len(raw):
            continue
        M = np.frombuffer(raw, "<f4", 16, o + 9)
        if not (np.isfinite(M).all() and abs(M[15] - 1) < 1e-6 and abs(M[3]) < 1e-6 and abs(M[7]) < 1e-6):
            continue
        out.append({"o": o, "t": raw[o + 1], "state": raw[o + 5]})
    return out


def _name(raw, p):
    ln = struct.unpack_from("<I", raw, p)[0]
    if not 1 <= ln <= 32:
        raise ValueError("bad name length")
    return raw[p + 4 : p + 4 + ln].decode("ascii", "replace"), p + 4 + ln


def _body(raw, nd):
    """Parse the node body; returns the offset just past it."""
    p = nd["o"] + 9 + 64 + 4 + 64
    t = nd["t"]
    if t == GROUP:
        nd["kind"] = struct.unpack_from("<H", raw, p + 4 + 64)[0]
        nd["nchild"] = 0
        return p + 4 + 64
    nd["name"], p = _name(raw, p)
    if t == STONE:
        nd["matrix"] = np.frombuffer(raw, "<f4", 16, p).reshape(4, 4).astype(float)
        return p + 64
    n = struct.unpack_from("<I", raw, p)[0]
    if n > 200000 or p + 4 + n * 16 > len(raw):
        raise ValueError("bad point count")
    pts = np.frombuffer(raw, "<f4", n * 4, p + 4).reshape(n, 4)[:, :3].astype(float)
    p += 4 + n * 16
    if t == CURVE:
        nd["pts"] = pts
        nd["flags"] = struct.unpack_from("<4I", raw, p)
        return p + 16
    a, b = struct.unpack_from("<2I", raw, p)
    if a * b != n or min(a, b) < 2:
        raise ValueError("surface net size mismatch")
    nd["net"] = pts.reshape(a, b, 3)
    nd["flags"] = struct.unpack_from("<10I", raw, p + 8)
    return p + 8 + 40 + 4


def _direction(net, closed, float0, float1):
    """Control points + full uniform knot vector (len n+4) along axis 0 of the net, degree 3."""
    n = len(net)
    if closed and n >= 3:
        cv = np.concatenate([net[-1:], net, net[:2]])
    else:
        parts = [net]
        if not float0:  # curve starts exactly at the first point
            parts.insert(0, (2 * net[0] - net[1])[None])
        if not float1:
            parts.append((2 * net[-1] - net[-2])[None])
        cv = np.concatenate(parts)
    if len(cv) < 4:
        raise ValueError("too few control points")
    return cv, np.arange(len(cv) + 4, dtype=float)


def _curve(nd):
    pts = nd["pts"]
    f = nd.get("flags", (0, 0, 0, 8))
    if len(pts) == 2 and not f[2]:
        return ("poly", pts)
    try:
        cv, ku = _direction(pts, f[2], f[0], f[1])
        return ("ncurve", 3, cv, np.ones(len(cv)), list(ku))
    except ValueError:
        return ("poly", pts)


def _surface(nd):
    f = nd["flags"]
    cu, ku = _direction(nd["net"], f[2], f[0], f[1])
    cv, kv = _direction(cu.transpose(1, 0, 2), f[7], f[5], f[6])
    ctrl = cv.transpose(1, 0, 2)
    return ("nsurf", 3, 3, ctrl, np.ones(ctrl.shape[:2]), list(ku), list(kv))


# Round brilliant, radius 1, girdle centred on z = 0. JewelCAD's own facet table is not in the
# file, so standard proportions are used: table 56 %, crown 15 %, girdle 2.5 %, pavilion 43 %.
_TABLE_R, _TABLE_Z, _GIRDLE_Z, _CULET_Z = 0.56, 0.325, 0.025, -0.885


def stone_mesh(matrix):
    """Closed, outward facing triangle mesh (V, F) of a round brilliant placed by a .jcd stone matrix."""
    a8 = np.arange(8) * np.pi / 4
    a8h = a8 + np.pi / 8
    a16 = np.arange(16) * np.pi / 8

    def ring(ang, r, z):
        return np.stack([r * np.cos(ang), r * np.sin(ang), np.full(len(ang), z)], 1)

    V = np.vstack([
        ring(a8, _TABLE_R, _TABLE_Z),  # 0..7   table corners
        ring(a8h, 0.80, 0.185),  # 8..15  where star, bezel and upper girdle facets meet
        ring(a16, 1.0, _GIRDLE_Z),  # 16..31 girdle, upper edge
        ring(a16, 1.0, -_GIRDLE_Z),  # 32..47 girdle, lower edge
        ring(a8h, 0.24, -0.70),  # 48..55 where pavilion mains and lower girdle facets meet
        [[0, 0, _TABLE_Z], [0, 0, _CULET_Z]],  # 56 table centre, 57 culet
    ])
    F = []
    for k in range(8):
        k1, km = (k + 1) % 8, (k - 1) % 8
        T, T1, C, Cm = k, k1, 8 + k, 8 + km
        g0, g1, g2 = 16 + 2 * k, 16 + 2 * k + 1, 16 + (2 * k + 2) % 16
        l0, l1, l2 = g0 + 16, g1 + 16, g2 + 16
        P, Pm = 48 + k, 48 + km
        F += [(56, T, T1), (T, C, T1),  # table, star
              (T, Cm, g0), (T, g0, C),  # bezel (kite)
              (C, g0, g1), (C, g1, g2),  # upper girdle
              (g0, l0, l1), (g0, l1, g1), (g1, l1, l2), (g1, l2, g2),  # girdle band
              (P, l1, l0), (P, l2, l1),  # lower girdle
              (57, P, l0), (57, l0, Pm)]  # pavilion main (kite)
    F = np.array(F)
    M = np.asarray(matrix, float)
    V = V @ M[:3, :3] + M[3, :3]
    if np.linalg.det(M[:3, :3]) < 0:  # mirrored placement turns the mesh inside out
        F = F[:, ::-1]
    return V, F


def stone_nurbs(matrix):
    """The stone as one closed NURBS surface of revolution (round outline, no facets), as an item tuple.

    Used where a stone is a cutter: Rhino needs a NURBS solid to subtract, and a round seat is what
    a stone cuts.
    """
    prof = np.array([[0, _TABLE_Z], [_TABLE_R, _TABLE_Z], [1, _GIRDLE_Z], [1, -_GIRDLE_Z], [0, _CULET_Z]])
    circ = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]], float)
    wv = np.array([1, np.sqrt(0.5)] * 4 + [1])
    ctrl = np.empty((5, 9, 3))
    ctrl[:, :, 0] = prof[:, :1] * circ[None, :, 0]
    ctrl[:, :, 1] = prof[:, :1] * circ[None, :, 1]
    ctrl[:, :, 2] = prof[:, 1:]
    M = np.asarray(matrix, float)
    ctrl = ctrl @ M[:3, :3] + M[3, :3]
    return ("nsurf", 1, 2, ctrl, np.tile(wv, (5, 1)), [0, 0, 1, 2, 3, 4, 4],
            [0, 0, 0, .25, .25, .5, .5, .75, .75, 1, 1, 1])


def read_jcd(raw: bytes) -> Model | None:
    """-> Model with the visible surfaces as exact NURBS, or None if this is not a readable scene."""
    if not raw.startswith(MAGIC):
        return None
    nodes = _nodes(raw)
    stack, tops = [], []
    for i, nd in enumerate(nodes):
        nd["top"] = stack[0] if stack else nd
        nd["cut"] = False
        if stack:
            par = stack[-1]
            par["nchild"] += 1
            par.setdefault("kids", []).append(nd)
            nd["cut"] = par["cut"] or (par.get("kind") == BOOL_SUBTRACT and par["nchild"] >= 2)
        else:
            tops.append(nd)
        try:
            end = _body(raw, nd)
        except (ValueError, struct.error):
            nd["bad"] = True
            continue
        nxt = nodes[i + 1]["o"] if i + 1 < len(nodes) else len(raw)
        if nd["t"] == GROUP:
            stack.append(nd)
        else:
            for _ in range(min(raw[end:nxt].count(b"%"), len(stack))):
                stack.pop()
    surfs = [nd for nd in nodes if nd["t"] == SURFACE and "net" in nd]
    if not surfs:
        return None
    visible = [nd for nd in surfs if not nd["top"]["state"] & 2]
    model = Model()
    if not visible:  # unknown state coding: better to show everything than nothing
        visible = surfs
        model.notes.append("could not tell hidden objects apart; all surfaces included")
    for nd in visible:
        try:
            model.items.append(_surface(nd))
            model.layers.append(CUTTERS if nd["cut"] else METAL)
            nd["item"] = len(model.items) - 1
        except ValueError as ex:
            model.notes.append(f"one surface skipped: {ex}")

    cutters = 0
    for nd in nodes:
        if nd["t"] != STONE or "matrix" not in nd:
            continue
        if nd["top"]["state"] & 2 and visible is not surfs:
            continue  # hidden, like the surfaces of hidden objects
        if not nd["cut"]:
            continue  # standalone gems are not reconstructed; reviewer places gems in Rhino
        try:
            mesh = stone_mesh(nd["matrix"])
        except (ValueError, np.linalg.LinAlgError):
            continue
        nd["mesh"] = mesh
        cutters += 1
        model.items.append(stone_nurbs(nd["matrix"]))
        model.layers.append(CUTTERS)
        nd["item"] = len(model.items) - 1

    curves = 0
    for nd in nodes:
        if nd["t"] != CURVE or "pts" not in nd:
            continue
        if nd["top"]["state"] & 2 and visible is not surfs:
            continue
        model.items.append(_curve(nd))
        model.layers.append(CURVES)
        curves += 1

    def expr(nd):  # boolean tree over item indexes, see solid.cut
        if nd["t"] == SURFACE:
            return ("s", nd["item"]) if "item" in nd else None
        if nd["t"] == STONE:
            return ("g", nd["mesh"], nd["item"]) if "mesh" in nd else None
        if nd["t"] != GROUP:
            return None
        kids = [expr(k) for k in nd.get("kids", [])]
        if nd.get("kind") == BOOL_SUBTRACT and len(kids) == 2:
            return ("d", kids[0], kids[1])
        if nd.get("kind") == BOOL_SUBTRACT and len(kids) > 2:  # one body, several cutters
            return ("d", kids[0], ("u", [k for k in kids[1:] if k is not None]))
        return ("u", [k for k in kids if k is not None])

    model.tree = [e for e in (expr(nd) for nd in tops if not nd["state"] & 2 or visible is surfs) if e is not None]

    def tag(e, path):  # where each shape sits in the tree; written into the .3dm for the Rhino cut script
        if e is None:
            return
        if e[0] == "s":
            model.paths[e[1]] = path
        elif e[0] == "g":
            model.paths[e[2]] = path
        elif e[0] == "u":
            for k, kid in enumerate(e[1]):
                tag(kid, f"{path}/u{k}")
        else:
            tag(e[1], path + "/a")
            tag(e[2], path + "/b")

    for n, e in enumerate(model.tree):
        tag(e, f"t{n}")
    model.counts[128] = len(model.items) - curves
    if curves:
        model.counts[126] = curves
    hidden = len(surfs) - len(visible)
    if hidden:
        model.notes.append(f"{hidden} hidden surfaces in the file left out (same as JewelCAD's own IGES export)")
    if cutters:
        model.notes.append(f"{cutters} stone-shaped cutters found: each cuts a gem seat into the metal")
    multi = sum(1 for nd in nodes if nd["t"] == GROUP and nd.get("kind") == BOOL_SUBTRACT and nd["nchild"] > 2
                and not (nd["top"]["state"] & 2 and visible is not surfs))
    if multi:
        model.notes.append(f"{multi} boolean groups have more than one cutter: every shape after the first is subtracted")
    odd = sorted({nd["kind"] for nd in nodes if nd["t"] == GROUP and nd.get("kind") not in (2, BOOL_SUBTRACT)
                  and not (nd["top"]["state"] & 2 and visible is not surfs)})
    if odd:  # only kinds 2 and 4 have been seen so far; say so instead of guessing silently
        model.notes.append("this file uses group types not seen before (" + ", ".join(map(str, odd))
                           + "); their parts are joined, so compare the preview with JewelCAD")
    bad = sum(1 for nd in nodes if nd.get("bad"))
    if bad:
        model.notes.append(f"{bad} records could not be read")
    return model if model.items else None
