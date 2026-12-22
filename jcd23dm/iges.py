"""Minimal IGES (.igs/.iges) reader -> Rhino .3dm.

Supported entities:  100 arc, 102 composite curve, 106 polyline (forms 11/12/63),
110 line, 116 point, 124 transformation, 126 NURBS curve, 128 NURBS surface,
143/144 bounded/trimmed surface (the underlying surface is used, trims are IGNORED).
Everything else (solids, 118/120/122 surfaces, annotations ...) is counted and skipped.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import rhino3dm

from . import RHINO_FILE_VERSION

UNITS = {
    1: rhino3dm.UnitSystem.Inches, 2: rhino3dm.UnitSystem.Millimeters, 4: rhino3dm.UnitSystem.Feet,
    6: rhino3dm.UnitSystem.Meters, 7: rhino3dm.UnitSystem.Kilometers, 10: rhino3dm.UnitSystem.Centimeters,
}
LAYER_COLORS = {
    "Final_Solid": (224, 169, 58, 255),
    "Metal_Components": (224, 169, 58, 255),
    "Metal": (224, 169, 58, 255),
    "Cutters": (214, 69, 65, 255),
    "Curves": (90, 130, 200, 255),
    "Stones": (70, 160, 230, 255),
}
NAMES = {100: "arc", 102: "composite curve", 106: "polyline", 110: "line", 116: "point", 126: "NURBS curve",
         128: "NURBS surface", 143: "bounded surface", 144: "trimmed surface"}


@dataclass
class Model:
    items: list = field(default_factory=list)  # tuples, see _emit
    counts: Counter = field(default_factory=Counter)  # entity type -> converted
    skipped: Counter = field(default_factory=Counter)  # entity type -> skipped
    notes: list = field(default_factory=list)
    units: int = 2
    layers: list = field(default_factory=list)  # optional layer name per item (same length as items)
    tree: list = field(default_factory=list)  # optional boolean tree over item indexes (see solid.cut)
    cut_mesh: list | None = None  # optional [(V, F), ...]: metal with the cutters subtracted, one mesh per object
    nurbs: list | None = None  # optional nurbscut.cut() result: the same cut as NURBS polysurfaces (Breps)
    components: list | None = None  # optional nurbscut.cut_components() result: closed component Breps
    extra: list = field(default_factory=list)  # optional meshes (layer, name, V, F): stones
    paths: dict = field(default_factory=dict)  # optional item index -> place in the boolean tree ("t0/a/u1")


# ---------------------------------------------------------------- parsing
def _num(s: str) -> float:
    return float(s.strip().replace("D", "E").replace("d", "e"))


def _tokens(s: str, pd: str, rd: str):
    """Split an IGES free-format record (handles Hollerith strings)."""
    out, cur, i = [], "", 0
    while i < len(s):
        c = s[i]
        if cur.strip() == "" and c.isdigit():
            m = re.match(r"\s*(\d+)H", s[i:])
            if m:
                n = int(m.group(1))
                start = i + m.end()
                out.append(s[start : start + n])
                i = start + n
                cur = "\0"  # field already consumed; wait for delimiter
                continue
        if c == pd:
            out.append(cur) if cur != "\0" else None
            cur = ""
        elif c == rd:
            out.append(cur) if cur != "\0" else None
            return out
        elif cur != "\0":
            cur += c
        i += 1
    if cur not in ("", "\0"):
        out.append(cur)
    return out


def _global(s: str):
    pd, i = ",", 0
    if s.startswith("1H"):
        pd, i = s[2], 4
    elif s.startswith(","):
        i = 1
    rd = ";"
    if s[i : i + 2] == "1H":
        rd, i = s[i + 2], i + 4
    elif s[i : i + 1] == pd:
        i += 1
    return pd, rd, _tokens(s[i:], pd, rd)


def parse(text: str) -> Model:
    lines = text.replace("\r", "").split("\n")
    sec = {"S": [], "G": [], "D": [], "P": []}
    for ln in lines:
        if len(ln) >= 73 and ln[72] in sec:
            sec[ln[72]].append(ln)
    if not sec["D"] or not sec["P"]:
        raise ValueError("not an IGES file (no D/P sections found)")
    pd, rd, g = _global("".join(l[:72] for l in sec["G"]).strip())
    model = Model()
    try:
        model.units = int(g[11])
    except (IndexError, ValueError):
        pass
    plines = [l[:64] for l in sec["P"]]

    ents = {}
    for k in range(0, len(sec["D"]) - 1, 2):
        a, b = sec["D"][k], sec["D"][k + 1]
        f = lambda s, n: s[n * 8 : n * 8 + 8].strip()  # noqa: E731
        try:
            status = f(a, 8).rjust(8, "0")
            e = dict(
                type=int(f(a, 0)), pp=int(f(a, 1)), xf=int(f(a, 6) or 0), form=int(f(b, 4) or 0),
                cnt=int(f(b, 3) or 1), sub=int(status[2:4] or 0), use=int(status[4:6] or 0),
            )
        except ValueError:
            continue
        txt = "".join(plines[e["pp"] - 1 : e["pp"] - 1 + e["cnt"]])
        tk = _tokens(txt, pd, rd)
        e["p"] = tk[1:] if tk else []
        ents[k + 1] = e

    xf_cache = {}

    def xform(de):
        """Return (R 3x3, T) for transformation entity pointer, resolving chains."""
        if not de:
            return None
        if de in xf_cache:
            return xf_cache[de]
        e = ents.get(de)
        if not e or e["type"] != 124:
            return None
        v = [_num(x) for x in e["p"][:12]]
        R = np.array([[v[0], v[1], v[2]], [v[4], v[5], v[6]], [v[8], v[9], v[10]]])
        T = np.array([v[3], v[7], v[11]])
        parent = xform(e["xf"])
        if parent:
            R, T = parent[0] @ R, parent[0] @ T + parent[1]
        xf_cache[de] = (R, T)
        return xf_cache[de]

    def apply(pts, de):
        t = xform(de)
        pts = np.asarray(pts, dtype=float)
        return pts if t is None else pts @ t[0].T + t[1]

    consumed: set[int] = set()

    def build(de, as_child=False):
        """Return list of geometry tuples for entity de."""
        e = ents.get(de)
        if e is None:
            return []
        t, p = e["type"], e["p"]
        try:
            if t == 110:
                v = [_num(x) for x in p[:6]]
                return [("poly", apply([v[:3], v[3:6]], e["xf"]))]
            if t == 100:
                zt, x1, y1, x2, y2, x3, y3 = [_num(x) for x in p[:7]]
                c, s, en = np.array([x1, y1]), np.array([x2, y2]), np.array([x3, y3])
                r = float(np.linalg.norm(s - c))
                a0 = math.atan2(s[1] - c[1], s[0] - c[0])
                a1 = math.atan2(en[1] - c[1], en[0] - c[0])
                sweep = (a1 - a0) % (2 * math.pi)
                full = sweep < 1e-9
                if full:
                    sweep = 2 * math.pi
                P = lambda ang: [c[0] + r * math.cos(ang), c[1] + r * math.sin(ang), zt]  # noqa: E731
                angs = (0, 2 * math.pi / 3, 4 * math.pi / 3) if full else (0, sweep / 2, sweep)
                three = apply([P(a0 + t) for t in angs], e["xf"])
                return [("arc", three, full)]
            if t == 106 and e["form"] in (11, 12, 63, 1, 2, 3):
                ip, n = int(_num(p[0])), int(_num(p[1]))
                vals = [_num(x) for x in p[2:]]
                if ip == 1:
                    zt = vals[0]
                    pts = [[vals[1 + 2 * i], vals[2 + 2 * i], zt] for i in range(n)]
                elif ip == 2:
                    pts = [vals[3 * i : 3 * i + 3] for i in range(n)]
                else:
                    pts = [vals[6 * i : 6 * i + 3] for i in range(n)]
                if e["form"] in (11, 12, 63) or ip:
                    return [("poly", apply(pts, e["xf"]))]
            if t == 116:
                return [("point", apply([[_num(x) for x in p[:3]]], e["xf"])[0])]
            if t == 126:
                K, M = int(_num(p[0])), int(_num(p[1]))
                n = K + 1
                o = 6
                knots = [_num(x) for x in p[o : o + K + M + 2]]
                o += K + M + 2
                w = np.array([_num(x) for x in p[o : o + n]])
                o += n
                ctrl = np.array([_num(x) for x in p[o : o + 3 * n]]).reshape(n, 3)
                return [("ncurve", M, apply(ctrl, e["xf"]), w, knots)]
            if t == 128:
                K1, K2, M1, M2 = (int(_num(x)) for x in p[:4])
                nu, nv = K1 + 1, K2 + 1
                o = 9
                ku = [_num(x) for x in p[o : o + K1 + M1 + 2]]
                o += K1 + M1 + 2
                kv = [_num(x) for x in p[o : o + K2 + M2 + 2]]
                o += K2 + M2 + 2
                w = np.array([_num(x) for x in p[o : o + nu * nv]]).reshape(nv, nu).T
                o += nu * nv
                c = np.array([_num(x) for x in p[o : o + 3 * nu * nv]]).reshape(nv, nu, 3).transpose(1, 0, 2)
                c = apply(c.reshape(-1, 3), e["xf"]).reshape(nu, nv, 3)
                return [("nsurf", M1, M2, c, w, ku, kv)]
            if t == 102:
                out = []
                for ptr in p[1 : 1 + int(_num(p[0]))]:
                    consumed.add(int(_num(ptr)))
                    out += build(int(_num(ptr)), True)
                return out
            if t in (143, 144):
                ptr = int(_num(p[0] if t == 144 else p[1]))
                consumed.add(ptr)
                model.notes.append("trimmed/bounded surface: trims ignored, full underlying surface used")
                return build(ptr, True)
        except (ValueError, IndexError) as ex:
            model.notes.append(f"entity {de} (type {t}) could not be read: {ex}")
            return []
        return None  # unsupported

    # first pass finds entities consumed by composites/trimmed surfaces
    results = {}
    for de, e in ents.items():
        if e["type"] in (102, 143, 144):
            results[de] = build(de)
    for de, e in ents.items():
        if de in results:
            geo = results[de]
        elif e["type"] == 124 or e["use"] == 5:  # transforms, parametric-space curves
            continue
        else:
            geo = build(de)
        if geo is None:
            model.skipped[e["type"]] += 1
            continue
        if de in consumed or (e["sub"] in (1, 3) and e["type"] not in (102, 143, 144)):
            continue
        if geo:
            model.counts[e["type"]] += 1
        model.items += geo
    return model


def read_iges(path: str) -> Model:
    with open(path, "r", encoding="latin-1") as fh:
        return parse(fh.read())


# ---------------------------------------------------------------- Rhino output
def _nurbs_curve(deg, ctrl, w, knots):
    n = len(ctrl)
    rational = not np.allclose(w, 1.0)
    nc = rhino3dm.NurbsCurve(3, rational, deg + 1, n)
    for i in range(n):
        nc.Points[i] = rhino3dm.Point4d(*(ctrl[i] * w[i]), w[i])
    k = knots[1:-1]
    if len(k) != len(nc.Knots):
        raise ValueError("knot vector length mismatch")
    for i, v in enumerate(k):
        nc.Knots[i] = v
    return nc


def _nurbs_surface(du, dv, ctrl, w, ku, kv):
    nu, nv = ctrl.shape[:2]
    rational = not np.allclose(w, 1.0)
    ns = rhino3dm.NurbsSurface.Create(3, rational, du + 1, dv + 1, nu, nv)
    for i in range(nu):
        for j in range(nv):
            ns.Points[i, j] = rhino3dm.Point4d(*(ctrl[i, j] * w[i, j]), w[i, j])
    for kk, tgt in ((ku[1:-1], ns.KnotsU), (kv[1:-1], ns.KnotsV)):
        if len(kk) != len(tgt):
            raise ValueError("knot vector length mismatch")
        for i, v in enumerate(kk):
            tgt[i] = v
    return ns


def _circle_nurbs(three):
    """Exact rational quadratic NURBS circle through three points of the circle (any orientation)."""
    a, b, c = (np.asarray(q, float) for q in three)
    ab, ac = b - a, c - a
    nrm = np.cross(ab, ac)
    cen = a + np.linalg.solve(np.array([ab, ac, nrm]), np.array([ab @ ab / 2, ac @ ac / 2, 0.0]))
    u = a - cen
    v = np.cross(nrm / np.linalg.norm(nrm), u)
    ctrl = np.array([cen + u, cen + u + v, cen + v, cen - u + v, cen - u, cen - u - v, cen - v, cen + u - v, cen + u])
    w = np.array([1, math.sqrt(2) / 2] * 4 + [1])
    knots = [0, 0, 0, .25, .25, .5, .5, .75, .75, 1, 1, 1]
    return _nurbs_curve(2, ctrl, w, knots)


def to_3dm(model: Model, path: str, version: int | None = None) -> None:
    if version is None:
        version = RHINO_FILE_VERSION
    f = rhino3dm.File3dm()
    f.Settings.ModelUnitSystem = UNITS.get(model.units, rhino3dm.UnitSystem.Millimeters)
    f.Settings.ModelAbsoluteTolerance = 0.001
    f.Settings.ModelRelativeTolerance = 0.01
    f.Settings.ModelAngleToleranceRadians = math.radians(1.0)
    layer_ix = {}
    breps = [r for r in (model.nurbs or []) if r.get("ok") and r.get("brep") is not None]
    comp_breps = [r for r in (model.components or []) if r.get("ok") and r.get("brep") is not None]
    if breps:
        lyr = rhino3dm.Layer()
        lyr.Name = "Final_Solid"
        lyr.Color = LAYER_COLORS["Final_Solid"]
        lyr.Visible = True
        lyr.SetPersistentVisibility(True)
        attr = rhino3dm.ObjectAttributes()
        attr.LayerIndex = f.Layers.Add(lyr)
        attr.Visible = True
        for k, r in enumerate(breps):
            attr.Name = f"polysurface {k + 1}"
            f.Objects.AddBrep(r["brep"], attr)
    names = list(model.layers) if len(model.layers) == len(model.items) else []
    layer_vis = {}
    all_layer_names = list(dict.fromkeys(names + [x[0] for x in model.extra]))
    if comp_breps and "Metal_Components" not in all_layer_names:
        all_layer_names.append("Metal_Components")
    for name in all_layer_names:
        lyr = rhino3dm.Layer()
        lyr.Name = name
        lyr.Color = LAYER_COLORS.get(name, (128, 128, 128, 255))
        vis = not (name in ("Cutters", "Curves") or (bool(breps) and name in ("Metal_Components", "Metal")))
        lyr.Visible = vis
        lyr.SetPersistentVisibility(vis)
        layer_vis[name] = vis
        layer_ix[name] = f.Layers.Add(lyr)
    if comp_breps:
        mc_vis = layer_vis.get("Metal_Components", False)
        for r in comp_breps:
            attr = rhino3dm.ObjectAttributes()
            attr.LayerIndex = layer_ix["Metal_Components"]
            attr.Visible = mc_vis
            attr.Name = r.get("name", "Component")
            if r.get("path"):
                attr.SetUserString("jcd_component", r["path"])
            f.Objects.AddBrep(r["brep"], attr)
    for name, label, v, fc in model.extra:
        from .writer import mesh_to_rhino
        attr = rhino3dm.ObjectAttributes()
        attr.LayerIndex = layer_ix[name]
        attr.Visible = layer_vis.get(name, True)
        attr.Name = label
        f.Objects.AddMesh(mesh_to_rhino(v, fc), attr)
    for n, it in enumerate(model.items):
        kind = it[0]
        attr = rhino3dm.ObjectAttributes()
        if names:
            lname = model.layers[n]
            if comp_breps and lname in ("Metal_Components", "Metal"):
                continue  # replaced by closed component Breps on Metal_Components
            attr.LayerIndex = layer_ix[lname]
            # Mirror hidden-layer state onto ObjectAttributes.Visible so viewers that ignore
            # Layer.Visible keep only Final_Solid visible. In Rhino, unhiding those layers
            # also requires running Show.
            attr.Visible = layer_vis.get(lname, True)
        if kind == "poly":
            pl = rhino3dm.Point3dList()
            for x, y, z in it[1]:
                pl.Add(float(x), float(y), float(z))
            f.Objects.AddCurve(rhino3dm.PolylineCurve(pl), attr)
        elif kind == "arc":
            P = [rhino3dm.Point3d(*map(float, q)) for q in it[1]]
            if it[2]:
                f.Objects.AddCurve(_circle_nurbs(it[1]), attr)
            else:
                f.Objects.AddCurve(rhino3dm.NurbsCurve.CreateFromArc(rhino3dm.Arc(P[0], P[1], P[2])), attr)
        elif kind == "point":
            f.Objects.AddPoint(rhino3dm.Point3d(*map(float, it[1])), attr)
        elif kind == "ncurve":
            f.Objects.AddCurve(_nurbs_curve(*it[1:]), attr)
        elif kind == "nsurf":
            if n in model.paths:
                # A shape of the JewelCAD boolean tree: written as a closed solid (flat end caps built
                # in) and tagged, so the Rhino script static/jcd_cut_rhino.py can cut real polysurfaces.
                from .solid import closed_item
                attr.Name = f"jcd {n + 1}"
                attr.SetUserString("jcd", model.paths[n])
                try:
                    ns = _nurbs_surface(*closed_item(it)[1:])
                    if ns.IsValid:
                        f.Objects.AddSurface(ns, attr)
                        continue
                except ValueError:
                    pass
            f.Objects.AddSurface(_nurbs_surface(*it[1:]), attr)
    if not f.Write(path, version):
        raise IOError(f"could not write {path}")


# ---------------------------------------------------------------- preview sampling
def _basis(n, p, U, ts):
    """B-spline basis matrix (len(ts), n) for degree p, knot vector U (len n+p+1)."""
    U = np.asarray(U, float)
    ts = np.clip(np.asarray(ts, float), U[p], U[n])
    N = np.zeros((len(ts), len(U) - 1))
    for i in range(len(U) - 1):
        N[:, i] = ((U[i] <= ts) & (ts < U[i + 1])).astype(float)
    last = np.flatnonzero(U[:-1] < U[1:])
    if len(last):  # include right end point
        end = ts >= U[n]
        N[end] = 0.0  # unclamped knots: the span after U[n] would otherwise count twice
        N[end, last[last < n].max() if (last < n).any() else last.max()] = 1.0
    for d in range(1, p + 1):
        M = np.zeros((len(ts), len(U) - 1 - d))
        for i in range(len(U) - 1 - d):
            a = U[i + d] - U[i]
            b = U[i + d + 1] - U[i + 1]
            if a > 0:
                M[:, i] += (ts - U[i]) / a * N[:, i]
            if b > 0:
                M[:, i] += (U[i + d + 1] - ts) / b * N[:, i + 1]
        N = M
    return N[:, :n]


def _eval_curve(deg, ctrl, w, knots, count=48):
    n = len(ctrl)
    ts = np.linspace(knots[deg], knots[n], count)
    B = _basis(n, deg, knots, ts) * w
    return (B @ ctrl) / B.sum(1, keepdims=True)


def _eval_surface(du, dv, ctrl, w, ku, kv, count=18):
    nu, nv = ctrl.shape[:2]
    us = np.linspace(ku[du], ku[nu], count)
    vs = np.linspace(kv[dv], kv[nv], count)
    Bu, Bv = _basis(nu, du, ku, us), _basis(nv, dv, kv, vs)
    num = np.einsum("ai,bj,ijk->abk", Bu, Bv, ctrl * w[..., None])
    den = np.einsum("ai,bj,ij->ab", Bu, Bv, w)
    return num / den[..., None]


def preview(model: Model, max_tris: int = 60000):
    """-> (vertices (n,3), faces (m,3) int, lines [[start,count],...]) for the browser preview."""
    V, F, L = [], [], []
    nv = 0
    nsurf = sum(1 for it in model.items if it[0] == "nsurf")
    grid = int(min(18, max(4, math.sqrt(max_tris / (2 * max(nsurf, 1))) + 1)))
    meshes = []
    polylines = []
    for it in model.items:
        k = it[0]
        try:
            if k == "poly":
                polylines.append(np.asarray(it[1]))
            elif k == "arc":
                a, b, c = (np.asarray(q, float) for q in it[1])
                ab, ac = b - a, c - a
                nrm = np.cross(ab, ac)
                if np.linalg.norm(nrm) < 1e-12:
                    polylines.append(np.array([a, c]))
                    continue
                cc = a + np.linalg.solve(np.array([ab, ac, nrm]), np.array([ab @ ab / 2, ac @ ac / 2, 0.0]))
                u = a - cc
                v = np.cross(nrm / np.linalg.norm(nrm), u)

                def ang(q):
                    d = q - cc
                    return math.atan2(d @ v, d @ u) % (2 * math.pi)

                if it[2]:
                    sweep = 2 * math.pi
                else:
                    t_mid, t_end = ang(b), ang(c)
                    sweep = t_end if t_mid < t_end else t_end - 2 * math.pi
                th = np.linspace(0, sweep, 40)
                polylines.append(np.array([cc + math.cos(t) * u + math.sin(t) * v for t in th]))
            elif k == "ncurve":
                polylines.append(_eval_curve(*it[1:]))
            elif k == "nsurf":
                meshes.append(_eval_surface(*it[1:], count=grid))
        except Exception:  # preview must never break the conversion
            continue
    for g in meshes:
        r, c = g.shape[:2]
        V.append(g.reshape(-1, 3))
        idx = np.arange(r * c).reshape(r, c) + nv
        a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        F.append(np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)]))
        nv += r * c
    for pl in polylines:
        V.append(pl)
        L.append([nv, len(pl)])
        nv += len(pl)
    v = np.vstack(V) if V else np.zeros((0, 3))
    f = np.vstack(F) if F else np.zeros((0, 3), dtype=int)
    return v, f, L
