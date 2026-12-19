"""Read a .3dm file back and tessellate it for the three.js viewer.

What you preview is what is in the file: meshes as meshes, NURBS surfaces/curves
tessellated here (rhino3dm cannot mesh NURBS; only Rhino itself can), Breps via their
cached render meshes when present (otherwise untrimmed surfaces).
"""
from __future__ import annotations

import math
import struct

import numpy as np
import rhino3dm

from .iges import _basis


def _knots_full(k):
    k = list(k)
    return [k[0]] + k + [k[-1]]


def _tess_surface(srf, budget_scale):
    nu, nv = srf.Points.CountU, srf.Points.CountV
    du, dv = srf.Degree(0), srf.Degree(1)
    ctrl = np.zeros((nu, nv, 3))
    w = np.ones((nu, nv))
    for i in range(nu):
        for j in range(nv):
            p = srf.Points[i, j]  # homogeneous (x*w, y*w, z*w, w)
            w[i, j] = p.W if p.W else 1.0
            ctrl[i, j] = (p.X / w[i, j], p.Y / w[i, j], p.Z / w[i, j])
    ku, kv = _knots_full(srf.KnotsU), _knots_full(srf.KnotsV)
    su = int(max(6, min(48, 4 * nu) * budget_scale))
    sv = int(max(6, min(48, 4 * nv) * budget_scale))
    us = np.linspace(ku[du], ku[nu], su)
    vs = np.linspace(kv[dv], kv[nv], sv)
    Bu, Bv = _basis(nu, du, ku, us), _basis(nv, dv, kv, vs)
    num = np.einsum("ai,bj,ijk->abk", Bu, Bv, ctrl * w[..., None])
    den = np.einsum("ai,bj,ij->ab", Bu, Bv, w)
    g = num / den[..., None]
    idx = np.arange(su * sv).reshape(su, sv)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return g.reshape(-1, 3), np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def _tess_curve(crv):
    if isinstance(crv, rhino3dm.PolylineCurve):
        return np.array([[crv.Point(i).X, crv.Point(i).Y, crv.Point(i).Z] for i in range(crv.PointCount)])
    nc = crv if isinstance(crv, rhino3dm.NurbsCurve) else crv.ToNurbsCurve()
    n, deg = len(nc.Points), nc.Degree
    ctrl = np.zeros((n, 3))
    w = np.ones(n)
    for i in range(n):
        p = nc.Points[i]
        w[i] = p.W if p.W else 1.0
        ctrl[i] = (p.X / w[i], p.Y / w[i], p.Z / w[i])
    ks = _knots_full(nc.Knots)
    ts = np.linspace(ks[deg], ks[n], max(24, min(400, 12 * n)))
    B = _basis(n, deg, ks, ts) * w
    return (B @ ctrl) / B.sum(1, keepdims=True)


def _mesh(m):
    V = np.array([[p.X, p.Y, p.Z] for p in m.Vertices.ToPoint3dArray()], float).reshape(-1, 3)
    F = []
    for i in range(m.Faces.Count):
        a, b, c, d = m.Faces[i]
        F.append((a, b, c))
        if d != c:
            F.append((a, c, d))
    return V, np.array(F, dtype=np.int64).reshape(-1, 3)


def crease_split(V, F, cos_limit=0.75):
    """Duplicate vertices along sharp edges so smooth shading does not smear across them."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if not len(F):
        return V, F
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-30
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-30
    out = F.copy()
    extra = []
    nv = len(V)
    for k in range(3):
        sharp = np.einsum("ij,ij->i", fn, vn[F[:, k]]) < cos_limit
        if not sharp.any():
            continue
        key = np.concatenate([F[sharp, k][:, None], np.round(fn[sharp] * 2).astype(np.int64)], 1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        out[sharp, k] = nv + inv.ravel()
        extra.append(V[uniq[:, 0]])
        nv += len(uniq)
    return (np.vstack([V] + extra) if extra else V), out


def geometry_from_3dm(path: str, max_tris: int = 400000):
    """-> dict(verts f32 (n,3), faces u32 (m,3), segs u32 (k,2), points f32 (p,3), notes [str], counts {})."""
    f = rhino3dm.File3dm.Read(path)
    if f is None:
        raise ValueError("not a readable .3dm file")
    geoms = [o.Geometry for o in f.Objects]
    lnames = [l.Name for l in f.Layers]
    olayer = [lnames[o.Attributes.LayerIndex] if 0 <= o.Attributes.LayerIndex < len(lnames) else "" for o in f.Objects]
    hidden = {l.Name for l in f.Layers if not l.Visible}
    cur = [""]
    FL = []  # layer name per entry of F
    nsrf = sum(isinstance(g, (rhino3dm.NurbsSurface, rhino3dm.Brep)) and ln not in hidden for g, ln in zip(geoms, olayer))
    # one shared budget so very large models stay interactive
    scale = 1.0
    if nsrf:
        est = nsrf * 2 * 47 * 47 * 0.35
        scale = min(1.0, math.sqrt(max_tris / max(est, 1)))
    V, F, S, P, notes, counts = [], [], [], [], set(), {}
    nv = 0

    def add_mesh(v, fcs):
        nonlocal nv
        V.append(v)
        F.append(fcs + nv)
        FL.append(cur[0])
        nv += len(v)

    def add_line(pts):
        nonlocal nv
        if len(pts) < 2:
            return
        V.append(pts)
        k = np.arange(len(pts) - 1) + nv
        S.append(np.stack([k, k + 1], 1))
        nv += len(pts)

    # A trimmed Brep with no cached render mesh cannot be meshed here (rhino3dm has no mesher), and
    # drawing its faces untrimmed overshoots the real shape. If the file also carries the same shape
    # as a mesh on a hidden "Cut result" layer, draw that mesh in the Brep's place instead.
    cut_meshes = [g for g, ln in zip(geoms, olayer) if isinstance(g, rhino3dm.Mesh) and ln == "Cut result" and ln in hidden]

    def has_render_mesh(b):
        return all((fc.GetMesh(rhino3dm.MeshType.Any) is not None and fc.GetMesh(rhino3dm.MeshType.Any).Faces.Count) for fc in b.Faces)

    for g, cur[0] in zip(geoms, olayer):
        name = type(g).__name__
        counts[name] = counts.get(name, 0) + 1
        if cur[0] in hidden:
            notes.add("objects on hidden layers (" + ", ".join(sorted(hidden)) + ") are in the file but not drawn")
            continue
        try:
            if isinstance(g, rhino3dm.Mesh):
                add_mesh(*crease_split(*_mesh(g)))
            elif isinstance(g, rhino3dm.NurbsSurface):
                add_mesh(*_tess_surface(g, scale))
            elif isinstance(g, rhino3dm.Curve):
                add_line(_tess_curve(g))
            elif isinstance(g, rhino3dm.Point):
                P.append(np.array([[g.Location.X, g.Location.Y, g.Location.Z]]))
            elif isinstance(g, rhino3dm.PointCloud):
                P.append(np.array([[g.Point(i).X, g.Point(i).Y, g.Point(i).Z] for i in range(g.Count)]))
            else:
                b = g.ToBrep(False) if isinstance(g, rhino3dm.Extrusion) else g
                if isinstance(b, rhino3dm.Brep) and cut_meshes and not has_render_mesh(b):
                    for cm in cut_meshes:
                        add_mesh(*crease_split(*_mesh(cm)))
                    cut_meshes = []  # draw it once
                    notes.add("NURBS result has no render mesh; its 'Cut result' mesh (same shape) is shown instead")
                elif isinstance(b, rhino3dm.Brep):
                    for fc in b.Faces:
                        rm = fc.GetMesh(rhino3dm.MeshType.Any)
                        if rm is not None and rm.Faces.Count:
                            add_mesh(*_mesh(rm))
                        else:
                            add_mesh(*_tess_surface(fc.ToNurbsSurface(), scale))
                            notes.add("some Brep faces shown untrimmed (no render mesh in file)")
                    for ed in b.Edges:  # Rhino draws the edges of a polysurface as dark curves over the shading
                        add_line(_tess_curve(ed.ToNurbsCurve()))
                else:
                    notes.add(f"{name} objects are not shown")
        except Exception as ex:  # keep previewing the rest
            notes.add(f"could not preview one {name}: {ex}")
    v = np.vstack(V).astype("<f4") if V else np.zeros((0, 3), "<f4")
    groups = []  # faces are emitted layer by layer so the viewer can colour / hide each layer
    order = list(dict.fromkeys(FL))
    if len(order) > 1:
        Fs, start = [], 0
        for ln in order:
            part = [a for a, b in zip(F, FL) if b == ln]
            cnt = sum(len(a) for a in part)
            Fs += part
            groups.append({"name": ln, "start": start, "count": cnt})
            start += cnt
        F = Fs
    fc = np.vstack(F).astype("<u4") if F else np.zeros((0, 3), "<u4")
    sg = np.vstack(S).astype("<u4") if S else np.zeros((0, 2), "<u4")
    pt = np.vstack(P).astype("<f4") if P else np.zeros((0, 3), "<f4")
    return dict(verts=v, faces=fc, segs=sg, points=pt, notes=sorted(notes), counts=counts, groups=groups)


def pack(g) -> bytes:
    """Binary: u32 nv, nf, ns, np, then verts f32, faces u32, segs u32, points f32 (all little endian)."""
    head = struct.pack("<4I", len(g["verts"]), len(g["faces"]), len(g["segs"]), len(g["points"]))
    return head + g["verts"].tobytes() + g["faces"].tobytes() + g["segs"].tobytes() + g["points"].tobytes()
