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


ISO_MAX = 10  # most isocurves drawn per direction on one surface; more are thinned out evenly


def _iso_lines(srf, edges=False):
    """Isocurves of a NURBS surface at its knot lines, as 3D polylines (what Rhino's wireframe shows).

    edges=True also draws the four domain boundaries (a bare NurbsSurface object has no Brep edges)."""
    nu, nv = srf.Points.CountU, srf.Points.CountV
    du, dv = srf.Degree(0), srf.Degree(1)
    ctrl = np.zeros((nu, nv, 3))
    w = np.ones((nu, nv))
    for i in range(nu):
        for j in range(nv):
            q = srf.Points[i, j]
            w[i, j] = q.W if q.W else 1.0
            ctrl[i, j] = (q.X / w[i, j], q.Y / w[i, j], q.Z / w[i, j])
    ku, kv = _knots_full(srf.KnotsU), _knots_full(srf.KnotsV)
    wc = ctrl * w[..., None]
    out = []

    def knots(k, d, n):
        vals = np.unique(np.round(k[d:n + 1], 12))
        vals = vals if edges else vals[1:-1]
        if len(vals) > ISO_MAX:
            vals = vals[np.unique(np.linspace(0, len(vals) - 1, ISO_MAX).round().astype(int))]
        return vals

    ts_v = np.linspace(kv[dv], kv[nv], int(max(12, min(48, 4 * nv))))
    ts_u = np.linspace(ku[du], ku[nu], int(max(12, min(48, 4 * nu))))
    Bv, Bu = _basis(nv, dv, kv, ts_v), _basis(nu, du, ku, ts_u)
    us, vs = knots(ku, du, nu), knots(kv, dv, nv)
    if len(us):  # constant u, running along v
        num = np.einsum("ci,bj,ijk->cbk", _basis(nu, du, ku, us), Bv, wc)
        den = np.einsum("ci,bj,ij->cb", _basis(nu, du, ku, us), Bv, w)
        out += list(num / den[..., None])
    if len(vs):  # constant v, running along u
        num = np.einsum("ai,cj,ijk->cak", Bu, _basis(nv, dv, kv, vs), wc)
        den = np.einsum("ai,cj,ij->ca", Bu, _basis(nv, dv, kv, vs), w)
        out += list(num / den[..., None])
    return out


def _inside_mesh(pts, V, F, tol):
    """Boolean per point: does it lie on the (render-mesh) footprint of a face? Used to clip isocurves
    of the untrimmed surface to the trimmed face. Point-to-triangle test: near the triangle's plane
    and inside it once projected (small slack so shared edges do not drop points).

    The triangles are sorted into a grid, so a point is only tested against the ones around it."""
    pts = np.asarray(pts, float)
    res = np.zeros(len(pts), bool)
    tri = V[F]
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    n = np.cross(e1, e2)
    ln = np.linalg.norm(n, axis=1)
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    det = d11 * d22 - d12 * d12
    ok = (ln > 1e-12) & (det > 1e-300)
    if not ok.any() or not len(pts):
        return res
    tri, a, e1, e2, d11, d12, d22, det = tri[ok], a[ok], e1[ok], e2[ok], d11[ok], d12[ok], d22[ok], det[ok]
    n = n[ok] / ln[ok][:, None]

    def test(pi, ti):  # pairs (point index, triangle index) -> mark the points that are hit
        for s0 in range(0, len(pi), 2_000_000):
            p_, t_ = pi[s0:s0 + 2_000_000], ti[s0:s0 + 2_000_000]
            r = pts[p_] - a[t_]
            dist = np.abs((r * n[t_]).sum(1))
            r1, r2 = (r * e1[t_]).sum(1), (r * e2[t_]).sum(1)
            b1 = (d22[t_] * r1 - d12[t_] * r2) / det[t_]
            b2 = (d11[t_] * r2 - d12[t_] * r1) / det[t_]
            sl = 0.03
            res[p_[(dist < tol) & (b1 > -sl) & (b2 > -sl) & (b1 + b2 < 1 + sl)]] = True

    lo, hi = tri.min(axis=1) - tol, tri.max(axis=1) + tol
    ext = (hi - lo).max(axis=1)
    h = max(float(np.percentile(ext, 95)), 1e-9)  # cell size: all but the longest triangles fit in 2 cells a side
    big = np.flatnonzero(ext > h)
    if len(big):  # the few long ones are tested against every point
        test(np.repeat(np.arange(len(pts)), len(big)), np.tile(big, len(pts)))
    small = np.flatnonzero(ext <= h)
    if not len(small):
        return res
    org = lo[small].min(axis=0)
    c0 = np.floor((lo[small] - org) / h).astype(np.int64)
    c1 = np.floor((hi[small] - org) / h).astype(np.int64)
    dim = c1.max(axis=0) + 2

    def key(c):
        return (c[:, 0] * dim[1] + c[:, 1]) * dim[2] + c[:, 2]

    tk = np.concatenate([key(np.stack([(c0, c1)[i][:, 0], (c0, c1)[j][:, 1], (c0, c1)[k][:, 2]], 1))
                         for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    pair = np.unique(np.stack([tk, np.tile(small, 8)], 1), axis=0)  # (cell, triangle), sorted by cell
    tk, ti = pair[:, 0], pair[:, 1]
    pc = np.floor((pts - org) / h).astype(np.int64)
    inside = ((pc >= 0) & (pc < dim - 1)).all(axis=1)
    pidx = np.flatnonzero(inside)
    pk = key(pc[pidx])
    lo_i, hi_i = np.searchsorted(tk, pk, "left"), np.searchsorted(tk, pk, "right")
    cnt = hi_i - lo_i
    if cnt.sum():
        start = np.cumsum(cnt) - cnt
        within = np.arange(int(cnt.sum())) - np.repeat(start, cnt)
        test(np.repeat(pidx, cnt), ti[np.repeat(lo_i, cnt) + within])
    return res


def _clip_polyline(pl, keep):
    """Split a polyline into the runs whose consecutive points are all kept -> list of polylines."""
    runs, cur = [], []
    for p, k in zip(pl, keep):
        if k:
            cur.append(p)
        else:
            if len(cur) > 1:
                runs.append(np.array(cur))
            cur = []
    if len(cur) > 1:
        runs.append(np.array(cur))
    return runs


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
    I = []  # isocurve segments (indices into the shared vertex list), drawn only in the wireframe display
    nv = 0

    def add_mesh(v, fcs):
        nonlocal nv
        V.append(v)
        F.append(fcs + nv)
        FL.append(cur[0])
        nv += len(v)

    def add_line(pts, into=None):
        nonlocal nv
        if len(pts) < 2:
            return
        V.append(pts)
        k = np.arange(len(pts) - 1) + nv
        (S if into is None else into).append(np.stack([k, k + 1], 1))
        nv += len(pts)

    def add_iso(srf, mesh=None, edges=False):
        try:
            lines = _iso_lines(srf, edges)
            if mesh is None or not lines:
                for pl in lines:
                    add_line(pl, I)
                return
            v, f = mesh
            tol = 0.01 * float(np.linalg.norm(v.max(0) - v.min(0))) + 1e-9
            keep = _inside_mesh(np.vstack(lines), v, f, tol)  # one test for all the isocurves of the face
            k0 = 0
            for pl in lines:
                for run in _clip_polyline(pl, keep[k0:k0 + len(pl)]):
                    add_line(run, I)
                k0 += len(pl)
        except Exception:  # isocurves are decoration; never lose the face over them
            notes.add("some isocurves could not be drawn")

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
                add_iso(g, edges=True)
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
                            fv, ff = _mesh(rm)
                            add_mesh(fv, ff)
                            add_iso(fc.ToNurbsSurface(), mesh=(fv, ff))
                        else:
                            add_mesh(*_tess_surface(fc.ToNurbsSurface(), scale))
                            add_iso(fc.ToNurbsSurface())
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
    iso = np.vstack(I).astype("<u4") if I else np.zeros((0, 2), "<u4")
    return dict(iso=iso, verts=v, faces=fc, segs=sg, points=pt, notes=sorted(notes), counts=counts, groups=groups)


def pack(g) -> bytes:
    """Binary: u32 nv, nf, ns, np, then verts f32, faces u32, segs u32, points f32 (all little endian),
    then optionally u32 ni and ni isocurve segments (u32 pairs) that the wireframe display draws."""
    head = struct.pack("<4I", len(g["verts"]), len(g["faces"]), len(g["segs"]), len(g["points"]))
    body = head + g["verts"].tobytes() + g["faces"].tobytes() + g["segs"].tobytes() + g["points"].tobytes()
    iso = g.get("iso")  # optional trailing block: u32 count, then count*2 u32 vertex indices
    if iso is not None and len(iso):
        body += struct.pack("<I", len(iso)) + np.asarray(iso, "<u4").tobytes()
    return body
