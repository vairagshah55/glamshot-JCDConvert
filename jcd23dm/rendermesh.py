"""Clean per-face render mesh generator for trimmed NURBS Breps.

Builds display meshes directly from each face's underlying NurbsSurface and stored 2D UV trim loops
via manifold3d CrossSection grid-cell clipping and triangulation (never from raw boolean triangles).
Brep topology, surfaces, trim curves, edges, vertices, and tolerances are never modified.
"""
from __future__ import annotations

import base64
import ctypes
import struct

import numpy as np
import rhino3dm

from . import onbrep

try:
    import manifold3d as _m
except ImportError:  # pragma: no cover - optional dependency
    _m = None

AVAILABLE = _m is not None
DEFAULT_TARGET_H = 0.22  # nominal triangle edge size in model units (mm)
MIN_TRI_AREA = 2e-9  # float64 area floor on float32-quantized coords so read-back stays >= 1e-9 mm^2


def _decode_blob(blob: bytes):
    return rhino3dm.CommonObject.Decode(dict(onbrep.LIKE, data=base64.b64encode(blob).decode()))


def _parse_chunks(buf: bytes, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    pos = start
    out = []
    while pos + 12 <= end:
        tcode, length = struct.unpack_from("<Iq", buf, pos)
        ds = pos + 12
        de = ds + length
        out.append((tcode, ds, de - (4 if (tcode & 0x8000) else 0), de))
        pos = de
    return out


def _read_int_array(buf: bytes, p: int):
    n = struct.unpack_from("<i", buf, p)[0]
    p += 4
    return list(struct.unpack_from(f"<{n}i", buf, p)), p + 4 * n


def _parse_obj_array(buf: bytes, start: int):
    p = start + 1
    n = struct.unpack_from("<i", buf, p)[0]
    p += 4
    blobs = []
    for _ in range(n):
        p += 4
        _, length = struct.unpack_from("<Iq", buf, p)
        blobs.append(buf[p:p + 12 + length])
        p += 12 + length
    return blobs


def _decode_brep_trim_tables(brep: rhino3dm.Brep):
    """Extract (c2, srf, trims, loops, faces) from an openNURBS Brep binary payload."""
    enc = brep.Encode()
    raw = base64.b64decode(enc["data"])
    like = {k: enc[k] for k in ("version", "archive3dm", "opennurbs") if k in enc}
    cls = _parse_chunks(raw)[0]
    tdata = [c for c in _parse_chunks(raw, cls[1], cls[2]) if c[0] == onbrep.T_DATA][0]
    p = tdata[1] + 1

    def next_chunk(pos):
        tcode, length = struct.unpack_from("<Iq", raw, pos)
        return tcode, pos + 12, pos + 12 + length - (4 if (tcode & 0x8000) else 0), pos + 12 + length

    _, c2_s, _, p = next_chunk(p)
    _, _c3_s, _, p = next_chunk(p)
    _, sr_s, _, p = next_chunk(p)
    _, _v_s, _, p = next_chunk(p)
    _, _e_s, _, p = next_chunk(p)
    _, t_s, _, p = next_chunk(p)
    _, l_s, _, p = next_chunk(p)
    _, f_s, _, p = next_chunk(p)

    c2_blobs = _parse_obj_array(raw, c2_s)
    sr_blobs = _parse_obj_array(raw, sr_s)

    tp = t_s + 1
    nt = struct.unpack_from("<i", raw, tp)[0]
    tp += 4
    trims = []
    for _ in range(nt):
        _idx, ci, d0, d1, ei, v0, v1, rev, typ, iso, li, _, _ = struct.unpack_from("<2i2di2i4i2d", raw, tp)
        tp += 68 + 64
        trims.append((ci, (d0, d1), ei, (v0, v1), bool(rev), typ, iso, li))

    lp = l_s + 1
    nl = struct.unpack_from("<i", raw, lp)[0]
    lp += 4
    loops = []
    for _ in range(nl):
        _idx = struct.unpack_from("<i", raw, lp)[0]
        lp += 4
        tis, lp = _read_int_array(raw, lp)
        ltyp, fi = struct.unpack_from("<2i", raw, lp)
        lp += 8
        loops.append((tis, ltyp, fi))

    fp = f_s + 1
    nf = struct.unpack_from("<i", raw, fp)[0]
    fp += 4
    faces = []
    for _ in range(nf):
        _idx = struct.unpack_from("<i", raw, fp)[0]
        fp += 4
        lis, fp = _read_int_array(raw, fp)
        si, rev, _ = struct.unpack_from("<3i", raw, fp)
        fp += 12
        faces.append((lis, si, bool(rev)))

    def dec(blob):
        return rhino3dm.CommonObject.Decode(dict(like, data=base64.b64encode(blob).decode()))

    return [dec(b) for b in c2_blobs], [dec(b) for b in sr_blobs], trims, loops, faces


def _simplify_uv_dp(pts: np.ndarray, tol: float) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification on an open 2D polyline."""
    n = len(pts)
    if n <= 2 or tol <= 0.0:
        return pts
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        seg = pts[b] - pts[a]
        l2 = float(seg @ seg)
        mid = pts[a + 1:b]
        if l2 < 1e-24:
            d = np.linalg.norm(mid - pts[a], axis=1)
        else:
            t = np.clip(((mid - pts[a]) @ seg) / l2, 0.0, 1.0)
            d = np.linalg.norm(mid - (pts[a] + t[:, None] * seg), axis=1)
        ix = int(d.argmax())
        if float(d[ix]) > tol:
            k = a + 1 + ix
            keep[k] = True
            stack.append((a, k))
            stack.append((k, b))
    return pts[keep]


def _crease_knots(srf: rhino3dm.NurbsSurface, axis: int) -> list[float]:
    """Interior knots of multiplicity >= degree (C0 creases such as capped tube rims)."""
    d = srf.Degree(axis)
    knots = list(srf.KnotsU if axis == 0 else srf.KnotsV)
    n = srf.Points.CountU if axis == 0 else srf.Points.CountV
    inner = knots[d:n - 1]
    if not inner:
        return []
    u, c = np.unique(np.round(inner, 10), return_counts=True)
    return [float(v) for v, cnt in zip(u, c) if cnt >= d]


def _surface_uv_scale(srf: rhino3dm.NurbsSurface, u0: float, u1: float, v0: float, v1: float) -> tuple[float, float]:
    """Estimate physical arc lengths (Lu, Lv) over [u0, u1] x [v0, v1]."""
    us = np.linspace(u0, u1, 9)
    vs = np.linspace(v0, v1, 9)
    grid = np.empty((9, 9, 3), float)
    for i, u in enumerate(us):
        fu = float(u)
        for j, v in enumerate(vs):
            p = srf.PointAt(fu, float(v))
            grid[i, j] = (p.X, p.Y, p.Z)
    lu = float(np.linalg.norm(np.diff(grid, axis=0), axis=2).sum(0).max())
    lv = float(np.linalg.norm(np.diff(grid, axis=1), axis=2).sum(1).max())
    return max(lu, 1e-6), max(lv, 1e-6)


def _sample_trim_uv(nc2: rhino3dm.NurbsCurve, hu: float, hv: float, dp_tol: float, is_singular: bool) -> np.ndarray:
    t0, t1 = nc2.Domain.T0, nc2.Domain.T1
    npts = len(nc2.Points)
    if nc2.Degree == 1 and npts == 2:
        p0 = np.array([nc2.Points[0].X, nc2.Points[0].Y], float)
        p1 = np.array([nc2.Points[1].X, nc2.Points[1].Y], float)
        if is_singular:
            return np.vstack([p0, p1])
        seg = np.abs(p1 - p0)
        m = int(min(32, max(1, np.ceil(max(seg[0] / max(hu, 1e-9), seg[1] / max(hv, 1e-9))))))
        al = np.linspace(0.0, 1.0, m + 1)[:, None]
        return (1.0 - al) * p0 + al * p1
    sc = np.array([1.0 / max(hu, 1e-9), 1.0 / max(hv, 1e-9)])
    if nc2.Degree == 1:
        pts = np.array([[nc2.Points[i].X, nc2.Points[i].Y] for i in range(npts)], float)
        keep_pts = _simplify_uv_dp(pts * sc, dp_tol) / sc
        out = [keep_pts[0]]
        for a, b in zip(keep_pts[:-1], keep_pts[1:]):
            seg = np.abs(b - a)
            m = int(min(16, max(1, np.ceil(max(seg[0] / max(hu, 1e-9), seg[1] / max(hv, 1e-9))))))
            if m > 1:
                for f in np.linspace(0.0, 1.0, m + 1)[1:]:
                    out.append((1.0 - f) * a + f * b)
            else:
                out.append(b)
        return np.array(out, float)
    n_s = int(min(96, max(8, npts * 2)))
    ts = np.linspace(t0, t1, n_s)
    pts = np.array([[nc2.PointAt(float(t)).X, nc2.PointAt(float(t)).Y] for t in ts], float)
    return _simplify_uv_dp(pts * sc, dp_tol) / sc


def _eval_uv_mesh(uv_verts: np.ndarray, faces_idx: np.ndarray, srf: rhino3dm.NurbsSurface, rev: bool):
    """Map (u, v) vertices through `srf`, prune float32 zero-area tris, orient normals, and split sharp creases."""
    v3 = np.empty((len(uv_verts), 3), float)
    for k, (u, v) in enumerate(uv_verts):
        p = srf.PointAt(float(u), float(v))
        v3[k] = (p.X, p.Y, p.Z)
    # Quantize to float32 before area filtering so triangles read back from Rhino 3dm stay non-degenerate
    v3_q = v3.astype(np.float32).astype(np.float64)
    tri_q = v3_q[faces_idx]
    gn = np.cross(tri_q[:, 1] - tri_q[:, 0], tri_q[:, 2] - tri_q[:, 0])
    gl = np.linalg.norm(gn, axis=1)
    area = 0.5 * gl
    good = (
        (area >= MIN_TRI_AREA)
        & (faces_idx[:, 0] != faces_idx[:, 1])
        & (faces_idx[:, 1] != faces_idx[:, 2])
        & (faces_idx[:, 0] != faces_idx[:, 2])
    )
    if not good.any():
        # Retain only the single largest triangle on sub-threshold micro-faces so viewers see a meshed face
        if not len(faces_idx):
            return None
        best = int(np.argmax(area))
        good = np.zeros(len(faces_idx), bool)
        good[best] = True

    F = faces_idx[good]
    gn = gn[good]
    gl = gl[good]
    area = area[good]

    sgn = -1.0 if rev else 1.0
    votes = 0.0
    step = max(1, len(F) // 16)
    for k in range(0, len(F), step):
        if gl[k] <= 1e-14:
            continue
        um, vm = uv_verts[F[k]].mean(0)
        sn = srf.NormalAt(float(um), float(vm))
        votes += (gn[k, 0] * sn.X + gn[k, 1] * sn.Y + gn[k, 2] * sn.Z) * sgn
    if votes < 0.0:
        F = F[:, ::-1]
        gn = -gn

    fn = np.divide(gn, gl[:, None], out=np.zeros_like(gn), where=gl[:, None] > 1e-30)
    vn = np.zeros_like(v3_q)
    for c in range(3):
        np.add.at(vn, F[:, c], gn)
    vl = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.divide(vn, vl, out=np.zeros_like(vn), where=vl > 1e-30)

    out_F = F.copy()
    extra_v = []
    nv = len(v3_q)
    for c in range(3):
        sharp = np.einsum("ij,ij->i", fn, vn[F[:, c]]) < 0.75
        if not sharp.any():
            continue
        key = np.concatenate([F[sharp, c][:, None], np.round(fn[sharp] * 4).astype(np.int64)], 1)
        u_k, inv_k = np.unique(key, axis=0, return_inverse=True)
        out_F[sharp, c] = nv + inv_k.ravel()
        extra_v.append(v3_q[u_k[:, 0]])
        nv += len(u_k)
    v_out = np.vstack([v3_q] + extra_v) if extra_v else v3_q
    used, inv_u = np.unique(out_F.ravel(), return_inverse=True)
    v_out = v_out[used]
    out_F = inv_u.reshape(-1, 3)

    mesh = rhino3dm.Mesh()
    add_v = mesh.Vertices.Add
    add_f = mesh.Faces.AddFace
    for x, y, z in v_out.tolist():
        add_v(x, y, z)
    for a, b, c in out_F.tolist():
        add_f(int(a), int(b), int(c))
    mesh.Normals.ComputeNormals()
    zero_count = int((area < 1e-9).sum())
    return mesh, len(v_out), len(out_F), zero_count


def _mesh_face(loop_indices, srf, trims, loops, c2_curves, rev: bool, target_h: float):
    du, dv = srf.Domain(0), srf.Domain(1)
    raw_pts = []
    for li in loop_indices:
        for ti in loops[li][0]:
            nc2 = c2_curves[trims[ti][0]]
            for i in range(len(nc2.Points)):
                raw_pts.append((nc2.Points[i].X, nc2.Points[i].Y))
    if not raw_pts:
        return None
    raw_arr = np.asarray(raw_pts, float)
    u0, v0 = np.clip(raw_arr.min(0), [du.T0, dv.T0], [du.T1, dv.T1])
    u1, v1 = np.clip(raw_arr.max(0), [du.T0, dv.T0], [du.T1, dv.T1])
    if u1 - u0 < 1e-12 or v1 - v0 < 1e-12:
        return None

    lu, lv = _surface_uv_scale(srf, u0, u1, v0, v1)
    hu = (u1 - u0) * (max(target_h, lu / 24.0) / lu)
    hv = (v1 - v0) * (max(target_h, lv / 24.0) / lv)
    su = lu / (u1 - u0)
    sv = lv / (v1 - v0)

    polys_scaled = []
    for li in loop_indices:
        ring = []
        for ti in loops[li][0]:
            tr = trims[ti]
            pts = _sample_trim_uv(c2_curves[tr[0]], hu, hv, dp_tol=0.012, is_singular=(tr[5] == onbrep.SINGULAR))
            ring.append(pts[:-1])
        if not ring:
            continue
        pg_s = (np.vstack(ring) - np.array([u0, v0])) * np.array([su, sv])
        keep = np.ones(len(pg_s), bool)
        keep[1:] = np.linalg.norm(np.diff(pg_s, axis=0), axis=1) > 1e-6
        pg_s = pg_s[keep]
        if len(pg_s) >= 2 and np.linalg.norm(pg_s[0] - pg_s[-1]) <= 1e-6:
            pg_s = pg_s[:-1]
        if len(pg_s) >= 3:
            polys_scaled.append(pg_s)
    if not polys_scaled:
        return None

    try:
        cs = _m.CrossSection.even_odd(polys_scaled)
    except Exception:
        try:
            cs = _m.CrossSection(polys_scaled)
        except Exception:
            cs = _m.CrossSection()

    def fallback_direct():
        candidates = []
        try:
            if not cs.is_empty():
                cp = cs.to_polygons()
                if cp:
                    candidates.append(cp)
        except Exception:
            pass
        candidates.append(polys_scaled)
        for ps in candidates:
            try:
                tris = np.asarray(_m.triangulate(ps), np.int64)
            except Exception:
                continue
            if len(tris):
                v2 = np.vstack(ps)
                uv = np.clip(v2 / np.array([su, sv]) + np.array([u0, v0]), [du.T0, dv.T0], [du.T1, dv.T1])
                return _eval_uv_mesh(uv, tris, srf, rev)
        return None

    if cs.is_empty():
        return fallback_direct()

    cu = [(ck - u0) * su for ck in _crease_knots(srf, 0) if u0 + 1e-7 < ck < u1 - 1e-7]
    cv = [(ck - v0) * sv for ck in _crease_knots(srf, 1) if v0 + 1e-7 < ck < v1 - 1e-7]

    def make_grid(length: float, h_cell: float, cuts: list[float]) -> list[float]:
        n = int(min(22, max(1, np.ceil(length / h_cell))))
        g = sorted(np.linspace(0.0, length, n + 1).tolist() + cuts)
        out = [g[0]]
        for x in g[1:]:
            if x - out[-1] > 1e-5 * max(length, 1.0):
                out.append(x)
        return out

    gu = make_grid(lu, max(target_h, lu / 20.0), cu)
    gv = make_grid(lv, max(target_h, lv / 20.0), cv)

    if max(lu, lv) < 0.35 and not cu and not cv:
        return fallback_direct()

    all_v, all_f = [], []
    nv_off = 0
    for i in range(len(gu) - 1):
        xa, xb = gu[i], gu[i + 1]
        for j in range(len(gv) - 1):
            ya, yb = gv[j], gv[j + 1]
            cell = _m.CrossSection.square((xb - xa, yb - ya)).translate((xa, ya))
            sub = cs ^ cell
            if sub.is_empty():
                continue
            ps = sub.to_polygons()
            if not ps:
                continue
            tris = np.asarray(_m.triangulate(ps), np.int64)
            if not len(tris):
                continue
            v2 = np.vstack(ps)
            all_v.append(v2)
            all_f.append(tris + nv_off)
            nv_off += len(v2)
    if not all_f:
        return fallback_direct()

    v2_all = np.vstack(all_v)
    f_all = np.vstack(all_f)
    uniq, inv = np.unique(np.round(v2_all, 6), axis=0, return_inverse=True)
    f_w = inv.ravel()[f_all]
    keep = (f_w[:, 0] != f_w[:, 1]) & (f_w[:, 1] != f_w[:, 2]) & (f_w[:, 0] != f_w[:, 2])
    f_w = f_w[keep]
    if not len(f_w):
        return fallback_direct()
    uv = np.clip(uniq / np.array([su, sv]) + np.array([u0, v0]), [du.T0, dv.T0], [du.T1, dv.T1])
    res = _eval_uv_mesh(uv, f_w, srf, rev)
    return res if res is not None else fallback_direct()


def _attach_decoded(brep: rhino3dm.Brep, c2_curves, srf_objs, trims, loops, faces, target_h: float) -> dict:
    stats = {"meshed": 0, "total": len(faces), "verts": 0, "tris": 0, "zero_area": 0, "missed": []}
    if not AVAILABLE:
        stats["missed"] = list(range(len(faces)))
        return stats
    for fi, (loop_indices, si, rev) in enumerate(faces):
        try:
            res = _mesh_face(loop_indices, srf_objs[si], trims, loops, c2_curves, bool(rev), target_h)
        except Exception:
            res = None
        if res is None:
            stats["missed"].append(fi)
            continue
        mesh, nv, nf, nzero = res
        if brep.Faces[fi].SetMesh(mesh, rhino3dm.MeshType.Render):
            # ON_BrepFace takes ownership of the underlying mesh pointer; prevent Python double-free.
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(mesh))
            stats["meshed"] += 1
            stats["verts"] += nv
            stats["tris"] += nf
            stats["zero_area"] += nzero
        else:
            stats["missed"].append(fi)
    return stats


def attach_from_parts(brep: rhino3dm.Brep, parts, target_h: float = DEFAULT_TARGET_H) -> dict:
    """Attach clean per-face render meshes using the (c2, c3, srf, verts, edges, trims, loops, faces) tuple."""
    if not AVAILABLE or brep is None:
        return {"meshed": 0, "total": len(parts[7]), "verts": 0, "tris": 0, "zero_area": 0, "missed": []}
    c2_blobs, _c3_blobs, srf_blobs, _verts, _edges, trims, loops, faces = parts
    c2_curves = [_decode_blob(b) for b in c2_blobs]
    srf_objs = [_decode_blob(b) for b in srf_blobs]
    return _attach_decoded(brep, c2_curves, srf_objs, trims, loops, faces, target_h)


def attach_to_brep(brep: rhino3dm.Brep, target_h: float = DEFAULT_TARGET_H) -> dict:
    """Attach clean per-face render meshes to any existing rhino3dm.Brep without altering its geometry."""
    if not AVAILABLE or brep is None:
        return {"meshed": 0, "total": len(brep.Faces) if brep is not None else 0, "verts": 0, "tris": 0, "zero_area": 0, "missed": []}
    c2_curves, srf_objs, trims, loops, faces = _decode_brep_trim_tables(brep)
    return _attach_decoded(brep, c2_curves, srf_objs, trims, loops, faces, target_h)
