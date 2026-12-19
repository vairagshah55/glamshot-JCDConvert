"""Carry out JewelCAD's boolean tree on meshes: metal minus cutters -> one closed "cut result" mesh.

JewelCAD keeps cutters as ordinary surfaces and subtracts them only when it renders. rhino3dm has
no boolean engine, so the surfaces are tessellated into closed solids here and combined with
manifold3d (optional dependency; without it the caller keeps the Metal / Cutters layers only).

JewelCAD treats every surface as a solid: a tube that is closed around and open at the ends is
capped flat at both ends. The same rule is used here.
"""
from __future__ import annotations

import numpy as np

from .iges import _basis

try:
    import manifold3d as _m
except ImportError:  # pragma: no cover - optional
    _m = None

AVAILABLE = _m is not None


PER_SPAN = 6  # samples per spline span

_BASIS = {}


def _sampled_basis(n, knots, closed, per_span):
    """Basis matrix at the sample parameters. Cached: a design repeats the same few net sizes many times."""
    key = (n, tuple(knots), closed, per_span)
    if key not in _BASIS:
        k = np.asarray(knots, float)
        spans = max(1, n - 3)
        if closed:
            ts = np.linspace(k[3], k[n], spans * per_span, endpoint=False)
        else:
            ts = np.linspace(k[3], k[n], spans * per_span + 1)
        if len(_BASIS) > 512:
            _BASIS.clear()
        _BASIS[key] = _basis(n, 3, k, ts)
    return _BASIS[key]


def surface_mesh(item, per_span=PER_SPAN):
    """Closed triangle mesh (V, F) of one ("nsurf", ...) item, or None if it is an open sheet."""
    _, du, dv, c, w, ku, kv = item
    if du != 3 or dv != 3:
        return None
    size = max(np.ptp(c.reshape(-1, 3), axis=0).max(), 1e-9)

    def is_closed(ctrl, knots):  # periodic wrap written by jcd._direction: last 3 rows repeat the first 3
        n = len(ctrl)
        return n >= 6 and np.abs(ctrl[:3] - ctrl[n - 3:]).max() < 1e-7 * size and knots[0] != knots[3]

    cu, cv = is_closed(c, ku), is_closed(c.transpose(1, 0, 2), kv)
    if not cu and not cv:
        return None
    if cu and not cv:  # put the open direction on axis 0
        c, ku, kv, cu, cv = c.transpose(1, 0, 2), kv, ku, cv, cu
    nu, nv = c.shape[:2]
    Bu = _sampled_basis(nu, ku, cu, per_span)
    Bv = _sampled_basis(nv, kv, cv, per_span)
    G = np.matmul(Bv, np.tensordot(Bu, c, axes=(1, 0)))  # (a, b, 3); much faster than a 3-operand einsum
    A, B = G.shape[:2]
    idx = np.arange(A * B).reshape(A, B)
    i0 = idx if cu else idx[:-1]
    i1 = np.roll(idx, -1, axis=0) if cu else idx[1:]
    a, b = i0, i1
    c2, d = np.roll(i1, -1, axis=1), np.roll(i0, -1, axis=1)
    F = [np.stack([a.ravel(), b.ravel(), c2.ravel()], 1), np.stack([a.ravel(), c2.ravel(), d.ravel()], 1)]
    V = [G.reshape(-1, 3)]
    if not cu:  # flat caps on the two open ends
        for row, flip in ((0, False), (A - 1, True)):
            centre = len(V[0]) + len(V) - 1
            V.append(G[row].mean(0)[None])
            r0, r1 = idx[row], np.roll(idx[row], -1)
            cap = np.stack([np.full(B, centre), r0, r1], 1)
            F.append(cap[:, ::-1] if flip else cap)
    V = np.vstack(V)
    F = np.vstack(F)
    tri = V[F]
    if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
        F = F[:, ::-1]  # make it outward facing
    return V, F


def _is_closed(ctrl, knots):
    """Periodic wrap written by jcd._direction: the last 3 rows repeat the first 3."""
    n = len(ctrl)
    size = max(np.ptp(ctrl.reshape(-1, 3), axis=0).max(), 1e-9)
    return n >= 6 and np.abs(ctrl[:3] - ctrl[n - 3:]).max() < 1e-7 * size and knots[0] != knots[3]


def _insert(U, P, t):
    """Boehm knot insertion for a cubic: one more knot t, same curve. P is (n, ...) control rows."""
    k = int(np.searchsorted(U, t, side="right")) - 1
    Q = np.empty((len(P) + 1,) + P.shape[1:])
    Q[: k - 2] = P[: k - 2]
    Q[k + 1:] = P[k:]
    for i in range(k - 2, k + 1):
        a = (t - U[i]) / (U[i + 3] - U[i])
        Q[i] = P[i - 1] if a < 1e-14 else (1 - a) * P[i - 1] + a * P[i]  # a == 0 at the end of the domain
    return np.insert(U, k + 1, t), Q


def _clamp(U, P):
    """Same cubic curve over its domain, rewritten so it starts and ends exactly on its end control rows."""
    U = np.asarray(U, float)
    n = len(P)
    t0, t1 = U[3], U[n]
    for t in (t1, t0):
        while np.sum(np.abs(U - t) < 1e-12) < 3:
            U, P = _insert(U, P, t)
    i0 = int(np.flatnonzero(np.abs(U - t0) < 1e-12)[0])  # first of the three t0 knots
    i1 = int(np.flatnonzero(np.abs(U - t1) < 1e-12)[-1])
    P = P[i0 - 1: i1 - 2]
    U = np.concatenate([[t0], U[i0: i1 + 1], [t1]])
    return U, P


def closed_item(item):
    """The same surface with JewelCAD's flat end caps built in, so Rhino reads it as one closed solid.

    A tube (closed around, open along) gets a cap at each end: a ruled piece from the end curve to its
    centre point, joined with a full-multiplicity knot. The original part of the surface is unchanged.
    Surfaces that are closed both ways, open both ways or not cubic are returned as they are.
    """
    kind, du, dv, c, w, ku, kv = item
    if kind != "nsurf" or du != 3 or dv != 3 or not np.allclose(w, 1.0):
        return item
    cu, cv = _is_closed(c, ku), _is_closed(c.transpose(1, 0, 2), kv)
    if cu == cv:
        return item
    swap = cu  # put the open direction on axis 0
    if swap:
        c, ku, kv = c.transpose(1, 0, 2), kv, ku
    U, P = _clamp(ku, c)
    ring = _sampled_basis(c.shape[1], kv, True, 4)  # centre of each end = mean of points on the end curve
    size = max(np.ptp(c.reshape(-1, 3), axis=0).max(), 1e-9)
    t0, t1 = U[0], U[-1]
    span = max((t1 - t0) / max(len(U) - 7, 1), 1e-6)
    for end in (0, 1):
        edge = P[0] if end == 0 else P[-1]
        pts = ring @ edge
        mid = pts.mean(0)
        if np.abs(pts - mid).max() < 1e-7 * size:
            # The end already closes in a point (a pole, e.g. a rounded tip): no cap. Make the
            # row one exact point so the surface is singular there.
            edge[:] = mid
            continue
        centre = np.broadcast_to(mid, edge.shape)
        cap = [centre + (edge - centre) * f for f in (0.0, 1 / 3, 2 / 3)]
        if end == 0:
            P = np.concatenate([cap, P])
            U = np.concatenate([[t0 - span] * 4, U[1:]])
        else:
            P = np.concatenate([P, cap[::-1]])
            U = np.concatenate([U[:-1], [t1 + span] * 4])
    if swap:
        return (kind, 3, 3, P.transpose(1, 0, 2), np.ones((P.shape[1], P.shape[0])), list(kv), list(U))
    return (kind, 3, 3, P, np.ones(P.shape[:2]), list(U), list(kv))


def _manifold(mesh):
    if mesh is None:
        return None
    V, F = mesh
    try:
        man = _m.Manifold(_m.Mesh(np.ascontiguousarray(V, np.float32), np.ascontiguousarray(F, np.uint32)))
    except Exception:
        return None
    if man.status() != _m.Error.NoError or man.is_empty():
        return None
    return man


def thin_walls(pieces, limit=0.12, cell=1.5):
    """Places where the metal is thinner than `limit` (a cutter that nearly meets the metal edge leaves a sheet
    a few hundredths of a millimetre thick, which cannot be cast). -> (n triangles, area, [(x, y, z, n)])."""
    import collections
    v, f = merged(pieces)
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    if not len(f):
        return 0, 0.0, []
    t = v[f]
    nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ar = np.linalg.norm(nn, axis=1) / 2
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-30
    c = t.mean(1)
    h = max(limit * 1.25, 1e-6)
    key = np.floor(c / h).astype(np.int64)
    grid = collections.defaultdict(list)
    for i, k in enumerate(map(tuple, key.tolist())):
        grid[k].append(i)
    offs = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    thin = []
    for i in np.flatnonzero(ar > 0.01):
        k = key[i]
        for o in offs:
            hit = False
            for j in grid.get((k[0] + o[0], k[1] + o[1], k[2] + o[2]), ()):
                if j != i and nn[i] @ nn[j] < -0.95 and abs((c[j] - c[i]) @ nn[i]) < limit and np.linalg.norm(c[j] - c[i]) < 2.5 * limit:
                    hit = True
                    break
            if hit:
                thin.append(i)
                break
    if not thin:
        return 0, 0.0, []
    thin = np.array(thin)
    cl = collections.Counter(map(tuple, np.floor(c[thin] / cell).astype(np.int64).tolist()))
    spots = [(*((np.array(k) + 0.5) * cell).round(1).tolist(), n) for k, n in cl.most_common(6)]
    return len(thin), float(ar[thin].sum()), spots


def apply(model, per_span=PER_SPAN, progress=None):
    """Attach model.cut_mesh (metal minus cutters) when possible and explain the outcome in model.notes."""
    n = model.layers.count("Cutters") + sum(1 for x in model.extra if x[0] == "Cutters")
    if not n:
        return
    if _m is None:
        model.notes.append(f"{n} cutter surfaces are on the Cutters layer but not cut out of the metal: "
                           "install the manifold3d package (pip install manifold3d) to get the cut result")
        return
    try:
        res = cut(model, per_span, progress)
    except Exception as ex:  # never lose the conversion because the boolean failed
        res = None
        model.notes.append(f"cutting failed ({ex}); surfaces are on the Metal / Cutters layers instead")
    if res is None:
        return
    model.cut_mesh, st = res
    note = (f"{n} cutters subtracted from the metal: the Cut result layer holds the finished shape as "
            f"{len(model.cut_mesh)} closed meshes; "
            "the uncut NURBS shapes are kept as closed solids on the hidden Metal and Cutters layers")
    if st["sheets"]:
        note += f" ({st['sheets']} open surfaces could not be made solid and were left out of the cut)"
    model.notes.append(note)
    try:
        nt, area, spots = thin_walls(model.cut_mesh)
    except Exception:
        nt = 0
    if nt:
        where = "; ".join("x%.1f y%.1f z%.1f" % s[:3] for s in spots[:4])
        model.notes.append(f"WARNING: {nt} triangles ({area:.1f} mm2) of the cut result are walls thinner than 0.12 mm, "
                           f"left by a cutter that nearly meets the metal edge, so they cannot be cast. "
                           f"Mostly near {where}. Move or resize those cutters in JewelCAD")


def cut(model, per_span=PER_SPAN, progress=None):
    """Evaluate model.tree. -> (V, F, stats) for the combined cut result, or None if not possible."""
    if _m is None or not getattr(model, "tree", None):
        return None
    stats = {"solids": 0, "sheets": 0, "subtractions": 0}

    def build(e):
        if e is None:
            return None
        if e[0] == "s":
            man = _manifold(surface_mesh(model.items[e[1]], per_span))
            stats["solids" if man is not None else "sheets"] += 1
            return man
        if e[0] == "g":  # stone-shaped cutter, already a mesh
            man = _manifold(e[1])
            stats["solids" if man is not None else "sheets"] += 1
            return man
        if e[0] == "u":
            parts = [p for p in (build(k) for k in e[1]) if p is not None]
            if not parts:
                return None
            return parts[0] if len(parts) == 1 else _m.Manifold.batch_boolean(parts, _m.OpType.Add)
        a, b = build(e[1]), build(e[2])
        if a is None:
            return None
        if b is None:
            return a
        stats["subtractions"] += 1
        return a - b

    pieces = []
    for n, top in enumerate(model.tree):
        if progress:
            progress(n, len(model.tree))
        man = build(top)
        if man is None or man.is_empty():
            continue
        me = man.to_mesh()
        v, f = _clean(np.asarray(me.vert_properties, np.float32)[:, :3], np.asarray(me.tri_verts, np.int64))
        if len(f):
            pieces.append((v, f))
    if not pieces:
        return None
    return pieces, stats


def _clean(V, F):
    """Weld vertices at the same position and drop collapsed triangles (Rhino rejects them)."""
    uniq, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.ravel()[F]
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return uniq.astype(float), F[keep]


def merged(pieces):
    """One (V, F) from a list of pieces."""
    V, F, nv = [], [], 0
    for v, f in pieces:
        V.append(v)
        F.append(f + nv)
        nv += len(v)
    return np.vstack(V), np.vstack(F)
