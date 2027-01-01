"""The cut design as NURBS polysurfaces, without Rhino.

JewelCAD stores "metal minus cutters" as a recipe; a NURBS boolean engine is needed to carry it
out, and rhino3dm has none. This module does it in two steps that are each dependable:

1. Every surface is sampled into a closed mesh whose vertices remember their (u, v) on the
   surface, and the recipe is evaluated on the meshes (manifold3d). That boolean is robust and
   tells, for every surface, exactly which region of it survives and which surfaces meet where.
2. The surviving region of each surface becomes a trimmed NURBS face of the *original* surface.
   The points where surfaces meet are pulled onto the true surface/surface intersection by
   Newton iteration, the trim curves run through them, and the faces are joined edge to edge
   into one closed Brep (polysurface) per piece, written by onbrep.py.

The surfaces of the result are the exact JewelCAD surfaces; the trim curves follow the
intersections to about the sampling tolerance.
"""
from __future__ import annotations

import bisect
import collections
import copy
import math

import numpy as np
import rhino3dm

from . import onbrep, rendermesh
from .iges import _basis, _nurbs_surface
from .solid import PER_SPAN, _clamp, _insert, _is_closed, _m, closed_item

AVAILABLE = _m is not None and hasattr(_m, "Mesh64")


class NotSolid(Exception):
    pass


class CutError(Exception):
    pass


def _dbasis(n, p, U, ts):
    """Derivative of the B-spline basis: (len(ts), n)."""
    U = np.asarray(U, float)
    if p == 0:
        return np.zeros((len(ts), n))
    N = _basis(n + 1, p - 1, U, ts)
    D = np.zeros((len(ts), n))
    for i in range(n):
        a = U[i + p] - U[i]
        b = U[i + p + 1] - U[i + 1]
        if a > 0:
            D[:, i] += p / a * N[:, i]
        if b > 0:
            D[:, i] -= p / b * N[:, i + 1]
    return D


def _flat_tol(P, size):
    """How far apart control points may be and still count as one point. The file holds float32 numbers, so
    points far from the origin carry noise of about 1e-7 of their coordinates."""
    return 1e-7 * size + 4e-7 * float(np.abs(P).max())


def _trim_flat(U, P):
    """Cubic, clamped: drop the leading and trailing spans whose control rows are each a single point."""
    n = len(P)
    size = max(np.ptp(P.reshape(-1, 3), axis=0).max(), 1e-9)
    tol = _flat_tol(P, size)

    def flat(j):
        blk = P[j: j + 4]  # four rows that are each one point: this span is a line, not a surface
        return np.abs(blk - blk[:, :1]).max() < tol

    j0, j1 = 0, n - 4
    while j0 < j1 and flat(j0):
        j0 += 1
    while j1 > j0 and flat(j1):
        j1 -= 1
    if j0 == 0 and j1 == n - 4:
        return U, P
    t0, t1 = U[j0 + 3], U[j1 + 4]
    if not t0 < t1:
        return U, P
    for t in (t1, t0):
        while np.sum(np.abs(U - t) < 1e-12) < 3:
            U, P = _insert(U, P, t)
    i0 = int(np.flatnonzero(np.abs(U - t0) < 1e-12)[0])
    i1 = int(np.flatnonzero(np.abs(U - t1) < 1e-12)[-1])
    return np.concatenate([[t0], U[i0: i1 + 1], [t1]]), np.array(P[i0 - 1: i1 - 2])


def _turned(item, turn):
    """The same closed surface with its seam moved along by some spans.

    JewelCAD starts every closed curve in the design's symmetry plane, so the seams of many shapes
    fall on top of each other, which is the worst case for cutting. Each shape gets its own seam."""
    kind, p, q, c, w, ku, kv = item
    if kind != "nsurf" or p != 3 or q != 3 or not turn or not np.allclose(w, 1.0):
        return item
    c = np.asarray(c, float)
    for axis in (0, 1):
        ct = c if axis == 0 else c.transpose(1, 0, 2)
        k = np.asarray(ku if axis == 0 else kv, float)
        d = np.diff(k)
        if not _is_closed(ct, k) or np.abs(d - d[0]).max() > 1e-9 * abs(d[0]):
            continue
        uniq = len(ct) - 3
        if uniq < 5:
            continue
        size = max(np.ptp(c.reshape(-1, 3), axis=0).max(), 1e-9)
        point = np.abs(ct[:uniq] - ct[:uniq, :1]).max(axis=(1, 2)) < _flat_tol(ct, size)  # rows that are one point
        if point.any():
            # a turned profile closed along its axis: start the seam on that zero-area stretch, where
            # Surf cuts it away; with no such stretch leave the seam alone
            starts = [k for k in range(uniq) if all(point[(k + d) % uniq] for d in range(4))]
            if not starts:
                continue
            shift = next((k for k in starts if not point[(k - 1) % uniq] or not all(point[(k - 1 + d) % uniq] for d in range(4))), starts[0])
            if shift == 0:
                continue
        else:
            shift = 1 + turn % max(1, (uniq - 1) // 2 - 1)
        body = np.roll(ct[:uniq], -shift, axis=0)
        ct = np.concatenate([body, body[:3]])
        c = ct if axis == 0 else ct.transpose(1, 0, 2)
    return (kind, p, q, np.array(c), w, ku, kv)


def _local_basis(n, p, U, ts, deriv=False):
    """The p+1 basis functions that are not zero at each parameter (clamped knots).
    -> (span index (m,), values (m, p+1), derivatives (m, p+1) or None)."""
    U = np.asarray(U, float)
    t = np.clip(np.asarray(ts, float), U[p], U[n])
    span = np.clip(np.searchsorted(U, t, side="right") - 1, p, n - 1)
    m = len(t)
    N = np.zeros((m, p + 1))
    N[:, 0] = 1.0
    low = None
    for j in range(1, p + 1):
        if j == p:
            low = N[:, :p].copy()
        saved = np.zeros(m)
        for r in range(j):
            right = U[span + r + 1] - t
            left = t - U[span + 1 - j + r]
            den = right + left
            tmp = np.divide(N[:, r], den, out=np.zeros(m), where=den > 0)
            N[:, r] = saved + right * tmp
            saved = left * tmp
        N[:, j] = saved
    if not deriv:
        return span, N, None
    D = np.zeros((m, p + 1))
    if p > 0:
        for r in range(p + 1):
            if r > 0:
                den = U[span + r] - U[span + r - p]
                D[:, r] += p * np.divide(low[:, r - 1], den, out=np.zeros(m), where=den > 0)
            if r < p:
                den = U[span + r + 1] - U[span + r + 1 - p]
                D[:, r] -= p * np.divide(low[:, r], den, out=np.zeros(m), where=den > 0)
    return span, N, D


class Surf:
    """One closed surface of the design in a plain form: clamped knots, an explicit seam where it
    closes on itself, poles where a side shrinks to a point."""

    def __init__(self, item, per_span=PER_SPAN, turn=0):
        kind, p, q, c, w, ku, kv = closed_item(_turned(item, turn))
        if kind != "nsurf":
            raise NotSolid("not a surface")
        c, w = np.array(c, float), np.array(w, float)
        ku, kv = np.array(ku, float), np.array(kv, float)
        plain = np.allclose(w, 1.0)
        if p == 3 and plain and _is_closed(c, ku):
            ku, c = _clamp(ku, c)
            c = np.array(c)
            w = np.ones(c.shape[:2])
        if q == 3 and plain and _is_closed(c.transpose(1, 0, 2), kv):
            kv, ct = _clamp(kv, c.transpose(1, 0, 2))
            c = np.array(ct.transpose(1, 0, 2))
            w = np.ones(c.shape[:2])
        if p == 3 and q == 3 and plain:
            # JewelCAD closes a turned profile along its axis with rows that are single points; that
            # stretch has no area and is cut away, so the surface ends in ordinary poles
            for _ in range(2):
                c = np.array(c.transpose(1, 0, 2))
                ku, kv = kv, ku
                if len(c) >= 4 and len(ku) == len(c) + 4 and ku[0] == ku[3] and ku[-1] == ku[-4]:
                    ku, c = _trim_flat(ku, c)
            w = np.ones(c.shape[:2])
        nu, nv = c.shape[:2]
        if len(ku) != nu + p + 1 or len(kv) != nv + q + 1:
            raise NotSolid("knot count")
        for k, n, d in ((ku, nu, p), (kv, nv, q)):
            if k[0] != k[d] or k[n] != k[n + d]:
                raise NotSolid("open knot vector")
        self.size = size = max(np.ptp(c.reshape(-1, 3), axis=0).max(), 1e-9)
        eps = _flat_tol(c, size)
        pw, pe = np.abs(c[0] - c[0, 0]).max() < eps, np.abs(c[-1] - c[-1, 0]).max() < eps
        ps, pn = np.abs(c[:, 0] - c[0, 0]).max() < eps, np.abs(c[:, -1] - c[0, -1]).max() < eps
        su = (not (pw and pe)) and np.abs(c[0] - c[-1]).max() < eps and np.abs(w[0] - w[-1]).max() < 1e-9
        sv = (not (ps and pn)) and np.abs(c[:, 0] - c[:, -1]).max() < eps and np.abs(w[:, 0] - w[:, -1]).max() < 1e-9
        if not (su or (pw and pe)) or not (sv or (ps and pn)):
            raise NotSolid("open surface")
        if pw:
            c[0] = c[0, 0]
        if pe:
            c[-1] = c[-1, 0]
        if ps:
            c[:, 0] = c[0, 0]
        if pn:
            c[:, -1] = c[0, -1]
        if su:
            c[-1] = c[0]
        if sv:
            c[:, -1] = c[:, 0]
        self.p, self.q, self.c, self.w, self.ku, self.kv = p, q, c, w, ku, kv
        self.nu, self.nv = nu, nv
        self.H = np.concatenate([c * w[:, :, None], w[:, :, None]], axis=2)
        self.lo = np.array([ku[p], kv[q]])
        self.hi = np.array([ku[nu], kv[nv]])
        self.range = self.hi - self.lo
        self.seam = (bool(su), bool(sv))
        self.pole = {"W": bool(pw), "E": bool(pe), "S": bool(ps), "N": bool(pn)}
        self.us = self._params(ku, nu, p, per_span)
        self.vs = self._params(kv, nv, q, per_span)
        self.cell = np.array([self.range[0] / (len(self.us) - 1), self.range[1] / (len(self.vs) - 1)])
        self._blob = None

    @staticmethod
    def _params(k, n, d, per_span):
        uniq = np.unique(k[d: n + 1])
        seg = per_span if d > 1 else 1
        ts = [np.linspace(a, b, seg, endpoint=False) for a, b in zip(uniq[:-1], uniq[1:])]
        return np.concatenate(ts + [uniq[-1:]])

    def eval(self, u, v, deriv=False):
        """Points (m, 3); with deriv also d/du and d/dv."""
        iu, Nu, Du = _local_basis(self.nu, self.p, self.ku, u, deriv)
        iv, Nv, Dv = _local_basis(self.nv, self.q, self.kv, v, deriv)
        ju = iu[:, None] - self.p + np.arange(self.p + 1)
        jv = iv[:, None] - self.q + np.arange(self.q + 1)
        Hl = self.H[ju[:, :, None], jv[:, None, :]]  # (m, p+1, q+1, 4): only the control points that matter
        A = np.einsum("ma,mabk->mbk", Nu, Hl)
        Hp = np.einsum("mb,mbk->mk", Nv, A)
        X = Hp[:, :3] / Hp[:, 3:]
        if not deriv:
            return X
        Hv = np.einsum("mb,mbk->mk", Dv, A)
        Hu = np.einsum("mb,mbk->mk", Nv, np.einsum("ma,mabk->mbk", Du, Hl))
        Xu = (Hu[:, :3] - X * Hu[:, 3:]) / Hp[:, 3:]
        Xv = (Hv[:, :3] - X * Hv[:, 3:]) / Hp[:, 3:]
        return X, Xu, Xv

    def blob(self):
        if self._blob is None:
            ns = _nurbs_surface(self.p, self.q, self.c, self.w, list(self.ku), list(self.kv))
            if not ns.IsValid:
                raise CutError("surface not valid")
            self._blob = onbrep.blob(ns)
        return self._blob

    def manifold(self):
        """Closed mesh of the surface; every vertex carries (u, v)."""
        us, vs = self.us, self.vs
        A, B = len(us), len(vs)
        Bu = _basis(self.nu, self.p, self.ku, us)
        Bv = _basis(self.nv, self.q, self.kv, vs)
        Hg = np.einsum("bj,ajk->abk", Bv, np.tensordot(Bu, self.H, axes=(1, 0)))
        G = Hg[:, :, :3] / Hg[:, :, 3:]
        idx = np.arange(A * B).reshape(A, B)
        canon = idx.copy()
        if self.seam[0]:
            canon[-1] = canon[0]
            G[-1] = G[0]
        if self.seam[1]:
            canon[:, -1] = canon[:, 0]
            G[:, -1] = G[:, 0]
        if self.pole["W"]:
            canon[0] = canon[0, 0]
            G[0] = G[0, 0]
        if self.pole["E"]:
            canon[-1] = canon[-1, 0]
            G[-1] = G[-1, 0]
        if self.pole["S"]:
            canon[:, 0] = canon[0, 0]
            G[:, 0] = G[0, 0]
        if self.pole["N"]:
            canon[:, -1] = canon[0, -1]
            G[:, -1] = G[0, -1]
        a, b, c2, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        F = np.concatenate([np.stack([a, b, c2], 1), np.stack([a, c2, d], 1)])
        cf = canon.ravel()[F]
        F = F[(cf[:, 0] != cf[:, 1]) & (cf[:, 1] != cf[:, 2]) & (cf[:, 0] != cf[:, 2])]
        V = G.reshape(-1, 3)
        tri = V[F]
        if np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() < 0:
            F = F[:, ::-1]
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        props = np.ascontiguousarray(np.concatenate([V, uu.reshape(-1, 1), vv.reshape(-1, 1)], axis=1), np.float64)
        cflat = canon.ravel()
        frm = np.flatnonzero(cflat != idx.ravel())
        # a face id per triangle: the boolean then never merges triangles of a flat part (a cap) into
        # ones that would straddle the seam
        mesh = _m.Mesh64(vert_properties=props, tri_verts=np.ascontiguousarray(F, np.uint64),
                         face_id=np.arange(len(F), dtype=np.uint64),
                         merge_from_vert=np.ascontiguousarray(frm, np.uint64),
                         merge_to_vert=np.ascontiguousarray(cflat[frm], np.uint64))
        man = _m.Manifold(mesh)
        if man.status() != _m.Error.NoError or man.is_empty():
            raise NotSolid("mesh not closed: %s" % man.status())
        return man.as_original()  # gives the mesh its own id, kept by every triangle through the booleans


# ---------------------------------------------------------------- mesh result -> Brep
def _pids(nv, frm, to):
    pid = np.arange(nv)
    if frm is not None and len(frm):
        pid[np.asarray(frm, np.int64)] = np.asarray(to, np.int64)
        for _ in range(64):
            nxt = pid[pid]
            if (nxt == pid).all():
                break
            pid = nxt
    return pid


def _polyline(points, dim):
    """Degree 1 NURBS curve through the points -> (encoded bytes, domain)."""
    pts = np.asarray(points, float)
    n = len(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(np.maximum(seg, 1e-12))])
    nc = rhino3dm.NurbsCurve(dim, False, 2, n)
    for i in range(n):
        x = pts[i]
        nc.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
    for i in range(n):
        nc.Knots[i] = float(t[i])
    return onbrep.blob(nc), (0.0, float(t[-1]))


def _solve_mirror_vertex_pair(sf0, u0, sf1, u1, ax, c0, lock0, lock1, lo0, hi0, lo1, hi1, lim0, lim1):
    """Exact plane-surface projection for a mirror-pair vertex lying on x_ax = c0."""
    u0 = u0.copy()
    u1 = u1.copy()
    lk0 = np.asarray(lock0, bool)
    lk1 = np.asarray(lock1, bool)
    for _ in range(12):
        X0, Xu0, Xv0 = sf0.eval(u0[None, 0], u0[None, 1], True)
        fx = float(X0[0, ax] - c0)
        if abs(fx) <= 1e-13:
            break
        g = np.array([0.0 if lk0[0] else float(Xu0[0, ax]), 0.0 if lk0[1] else float(Xv0[0, ax])])
        g2 = float(g @ g)
        if g2 <= 1e-24:
            break
        step = np.clip(-(fx / g2) * g, -lim0, lim0)
        nu0 = np.clip(u0 + step, lo0, hi0)
        if np.linalg.norm(nu0 - u0) <= 1e-15:
            break
        u0 = nu0
    X0 = sf0.eval(u0[None, 0], u0[None, 1])[0]
    best_u1, best_d = u1.copy(), float(np.linalg.norm(sf1.eval(u1[None, 0], u1[None, 1])[0] - X0))
    for _ in range(14):
        if best_d <= 1e-13:
            break
        X1, Xu1, Xv1 = sf1.eval(u1[None, 0], u1[None, 1], True)
        r = X1[0] - X0
        d = float(np.linalg.norm(r))
        if d < best_d:
            best_d = d
            best_u1 = u1.copy()
        c0v = np.zeros(3) if lk1[0] else Xu1[0]
        c1v = np.zeros(3) if lk1[1] else Xv1[0]
        a = float(c0v @ c0v)
        b = float(c0v @ c1v)
        c = float(c1v @ c1v)
        g0 = float(c0v @ r)
        g1 = float(c1v @ r)
        lam = 1e-12 * (a + c) + 1e-28
        det = (a + lam) * (c + lam) - b * b
        if abs(det) <= 1e-36:
            break
        step = np.array([-((c + lam) * g0 - b * g1) / det, -((a + lam) * g1 - b * g0) / det])
        u1 = np.clip(u1 + np.clip(step, -lim1, lim1), lo1, hi1)
    X1f = sf1.eval(u1[None, 0], u1[None, 1])[0]
    if float(np.linalg.norm(X1f - X0)) < best_d:
        best_u1 = u1
    return u0, best_u1


def _refine(surfs, node_pid, node_sid, node_uv, node_lock, prim, skip, X, gaps=None, mirror_planes=None):
    """Pull the vertices shared by two or more surfaces onto the real intersection of those surfaces.

    prim: {pid: {sid: [node, node...]}} (first node of each surface is solved, the others follow it).
    Changes node_uv and X in place; gaps (array per pid), when given, receives the gap left at each vertex.
    -> (number refined, number left as sampled, worst gap left)."""
    by_k = {}
    for pid, by in prim.items():
        if len(by) < 2 or pid in skip:
            continue
        by_k.setdefault(len(by), []).append(pid)
    done = kept = 0
    worst = 0.0
    for k, pids in by_k.items():
        n = len(pids)
        keys = [sorted(prim[pid]) for pid in pids]
        sid = np.array(keys)                                                    # (n, k)
        nodes = np.array([[prim[pid][s][0] for s in key] for pid, key in zip(pids, keys)])
        uv = node_uv[nodes].copy()
        lock = node_lock[nodes]
        used = [int(a) for a in np.unique(sid)]
        lo = np.array([surfs[int(a)].lo for a in sid.ravel()]).reshape(n, k, 2)
        hi = np.array([surfs[int(a)].hi for a in sid.ravel()]).reshape(n, k, 2)
        lim = 2.0 * np.array([surfs[int(a)].cell for a in sid.ravel()]).reshape(n, k, 2)
        scale = max(surfs[a].size for a in used)

        def evaluate(rows):
            """Points and derivatives for the given vertices: one call per surface."""
            Xs = np.zeros((len(rows), k, 3))
            Xu = np.zeros((len(rows), k, 3))
            Xv = np.zeros((len(rows), k, 3))
            sub, uvr = sid[rows], uv[rows]
            for a in used:
                m = sub == a
                if m.any():
                    Xs[m], Xu[m], Xv[m] = surfs[a].eval(uvr[m][:, 0], uvr[m][:, 1], True)
            r = (Xs[:, :-1] - Xs[:, 1:]).reshape(len(rows), 3 * (k - 1))
            return Xs, Xu, Xv, r

        rows = np.arange(n)
        Xs, Xu, Xv, r = evaluate(rows)
        first = np.abs(r).max(axis=1)
        best_uv, best = uv.copy(), first.copy()
        tol = 1e-11 * scale
        stall = np.zeros(n, np.int64)
        for _ in range(14):
            act = np.abs(r).max(axis=1) > tol
            if not act.any():
                break
            rows, Xu, Xv, r = rows[act], Xu[act], Xv[act], r[act]
            J = np.zeros((len(rows), 3 * (k - 1), 2 * k))
            for j in range(k - 1):
                J[:, 3 * j: 3 * j + 3, 2 * j] += Xu[:, j]
                J[:, 3 * j: 3 * j + 3, 2 * j + 1] += Xv[:, j]
                J[:, 3 * j: 3 * j + 3, 2 * j + 2] -= Xu[:, j + 1]
                J[:, 3 * j: 3 * j + 3, 2 * j + 3] -= Xv[:, j + 1]
            J = J * (~lock[rows].reshape(len(rows), 1, 2 * k))
            step = -np.einsum("nij,nj->ni", np.linalg.pinv(J, rcond=RCOND), r).reshape(len(rows), k, 2)
            step = np.clip(step, -lim[rows], lim[rows])
            uv[rows] = np.clip(uv[rows] + step, lo[rows], hi[rows])
            Xs, Xu, Xv, r = evaluate(rows)
            res = np.abs(r).max(axis=1)
            better = res < best[rows]
            gain = better & (best[rows] - res > 1e-13 * scale)
            br = rows[better]
            best_uv[br] = uv[br]
            best[br] = res[better]
            stall[rows] = np.where(gain, 0, stall[rows] + 1)
            go = stall[rows] < 3  # three rounds without progress: a grazing cut, leave it at its best
            rows, Xu, Xv, r = rows[go], Xu[go], Xv[go], r[go]
            if not len(rows):
                break
        uv = best_uv
        Xs = evaluate(np.arange(n))[0]
        Pm = Xs.mean(axis=1)
        good = best <= first
        for i, pid in enumerate(pids):
            if mirror_planes and k == 2:
                mkey = (min(int(keys[i][0]), int(keys[i][1])), max(int(keys[i][0]), int(keys[i][1])))
                if mkey in mirror_planes:
                    ax_m, c0_m = mirror_planes[mkey]
                    u0_m, u1_m = _solve_mirror_vertex_pair(
                        surfs[int(keys[i][0])], node_uv[prim[pid][keys[i][0]][0]],
                        surfs[int(keys[i][1])], node_uv[prim[pid][keys[i][1]][0]],
                        ax_m, c0_m,
                        node_lock[prim[pid][keys[i][0]][0]], node_lock[prim[pid][keys[i][1]][0]],
                        lo[i, 0], hi[i, 0], lo[i, 1], hi[i, 1], lim[i, 0], lim[i, 1],
                    )
                    best_uv[i, 0] = u0_m
                    best_uv[i, 1] = u1_m
                    q0_m = surfs[int(keys[i][0])].eval(u0_m[None, 0], u0_m[None, 1])[0]
                    q1_m = surfs[int(keys[i][1])].eval(u1_m[None, 0], u1_m[None, 1])[0]
                    Pm[i] = 0.5 * (q0_m + q1_m)
                    best[i] = float(np.abs(q0_m - q1_m).max())
                    good[i] = True
            if not good[i]:
                kept += 1
                worst = max(worst, float(first[i]))
                if gaps is not None:
                    gaps[pid] = first[i]
                continue
            done += 1
            worst = max(worst, float(best[i]))
            if gaps is not None:
                gaps[pid] = best[i]
            X[pid] = Pm[i]
            for j, a in enumerate(keys[i]):
                lst = prim[pid][a]
                node_uv[lst[0]] = best_uv[i, j]
                for other in lst[1:]:
                    free = ~node_lock[other]
                    node_uv[other][free] = best_uv[i, j][free]
    return done, kept, worst


def _step(sf):
    """Typical distance between neighbouring sample points of a surface, along its finer direction."""
    h = getattr(sf, "_step", None)
    if h is None:
        uu, vv = np.meshgrid(sf.us, sf.vs, indexing="ij")
        G = sf.eval(uu.ravel(), vv.ravel()).reshape(len(sf.us), len(sf.vs), 3)
        runs = [np.linalg.norm(np.diff(G, axis=ax), axis=2) for ax in (0, 1)]
        cand = [float(x[x > 0].mean()) for x in runs if (x > 0).any()]
        h = sf._step = min(cand) if cand else float(sf.size)
    return h


def _project(sf, X, uv, rounds=12):
    """(u, v) of the points of the surface nearest to X, searched from the given (u, v)."""
    uv = np.array(uv, float)
    lim = 2.0 * sf.cell
    for _ in range(rounds):
        S, Su, Sv = sf.eval(uv[:, 0], uv[:, 1], True)
        r = S - X
        a, b, c = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
        g0, g1 = (Su * r).sum(1), (Sv * r).sum(1)
        lam = 1e-12 * (a + c) + 1e-30
        det = (a + lam) * (c + lam) - b * b
        step = np.stack([-((c + lam) * g0 - b * g1) / det, -((a + lam) * g1 - b * g0) / det], 1)
        uv = np.clip(uv + np.clip(step, -lim, lim), sf.lo, sf.hi)
    return uv


def _mend_uv(P, T, tsid, surfs, UV):
    """Corners whose (u, v) does not give their own point get the (u, v) that does. -> number mended.

    The boolean interpolates (u, v) for the vertices it creates. On an edge that lies along a seam it can
    blend the two sides (u = 0.4 between neighbours at 0.01 and 0.98), a value that belongs to a place far
    away on the surface; everything built on it afterwards (seam side, trim curve, the start of the
    refinement) would be wrong. Such a corner is searched again from a sound corner of its own triangle,
    which also puts it on that triangle's side of the seam."""
    mended = 0
    for s in np.unique(tsid):
        sf = surfs[int(s)]
        m = np.flatnonzero(tsid == s)
        uv3 = UV[m]
        X3 = P[T[m]][:, :, :3]
        d = np.linalg.norm(sf.eval(uv3[:, :, 0].ravel(), uv3[:, :, 1].ravel()) - X3.reshape(-1, 3), axis=1).reshape(-1, 3)
        thr = 0.5 * _step(sf)
        rows, cols = np.nonzero(d > thr)
        if not len(rows):
            continue
        best = d[rows].argmin(axis=1)
        ok = d[rows, best] <= thr
        rows, cols, best = rows[ok], cols[ok], best[ok]
        if not len(rows):
            continue
        new = _project(sf, X3[rows, cols], uv3[rows, best])
        dn = np.linalg.norm(sf.eval(new[:, 0], new[:, 1]) - X3[rows, cols], axis=1)
        acc = dn < d[rows, cols]
        uv3[rows[acc], cols[acc]] = new[acc]
        UV[m] = uv3
        mended += int(acc.sum())
    return mended


def _boehm_insert_any(U, H, d, t):
    """Single Boehm knot insertion at parameter t for a clamped degree-d homogeneous spline (U, H)."""
    k = int(np.searchsorted(U, t, side="right")) - 1
    n = len(H)
    Q = np.empty((n + 1,) + H.shape[1:], float)
    Q[:k - d + 1] = H[:k - d + 1]
    Q[k + 1:] = H[k:]
    for i in range(k - d + 1, k + 1):
        den = U[i + d] - U[i]
        a = 0.0 if den <= 0.0 else (t - U[i]) / den
        Q[i] = (1.0 - a) * H[i - 1] + a * H[i]
    return np.insert(U, k + 1, t), Q


def _relocate_surf_seam(sf, ax, delta):
    """Return a copy of periodic Surf `sf` with axis `ax`'s clamped seam shifted by `delta` (machine-exact)."""
    import copy
    d = sf.p if ax == 0 else sf.q
    U = sf.ku if ax == 0 else sf.kv
    H = sf.H if ax == 0 else sf.H.transpose(1, 0, 2)
    lo, hi = float(U[d]), float(U[len(H)])
    rng = hi - lo
    delta = float(delta) % rng
    if delta <= 1e-9 * rng or rng - delta <= 1e-9 * rng:
        return sf
    tc = lo + delta
    Uw, Hw = U.copy(), H.copy()
    tol_k = 1e-11 * max(rng, 1.0)
    while int(np.sum(np.abs(Uw - tc) < tol_k)) < d:
        Uw, Hw = _boehm_insert_any(Uw, Hw, d, tc)
    i0 = int(np.flatnonzero(np.abs(Uw - tc) < tol_k)[0])
    H_left = Hw[:i0]
    U_left = np.concatenate([Uw[:i0], np.full(d + 1, tc)])
    H_right = Hw[i0 - 1:]
    U_right = np.concatenate([np.full(d + 1, tc), Uw[i0 + d:]])
    t_join = lo + (rng - delta)
    H_new = np.concatenate([H_right[:-1], H_left], axis=0)
    H_new[-1] = H_new[0]
    U_new = np.concatenate([U_right[:-d - 1] - delta, np.full(d, t_join), U_left[d + 1:] + (rng - delta)])
    U_new[:d + 1] = lo
    U_new[-d - 1:] = hi
    sf2 = copy.copy(sf)
    if ax == 0:
        sf2.H, sf2.ku, sf2.nu = H_new, U_new, len(H_new)
    else:
        sf2.H, sf2.kv, sf2.nv = H_new.transpose(1, 0, 2), U_new, len(H_new)
    sf2.w = sf2.H[:, :, 3]
    sf2.c = sf2.H[:, :, :3] / sf2.w[:, :, None]
    if sf2.seam[0]:
        sf2.c[-1] = sf2.c[0]
    if sf2.seam[1]:
        sf2.c[:, -1] = sf2.c[:, 0]
    sf2._blob = None
    sf2._cks = None
    return sf2


def _is_pole_corners(sf, uv_arr):
    pm = np.zeros(uv_arr.shape[:-1], bool)
    for side, xp, val in (("W", 0, sf.lo[0]), ("E", 0, sf.hi[0]), ("S", 1, sf.lo[1]), ("N", 1, sf.hi[1])):
        if sf.pole[side]:
            pm |= np.abs(uv_arr[..., xp] - val) < 1e-8 * sf.range[xp]
    return pm


def _split_mesh_at_seam_line(Xp_arr, PT_arr, tsid_arr, UV_arr, surfs, s_target, ax, v_cut):
    """Bisect any triangles on `s_target` that strictly straddle `v_cut` across both incident manifold triangles."""
    sf = surfs[s_target]
    rng = float(sf.range[ax])
    eps_w = 1e-7 * rng
    changed = False
    for _ in range(8):
        m_tris = np.flatnonzero(tsid_arr == s_target)
        if not len(m_tris):
            break
        uv_s = UV_arr[m_tris]
        pm = _is_pole_corners(sf, uv_s)
        w = np.mod(uv_s[:, :, ax] - v_cut, rng)
        w = np.where((w < eps_w) | (rng - w < eps_w), 0.0, w)

        cand_edges = {}
        for k in range(3):
            k1 = (k + 1) % 3
            mask_e = (~pm[:, k]) & (~pm[:, k1]) & (w[:, k] > 0.0) & (w[:, k1] > 0.0) & (np.abs(w[:, k] - w[:, k1]) > 0.5 * rng)
            for li_t in np.flatnonzero(mask_e):
                t_idx = int(m_tris[li_t])
                pa, pb = int(PT_arr[t_idx, k]), int(PT_arr[t_idx, k1])
                if pa == pb:
                    continue
                w0, w1 = float(w[li_t, k]), float(w[li_t, k1])
                s0 = w0 - rng if w0 > 0.5 * rng else w0
                s1 = w1 - rng if w1 > 0.5 * rng else w1
                if s0 * s1 >= 0.0:
                    continue
                al = -s0 / (s1 - s0)
                u_o = (1.0 - al) * float(uv_s[li_t, k, 1 - ax]) + al * float(uv_s[li_t, k1, 1 - ax])
                ek = (min(pa, pb), max(pa, pb))
                if ek not in cand_edges:
                    cand_edges[ek] = (al if pa < pb else (1.0 - al), u_o)
        if not cand_edges:
            break

        big = len(Xp_arr) + 2
        ck_arr = np.array(sorted(cand_edges.keys()), np.int64)
        ck_hash = ck_arr[:, 0] * big + ck_arr[:, 1]
        e01 = np.sort(PT_arr[:, [0, 1]], axis=1)
        e12 = np.sort(PT_arr[:, [1, 2]], axis=1)
        e20 = np.sort(PT_arr[:, [2, 0]], axis=1)
        hit_tris = np.flatnonzero(
            np.isin(e01[:, 0] * big + e01[:, 1], ck_hash)
            | np.isin(e12[:, 0] * big + e12[:, 1], ck_hash)
            | np.isin(e20[:, 0] * big + e20[:, 1], ck_hash)
        )

        edge_tris = collections.defaultdict(list)
        for t_idx in hit_tris:
            t_idx = int(t_idx)
            pt = PT_arr[t_idx]
            for k in range(3):
                ek = (min(int(pt[k]), int(pt[(k + 1) % 3])), max(int(pt[k]), int(pt[(k + 1) % 3])))
                if ek in cand_edges:
                    edge_tris[ek].append(t_idx)

        busy_tris = set()
        active_edges = {}
        for ek, info in cand_edges.items():
            inc = edge_tris.get(ek, ())
            if inc and not any(t_i in busy_tris for t_i in inc):
                active_edges[ek] = info
                busy_tris.update(inc)
        if not active_edges:
            break

        new_X = []
        edge_new_pid = {}
        edge_xyz = {}
        base_pid = len(Xp_arr)
        for ek, (al_c, u_other) in active_edges.items():
            npid = base_pid + len(new_X)
            sids_inc = {int(tsid_arr[t_i]) for t_i in edge_tris[ek]}
            if len(sids_inc) == 1:
                uv_pt = [0.0, 0.0]
                uv_pt[ax] = v_cut
                uv_pt[1 - ax] = u_other
                xyz_m = sf.eval(np.array([uv_pt[0]]), np.array([uv_pt[1]]))[0]
            else:
                xyz_m = (1.0 - al_c) * Xp_arr[ek[0]] + al_c * Xp_arr[ek[1]]
            xyz_m = np.asarray(xyz_m, float)
            new_X.append(xyz_m)
            edge_new_pid[ek] = npid
            edge_xyz[ek] = xyz_m

        del_mask = np.zeros(len(PT_arr), bool)
        new_PT, new_tsid, new_UV = [], [], []
        for ek, npid in edge_new_pid.items():
            al_c, _ = active_edges[ek]
            xyz_m = edge_xyz[ek]
            for t_idx in edge_tris[ek]:
                pt = [int(PT_arr[t_idx, 0]), int(PT_arr[t_idx, 1]), int(PT_arr[t_idx, 2])]
                k0 = next(k for k in range(3) if (min(pt[k], pt[(k + 1) % 3]), max(pt[k], pt[(k + 1) % 3])) == ek)
                k1, k2 = (k0 + 1) % 3, (k0 + 2) % 3
                pa, pb, pc = pt[k0], pt[k1], pt[k2]
                al = al_c if pa < pb else (1.0 - al_c)
                ts_cur = int(tsid_arr[t_idx])
                uv_t = UV_arr[t_idx]
                uv0, uv1, uv2 = uv_t[k0], uv_t[k1], uv_t[k2]
                if ts_cur == s_target:
                    uvm = np.empty(2, float)
                    uvm[ax] = v_cut
                    uvm[1 - ax] = (1.0 - al) * float(uv0[1 - ax]) + al * float(uv1[1 - ax])
                else:
                    sf_m = surfs[ts_cur]
                    uvm = (1.0 - al) * uv0 + al * uv1
                    for ax_m in (0, 1):
                        if sf_m.seam[ax_m] and abs(uv0[ax_m] - uv1[ax_m]) > 0.5 * sf_m.range[ax_m]:
                            lo_m, rng_m = float(sf_m.lo[ax_m]), float(sf_m.range[ax_m])
                            w0_m = (uv0[ax_m] - lo_m) % rng_m
                            w1_m = (uv1[ax_m] - lo_m) % rng_m
                            if w0_m - w1_m > 0.5 * rng_m:
                                w1_m += rng_m
                            elif w1_m - w0_m > 0.5 * rng_m:
                                w0_m += rng_m
                            uvm[ax_m] = lo_m + (((1.0 - al) * w0_m + al * w1_m) % rng_m)
                    uvm = _project(sf_m, xyz_m[None, :], uvm[None, :], rounds=6)[0]
                del_mask[t_idx] = True
                new_PT.append((pa, npid, pc))
                new_PT.append((npid, pb, pc))
                new_tsid.append(ts_cur)
                new_tsid.append(ts_cur)
                new_UV.append(np.vstack([uv0, uvm, uv2]))
                new_UV.append(np.vstack([uvm, uv1, uv2]))

        Xp_arr = np.vstack([Xp_arr, np.asarray(new_X, float)])
        PT_arr = np.vstack([PT_arr[~del_mask], np.asarray(new_PT, np.int64)])
        tsid_arr = np.concatenate([tsid_arr[~del_mask], np.asarray(new_tsid, np.int64)])
        UV_arr = np.vstack([UV_arr[~del_mask], np.asarray(new_UV, float)])
        changed = True
    return Xp_arr, PT_arr, tsid_arr, UV_arr, changed


def _assign_shifted_seam_uv(sf, uv_s, ax, v_cut):
    """Vectorized mapping of triangle corner UVs on periodic axis `ax` into `[lo, hi]` after shifting seam to `v_cut`."""
    lo, hi, rng = float(sf.lo[ax]), float(sf.hi[ax]), float(sf.range[ax])
    pm = _is_pole_corners(sf, uv_s)
    w = np.mod(uv_s[:, :, ax] - v_cut, rng)
    eps_w = 1e-7 * rng
    on_s = (~pm) & ((w < eps_w) | (rng - w < eps_w))
    w = np.where(on_s, 0.0, w)
    off = (~pm) & (~on_s)
    off_cnt = off.sum(axis=1)
    off_sum = np.where(off, w, 0.0).sum(axis=1)
    hi_tri = np.where(off_cnt > 0, (off_sum / np.maximum(off_cnt, 1)) > 0.5 * rng, False)
    w_adj = np.where(on_s, np.where(hi_tri[:, None], rng, 0.0), w)
    np_mask = ~pm
    out = np.clip(lo + w_adj, lo, hi)
    np_cnt = np_mask.sum(axis=1, keepdims=True)
    np_mean = np.where(np_mask, out, 0.0).sum(axis=1, keepdims=True) / np.maximum(np_cnt, 1)
    out = np.where(pm & (np_cnt > 0), np_mean, out)
    uv_new = uv_s.copy()
    uv_new[:, :, ax] = out
    return uv_new


def _relocate_periodic_seams(P, T, pid, tsid, surfs):
    """Relocate periodic surface seams away from surviving patch interiors and oscillating boundary cuts,
    and unwrap seam-straddling triangle UVs continuously without destructive seam-wall clamping."""
    surfs = dict(surfs)
    PT_arr = np.asarray(pid[T], np.int64).copy()
    tsid_arr = np.asarray(tsid, np.int64).copy()
    UV_arr = np.asarray(P[T][:, :, 3:5], float).copy()
    _mend_uv(P, T, tsid_arr, surfs, UV_arr)

    npos = int(pid.max()) + 1
    Xp_arr = np.zeros((npos, 3), float)
    Xp_arr[PT_arr.ravel()] = P[T.ravel(), :3]

    # Group triangle indices by surface id in O(N log N) once
    order_s = np.argsort(tsid_arr, kind="stable")
    sorted_s = tsid_arr[order_s]
    splits_s = np.flatnonzero(np.concatenate([[True], sorted_s[1:] != sorted_s[:-1], [True]]))
    s_to_tris = {int(sorted_s[splits_s[i]]): order_s[splits_s[i]:splits_s[i + 1]] for i in range(len(splits_s) - 1)}

    tier2_cands = []
    for s, m in s_to_tris.items():
        sf = surfs[s]
        if not (sf.seam[0] or sf.seam[1]):
            continue
        uv_s = UV_arr[m].copy()
        pm = _is_pole_corners(sf, uv_s)
        for ax in (0, 1):
            if not sf.seam[ax]:
                continue
            lo, hi, rng = float(sf.lo[ax]), float(sf.hi[ax]), float(sf.range[ax])
            vals = uv_s[:, :, ax]
            e_eps = 1e-8 * rng
            vals = np.where(np.abs(vals - lo) < e_eps, lo, np.where(np.abs(vals - hi) < e_eps, hi, vals))
            uv_s[:, :, ax] = vals
            np_vals = vals[~pm]
            if not len(np_vals):
                continue
            touches_seam = bool(((np_vals - lo) < 1e-4 * rng).any() and ((hi - np_vals) < 1e-4 * rng).any())
            w_all = np.mod(vals - lo, rng)
            cnt_np = (~pm).sum(axis=1)
            segs = []
            i3 = np.flatnonzero(cnt_np == 3)
            if len(i3):
                ws = np.sort(w_all[i3], axis=1)
                g0, g1, g2 = ws[:, 1] - ws[:, 0], ws[:, 2] - ws[:, 1], rng - (ws[:, 2] - ws[:, 0])
                mx = np.argmax(np.stack([g0, g1, g2], 1), axis=1)
                c2_m = mx == 2
                if c2_m.any():
                    segs.extend(zip(ws[c2_m, 0].tolist(), ws[c2_m, 2].tolist()))
                c0_m = mx == 0
                if c0_m.any():
                    segs.extend((float(v), rng) for v in ws[c0_m, 1])
                    segs.extend((0.0, float(v)) for v in ws[c0_m, 0])
                    touches_seam = True
                c1_m = mx == 1
                if c1_m.any():
                    segs.extend((float(v), rng) for v in ws[c1_m, 2])
                    segs.extend((0.0, float(v)) for v in ws[c1_m, 1])
                    touches_seam = True
            for ti in np.flatnonzero(cnt_np == 2):
                v2 = w_all[ti, ~pm[ti]]
                a, b = float(min(v2[0], v2[1])), float(max(v2[0], v2[1]))
                if b - a <= 0.5 * rng:
                    segs.append((a, b))
                else:
                    segs.append((b, rng))
                    segs.append((0.0, a))
                    touches_seam = True
            for ti in np.flatnonzero(cnt_np == 1):
                v1 = float(w_all[ti, ~pm[ti]][0])
                segs.append((v1, v1))

            segs.sort()
            merged = []
            for ai, bi in segs:
                if merged and ai <= merged[-1][1] + 1e-8 * rng:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], bi))
                else:
                    merged.append((ai, bi))
            gaps = [(merged[k + 1][0] - merged[k][1], 0.5 * (merged[k + 1][0] + merged[k][1])) for k in range(len(merged) - 1)]
            wg = (merged[0][0] + rng) - merged[-1][1]
            gaps.append((wg, (merged[-1][1] + 0.5 * wg) % rng))
            best_gap, best_mid = max(gaps)

            if best_gap > 1e-3 * rng:
                if not touches_seam:
                    UV_arr[m] = uv_s
                    continue
                grid_c = (sf.us if ax == 0 else sf.vs)[1:-1] - lo
                dists = np.abs(((grid_c - best_mid + 0.5 * rng) % rng) - 0.5 * rng)
                delta = float(grid_c[int(dists.argmin())]) if (len(dists) and dists.min() <= 0.25 * best_gap) else float(best_mid)
                surfs[s] = sf = _relocate_surf_seam(sf, ax, delta)
                uv_s = _assign_shifted_seam_uv(sf, uv_s, ax, lo + delta)
                UV_arr[m] = uv_s
            else:
                UV_arr[m] = uv_s
                tier2_cands.append((s, ax))

    def build_mates(pt_a):
        ha = pt_a.ravel()
        hb = pt_a[:, [1, 2, 0]].ravel()
        bg = int(pt_a.max()) + 2
        ky = ha * bg + hb
        sr = np.argsort(ky, kind="stable")
        ks_ = ky[sr]
        ps = np.searchsorted(ks_, hb * bg + ha)
        ok_m = (ps < len(ks_)) & (ks_[np.minimum(ps, len(ks_) - 1)] == hb * bg + ha)
        return sr[np.minimum(ps, len(ks_) - 1)], bool(ok_m.all())

    if tier2_cands:
        M_arr, closed_ok = build_mates(PT_arr)
        if closed_ok:
            # Vectorized multi-surface (>=3 distinct surfaces) corner pids
            flat_p = PT_arr.ravel()
            flat_s = np.repeat(tsid_arr, 3)
            ord_ps = np.lexsort((flat_s, flat_p))
            fp_s, fs_s = flat_p[ord_ps], flat_s[ord_ps]
            uniq_mask = np.ones(len(fp_s), bool)
            uniq_mask[1:] = (fp_s[1:] != fp_s[:-1]) | (fs_s[1:] != fs_s[:-1])
            srf_deg = np.bincount(fp_s[uniq_mask], minlength=len(Xp_arr))
            corner_mask_pid = srf_deg >= 3

            dirty_mates = False
            for s, ax in tier2_cands:
                if dirty_mates:
                    M_arr, closed_ok = build_mates(PT_arr)
                    if not closed_ok:
                        break
                    if len(corner_mask_pid) < len(Xp_arr):
                        corner_mask_pid = np.pad(corner_mask_pid, (0, len(Xp_arr) - len(corner_mask_pid)))
                    dirty_mates = False
                sf = surfs[s]
                lo, hi, rng = float(sf.lo[ax]), float(sf.hi[ax]), float(sf.range[ax])
                m_tris = np.flatnonzero(tsid_arr == s)
                if len(m_tris) < 2:
                    continue
                uv_s = UV_arr[m_tris]
                pm = _is_pole_corners(sf, uv_s)
                local_ix = np.full(len(PT_arr), -1, np.int64)
                local_ix[m_tris] = np.arange(len(m_tris), dtype=np.int64)

                # Vectorized adjacency & boundary extraction on m_tris
                h_all = (m_tris[:, None] * 3 + np.arange(3)[None, :]).ravel()
                hm_all = M_arr[h_all]
                tm_all = hm_all // 3
                same_s = tsid_arr[tm_all] == s
                li_rep = np.repeat(np.arange(len(m_tris), dtype=np.int64), 3)
                k0_rep = np.tile(np.array([0, 1, 2], np.int64), len(m_tris))
                k1_rep = (k0_rep + 1) % 3

                int_idx = np.flatnonzero(same_s)
                lj_int = local_ix[tm_all[int_idx]]
                fwd = li_rep[int_idx] < lj_int
                int_f = int_idx[fwd]
                li_a = li_rep[int_f]
                lj_a = lj_int[fwd]
                k0_a = k0_rep[int_f]
                k1_a = k1_rep[int_f]
                hm_f = hm_all[int_f]
                km0_a = (hm_f % 3 + 1) % 3
                km1_a = hm_f % 3

                def find_p(arr, a):
                    while arr[a] != a:
                        arr[a] = arr[arr[a]]
                        a = arr[a]
                    return a

                par_3d = list(range(len(m_tris)))
                par_uv0 = list(range(len(m_tris)))
                ok0_arr = (pm[li_a, k0_a] & pm[lj_a, km0_a]) | (np.abs(uv_s[li_a, k0_a, ax] - uv_s[lj_a, km0_a, ax]) < 0.5 * rng)
                ok1_arr = (pm[li_a, k1_a] & pm[lj_a, km1_a]) | (np.abs(uv_s[li_a, k1_a, ax] - uv_s[lj_a, km1_a, ax]) < 0.5 * rng)
                uv_join = ok0_arr & ok1_arr
                for idx_e in range(len(li_a)):
                    a_i, b_i = int(li_a[idx_e]), int(lj_a[idx_e])
                    ra, rb = find_p(par_3d, a_i), find_p(par_3d, b_i)
                    if ra != rb:
                        par_3d[rb] = ra
                    if uv_join[idx_e]:
                        ua, ub = find_p(par_uv0, a_i), find_p(par_uv0, b_i)
                        if ua != ub:
                            par_uv0[ub] = ua
                n_3d = len({find_p(par_3d, i) for i in range(len(m_tris))})
                n_uv0 = len({find_p(par_uv0, i) for i in range(len(m_tris))})
                if n_uv0 <= n_3d:
                    continue

                bnd_idx = np.flatnonzero(~same_s)
                li_b, k0_b, k1_b = li_rep[bnd_idx], k0_rep[bnd_idx], k1_rep[bnd_idx]
                valid_b = ~(pm[li_b, k0_b] & pm[li_b, k1_b])
                li_b, k0_b, k1_b = li_b[valid_b], k0_b[valid_b], k1_b[valid_b]
                ka_b = np.where(pm[li_b, k0_b], k1_b, k0_b)
                kb_b = np.where(pm[li_b, k1_b], k0_b, k1_b)
                bnd_arr = np.column_stack([uv_s[li_b, ka_b, ax], uv_s[li_b, kb_b, ax]]) if len(li_b) else np.zeros((0, 2))

                pt_s = PT_arr[m_tris]
                c_hit = corner_mask_pid[pt_s] & (~pm)
                corner_arr = np.unique(np.mod(uv_s[:, :, ax][c_hit] - lo, rng)) if c_hit.any() else np.empty(0)

                raw_grid = (sf.us if ax == 0 else sf.vs)[1:-1]
                step_g = max(1, len(raw_grid) // 48)
                cands = raw_grid[::step_g]
                best_score = None
                best_vcut = None
                eps_c = 1e-7 * rng

                for v_cut in cands:
                    v_cut = float(v_cut)
                    d_off = v_cut - lo
                    if len(corner_arr):
                        cd = np.abs(((corner_arr - d_off + 0.5 * rng) % rng) - 0.5 * rng)
                        if cd.min() < 2e-3 * rng:
                            continue
                    w = np.mod(uv_s[:, :, ax] - v_cut, rng)
                    on_s = (~pm) & ((w < eps_c) | (rng - w < eps_c))
                    w = np.where(on_s, 0.0, w)
                    off = (~pm) & (~on_s)
                    off_cnt = off.sum(axis=1)
                    wo_min = np.where(off, w, np.inf).min(axis=1)
                    wo_max = np.where(off, w, -np.inf).max(axis=1)
                    strad_t = (off_cnt >= 2) & ((wo_max - wo_min) > 0.5 * rng)
                    hi_f = np.where(off_cnt > 0, (np.where(off, w, 0.0).sum(axis=1) / np.maximum(off_cnt, 1)) > 0.5 * rng, False)
                    w_adj = np.where(on_s, np.where(hi_f[:, None], rng, 0.0), w)
                    np_cnt = (~pm).sum(axis=1)
                    w_mid = np.where(np_cnt > 0, np.where(~pm, w_adj, 0.0).sum(axis=1) / np.maximum(np_cnt, 1), 0.5 * rng)

                    par_c = list(range(len(m_tris)))
                    can_join = (~strad_t[li_a]) & (~strad_t[lj_a]) & (np.abs(w_mid[li_a] - w_mid[lj_a]) < 0.5 * rng)
                    for idx_e in np.flatnonzero(can_join):
                        ua, ub = find_p(par_c, int(li_a[idx_e])), find_p(par_c, int(lj_a[idx_e]))
                        if ua != ub:
                            par_c[ub] = ua
                    non_strad = np.flatnonzero(~strad_t)
                    n_uv_c = len({find_p(par_c, int(i)) for i in non_strad}) if len(non_strad) else n_uv0
                    if len(bnd_arr):
                        wb = np.mod(bnd_arr - v_cut, rng)
                        on_b = (wb < eps_c) | (rng - wb < eps_c)
                        b_cross = int((on_b[:, 0] | on_b[:, 1] | (np.abs(wb[:, 0] - wb[:, 1]) > 0.5 * rng)).sum())
                        clr = float(np.minimum(wb, rng - wb).min())
                    else:
                        b_cross = 0
                        clr = 0.5 * rng
                    sc = (n_uv_c, b_cross, int(strad_t.sum()), -clr)
                    if best_score is None or sc < best_score:
                        best_score = sc
                        best_vcut = v_cut

                if best_vcut is not None and best_score[0] < n_uv0:
                    Xp_arr, PT_arr, tsid_arr, UV_arr, did_split = _split_mesh_at_seam_line(
                        Xp_arr, PT_arr, tsid_arr, UV_arr, surfs, s, ax, best_vcut
                    )
                    dirty_mates = dirty_mates or did_split
                    surfs[s] = sf_new = _relocate_surf_seam(sf, ax, best_vcut - lo)
                    m_now = np.flatnonzero(tsid_arr == s)
                    UV_arr[m_now] = _assign_shifted_seam_uv(sf_new, UV_arr[m_now], ax, best_vcut)

    # Continuously bisect any remaining genuine off-seam straddling triangles instead of wall-clamping
    order_s2 = np.argsort(tsid_arr, kind="stable")
    sorted_s2 = tsid_arr[order_s2]
    splits_s2 = np.flatnonzero(np.concatenate([[True], sorted_s2[1:] != sorted_s2[:-1], [True]]))
    strad_jobs = []
    for i in range(len(splits_s2) - 1):
        s = int(sorted_s2[splits_s2[i]])
        sf = surfs[s]
        if not (sf.seam[0] or sf.seam[1]):
            continue
        m_now = order_s2[splits_s2[i]:splits_s2[i + 1]]
        uv_now = UV_arr[m_now]
        pm = _is_pole_corners(sf, uv_now)
        for ax in (0, 1):
            if not sf.seam[ax]:
                continue
            lo, rng = float(sf.lo[ax]), float(sf.range[ax])
            w = np.mod(uv_now[:, :, ax] - lo, rng)
            eps_w = 1e-6 * rng
            off = (~pm) & (w >= eps_w) & (rng - w >= eps_w)
            wo_min = np.where(off, w, np.inf).min(axis=1)
            wo_max = np.where(off, w, -np.inf).max(axis=1)
            if ((off.sum(axis=1) >= 2) & ((wo_max - wo_min) > 0.5 * rng)).any():
                strad_jobs.append((s, ax))
    for s, ax in strad_jobs:
        sf = surfs[s]
        lo = float(sf.lo[ax])
        Xp_arr, PT_arr, tsid_arr, UV_arr, _ = _split_mesh_at_seam_line(
            Xp_arr, PT_arr, tsid_arr, UV_arr, surfs, s, ax, lo
        )
        m_now = np.flatnonzero(tsid_arr == s)
        UV_arr[m_now] = _assign_shifted_seam_uv(sf, UV_arr[m_now], ax, lo)

    nt_out = len(PT_arr)
    P_out = np.empty((nt_out * 3, 5), float)
    P_out[:, :3] = Xp_arr[PT_arr.ravel()]
    P_out[:, 3:5] = UV_arr.reshape(-1, 2)
    T_out = np.arange(nt_out * 3, dtype=np.int64).reshape(nt_out, 3)
    pid_out = PT_arr.ravel()
    return P_out, T_out, pid_out, tsid_arr, surfs


def build_brep(P, T, pid, tsid, surfs, refine=True, _pass=0, mirror_planes=None):
    """One closed piece of the mesh result -> the lists for onbrep.encode_brep plus statistics.

    P: (n, 5) x y z u v per property vertex; T: (m, 3); pid: position id per property vertex;
    tsid: surface key per triangle; surfs: {key: Surf}."""
    P = np.asarray(P, float)
    T = np.asarray(T, np.int64)
    nt = len(T)
    PT = pid[T]
    keep = (PT[:, 0] != PT[:, 1]) & (PT[:, 1] != PT[:, 2]) & (PT[:, 0] != PT[:, 2])
    if not keep.all():
        T, PT, tsid = T[keep], PT[keep], tsid[keep]
        nt = len(T)
    if _pass == 0:
        P, T, pid, tsid, surfs = _relocate_periodic_seams(P, T, pid, tsid, surfs)
        nt = len(T)
        PT = pid[T]
    while _pass:  # welding can leave two triangles back to back on the same three vertices: drop both
        srt3 = np.sort(PT, axis=1)
        _, inv3, cnt3 = np.unique(srt3, axis=0, return_inverse=True, return_counts=True)
        dup = cnt3[inv3.ravel()] > 1
        if not dup.any():
            break
        T, PT, tsid = T[~dup], PT[~dup], tsid[~dup]
        nt = len(T)
        if not nt:
            raise CutError("nothing left after welding")
    UV = P[T][:, :, 3:5].copy()
    POLE = np.zeros((nt, 3), bool)
    FREE = np.zeros((nt, 3), np.int8)
    sids = np.unique(tsid)
    stats_straddle = [0]
    for s in sids:
        sf = surfs[int(s)]
        m = tsid == s
        uv = UV[m]
        for x in (0, 1):
            e = 1e-9 * sf.range[x]
            uv[:, :, x][np.abs(uv[:, :, x] - sf.lo[x]) < e] = sf.lo[x]
            uv[:, :, x][np.abs(uv[:, :, x] - sf.hi[x]) < e] = sf.hi[x]
        pole, free = POLE[m], FREE[m]
        for side, x, val in (("W", 0, sf.lo[0]), ("E", 0, sf.hi[0]), ("S", 1, sf.lo[1]), ("N", 1, sf.hi[1])):
            if sf.pole[side]:
                at = uv[:, :, x] == val
                pole |= at
                free[at] = 1 - x
        for x in (0, 1):
            if not sf.seam[x]:
                continue
            # Non-pole corners sitting right on the seam take the side (lo vs hi) of their triangle's interior corners
            vals = uv[:, :, x]
            lo_x, hi_x, rng_x = float(sf.lo[x]), float(sf.hi[x]), float(sf.range[x])
            on_seam = (~pole) & ((vals == lo_x) | (vals == hi_x))
            if on_seam.any():
                off_seam = (~pole) & (~on_seam)
                for ti in np.flatnonzero(on_seam.any(axis=1)):
                    if off_seam[ti].any():
                        hi_side = float(vals[ti, off_seam[ti]].mean()) > lo_x + 0.5 * rng_x
                        vals[ti, on_seam[ti]] = hi_x if hi_side else lo_x
                        stats_straddle[0] += 1
        UV[m], POLE[m], FREE[m] = uv, pole, free

    # ---- nodes: (position, surface, side of the seam). Corners of one node share one (u, v).
    cp, cs = PT.ravel(), np.repeat(tsid, 3)
    cuv, cpole = UV.reshape(-1, 2), POLE.ravel()
    live = np.flatnonzero(~cpole)
    order = np.lexsort((cs[live], cp[live]))
    lv = live[order]
    newg = np.ones(len(lv), bool)
    newg[1:] = (cp[lv][1:] != cp[lv][:-1]) | (cs[lv][1:] != cs[lv][:-1])
    gid = np.cumsum(newg) - 1
    ng = int(gid[-1]) + 1 if len(gid) else 0
    side = np.zeros((len(lv), 2), np.int64)
    split = np.zeros((ng, 2), bool)
    rng = np.array([surfs[int(s)].range for s in cs[lv]]) if len(lv) else np.zeros((0, 2))
    lo = np.array([surfs[int(s)].lo for s in cs[lv]]) if len(lv) else np.zeros((0, 2))
    seamf = np.array([surfs[int(s)].seam for s in cs[lv]]) if len(lv) else np.zeros((0, 2), bool)
    for x in (0, 1):
        mn = np.full(ng, np.inf)
        mx = np.full(ng, -np.inf)
        np.minimum.at(mn, gid, cuv[lv, x])
        np.maximum.at(mx, gid, cuv[lv, x])
        sp = (mx - mn)[gid] > 0.5 * rng[:, x]
        sp &= seamf[:, x]
        side[:, x] = np.where(sp, (cuv[lv, x] > lo[:, x] + 0.5 * rng[:, x]).astype(np.int64), 0)
        np.logical_or.at(split[:, x], gid, sp)
    nkey = gid * 4 + side[:, 0] * 2 + side[:, 1]
    uq, inv = np.unique(nkey, return_inverse=True)
    nn = len(uq)
    CN = np.full(nt * 3, -1, np.int64)
    CN[lv] = inv
    node_pid = np.zeros(nn, np.int64)
    node_sid = np.zeros(nn, np.int64)
    node_pid[inv] = cp[lv]
    node_sid[inv] = cs[lv]
    node_lock = np.zeros((nn, 2), bool)
    node_lock[inv] = split[gid]
    cnt = np.zeros(nn)
    np.add.at(cnt, inv, 1.0)
    node_uv = np.zeros((nn, 2))
    for x in (0, 1):
        acc = np.zeros(nn)
        np.add.at(acc, inv, cuv[lv, x])
        node_uv[:, x] = acc / cnt
        # a locked coordinate sits exactly on the seam
        lk = node_lock[:, x]
        if lk.any():
            slo = np.array([surfs[int(s)].lo[x] for s in node_sid[lk]])
            shi = np.array([surfs[int(s)].hi[x] for s in node_sid[lk]])
            node_uv[lk, x] = np.where(node_uv[lk, x] > (slo + shi) / 2, shi, slo)
    CN = CN.reshape(nt, 3)

    X = {}
    npos = int(pid.max()) + 1
    Xp = np.zeros((npos, 3))
    Xp[pid[T.ravel()]] = P[T.ravel(), :3]
    pole_pids = set(int(v) for v in np.unique(PT[POLE]))
    prim = {}
    for nd in range(nn):
        prim.setdefault(int(node_pid[nd]), {}).setdefault(int(node_sid[nd]), []).append(nd)
    stats = {"refined": 0, "sampled": 0, "gap": 0.0, "straddle": stats_straddle[0], "triangles": nt}
    gap_at = np.zeros(npos)  # per position: how far apart its surfaces still are there
    if refine:
        d, k, w = _refine(surfs, node_pid, node_sid, node_uv, node_lock, prim, pole_pids, Xp, gap_at, mirror_planes=mirror_planes)
        stats.update(refined=d, sampled=k, gap=w)

    # ---- half edges, mates, faces (= groups of triangles joined across interior edges)
    HA = PT.ravel()
    HB = PT[:, [1, 2, 0]].ravel()
    big = npos + 1
    key = HA * big + HB
    srt = np.argsort(key, kind="stable")
    ks = key[srt]
    if len(ks) > 1 and (ks[1:] == ks[:-1]).any():
        # an edge used twice in one direction: the cuts left points that coincide (at the tip of a pole,
        # say) but did not share a vertex. Those points become one vertex and the job starts again
        if _pass >= MAXPASS:
            raise CutError("mesh result is not manifold")
        dupk = np.unique(ks[1:][ks[1:] == ks[:-1]])
        ht0 = np.arange(nt * 3) // 3
        bad_t = np.unique(ht0[np.isin(key, dupk)])
        vs_ = np.unique(PT[bad_t])
        diag = max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)
        # every edge of the triangles around the doubled edges, and of their neighbours, that is nearly of no length
        near = np.isin(HA, vs_) | np.isin(HB, vs_)
        el = np.linalg.norm(Xp[HA] - Xp[HB], axis=1)
        short = np.flatnonzero(near & (el < 1e-6 * diag))
        if not len(short):
            raise CutError("mesh result is not manifold")
        remap = np.arange(npos)

        def root(a):
            while remap[a] != a:
                remap[a] = remap[remap[a]]
                a = remap[a]
            return a

        for h in short.tolist():
            ra, rb = root(int(HA[h])), root(int(HB[h]))
            if ra != rb:
                remap[max(ra, rb)] = min(ra, rb)
        remap = np.array([root(a_) for a_ in range(npos)])
        P2 = P.copy()
        P2[:, :3] = Xp[pid]
        P2[T.ravel()[lv], 3:5] = node_uv[inv]
        return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1, mirror_planes=mirror_planes)
    pos = np.searchsorted(ks, HB * big + HA)
    if (pos >= len(ks)).any() or (ks[np.minimum(pos, len(ks) - 1)] != HB * big + HA).any():
        raise CutError("mesh result is not closed")
    M = srt[pos]
    ht = np.arange(nt * 3) // 3
    hk = np.arange(nt * 3) % 3
    c0 = np.arange(nt * 3)                 # corner at the start of the half edge
    c1 = ht * 3 + (hk + 1) % 3             # corner at its end
    CNf, POLEf = CN.ravel(), POLE.ravel()
    m0, m1 = c1[M], c0[M]                  # the mate's corners at our start / end

    def same(a, b):
        return (POLEf[a] & POLEf[b]) | ((CNf[a] == CNf[b]) & (CNf[a] >= 0))

    interior = (tsid[ht] == tsid[ht[M]]) & same(c0, m0) & same(c1, m1)
    if _pass < 4:
        # a face outline edge of no length (two cuts crossing one seam at the same spot, say):
        # its two ends become one vertex and the job starts again
        hb = np.flatnonzero(~interior)
        short = hb[np.linalg.norm(Xp[HA[hb]] - Xp[HB[hb]], axis=1) < 2e-9 * max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)]
        if len(short):
            if DEBUG: print('SHORT', _pass, len(short), [(int(HA[h]),int(HB[h]),int(tsid[ht[h]]),int(tsid[ht[M[h]]]),Xp[HA[h]].round(4).tolist(),float(np.linalg.norm(Xp[HA[h]]-Xp[HB[h]])),int(c0[h]),int(c1[h]),bool(POLEf[c0[h]]),bool(POLEf[c1[h]]),bool(POLEf[m0[h]]),bool(POLEf[m1[h]]),UV.reshape(-1,2)[c0[h]].round(3).tolist(),UV.reshape(-1,2)[m1[h]].round(3).tolist()) for h in short[:12]])
            remap = np.arange(npos)

            def root(a):
                while remap[a] != a:
                    remap[a] = remap[remap[a]]
                    a = remap[a]
                return a

            for h in short.tolist():
                ra, rb = root(int(HA[h])), root(int(HB[h]))
                if ra != rb:
                    remap[max(ra, rb)] = min(ra, rb)
            remap = np.array([root(a_) for a_ in range(npos)])
            P2 = P.copy()  # start again from the refined points, so the second round is quick
            P2[:, :3] = Xp[pid]
            P2[T.ravel()[lv], 3:5] = node_uv[inv]
            return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1, mirror_planes=mirror_planes)
    parent = np.arange(nt)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for h in np.flatnonzero(interior & (np.arange(nt * 3) < M)):
        a, b = find(int(ht[h])), find(int(ht[M[h]]))
        if a != b:
            parent[b] = a
    comp = np.array([find(t) for t in range(nt)])
    if _pass < MAXPASS:
        # faces of a few triangles without any area (two corners of a triangle are one point under two ids):
        # those corners become one vertex, the slivers vanish and the job starts again
        cnt_c = np.bincount(comp, minlength=nt)
        Xt = Xp[PT]
        ar = 0.5 * np.linalg.norm(np.cross(Xt[:, 1] - Xt[:, 0], Xt[:, 2] - Xt[:, 0]), axis=1)
        area_c = np.bincount(comp, weights=ar, minlength=nt)
        diag = max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)
        tiny = (cnt_c > 0) & (cnt_c <= 8) & (area_c < 1e-9 * diag * diag)
        if tiny.any():
            mine = np.flatnonzero(tiny[comp[ht]])
            el = np.linalg.norm(Xp[HA[mine]] - Xp[HB[mine]], axis=1)
            # the shortest side of each of these triangles (a needle: its short end collapses)
            tmin = np.full(nt, np.inf)
            np.minimum.at(tmin, ht[mine], el)
            sh = mine[(el <= tmin[ht[mine]]) & (el < 1e-3 * diag)]
            if len(sh):
                remap = np.arange(npos)

                def root3(a):
                    while remap[a] != a:
                        remap[a] = remap[remap[a]]
                        a = remap[a]
                    return a

                for h in sh.tolist():
                    ra, rb = root3(int(HA[h])), root3(int(HB[h]))
                    if ra != rb:
                        remap[max(ra, rb)] = min(ra, rb)
                remap = np.array([root3(a_) for a_ in range(npos)])
                P2 = P.copy()
                P2[:, :3] = Xp[pid]
                P2[T.ravel()[lv], 3:5] = node_uv[inv]
                return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1, mirror_planes=mirror_planes)

    def he_uv(h):
        """(u, v) at the start and end of a half edge."""
        t = h // 3
        out = []
        ends = (int(c0[h]), int(c1[h]))
        for me, other in (ends, ends[::-1]):
            if POLEf[me]:
                if POLEf[other]:
                    raise CutError("edge between two poles")
                q = UV.reshape(-1, 2)[me].copy()
                q[FREE.ravel()[me]] = node_uv[CNf[other]][FREE.ravel()[me]]
                out.append(q)
            else:
                out.append(node_uv[CNf[me]])
        return out

    bnd = np.flatnonzero(~interior)
    isb = ~interior

    def nxt(h):
        g = (h // 3) * 3 + (h % 3 + 1) % 3
        guard = 0
        while not isb[g]:
            m = int(M[g])
            g = (m // 3) * 3 + (m % 3 + 1) % 3
            guard += 1
            if guard > 100000:
                raise CutError("fan does not close")
        return g

    # ---- which positions are Brep vertices
    inc = {}
    for h in bnd:
        h = int(h)
        a, b = int(HA[h]), int(HB[h])
        if a < b or int(M[h]) == h:
            ca, cb = int(comp[ht[h]]), int(comp[ht[M[h]]])
            k2 = (min(ca, cb), max(ca, cb))
            inc.setdefault(a, []).append(k2)
            inc.setdefault(b, []).append(k2)
    mark = set(pole_pids)
    for v, ks2 in inc.items():
        if len(ks2) != 2 or ks2[0] != ks2[1]:
            mark.add(v)
    cycles = []
    seen = np.zeros(nt * 3, bool)
    for h in bnd:
        h = int(h)
        if seen[h]:
            continue
        cyc = []
        g = h
        while not seen[g]:
            seen[g] = True
            cyc.append(g)
            g = nxt(g)
        if g != h:
            raise CutError("loop does not close")
        cycles.append(cyc)
    huv = {}
    for cyc in cycles:
        for g in cyc:
            huv[g] = he_uv(g)
    for cyc in cycles:  # a jump in (u, v) inside a loop can only be a pole
        for i, g in enumerate(cyc):
            prev = cyc[i - 1]
            sf = surfs[int(tsid[ht[g]])]
            if np.abs(huv[prev][1] - huv[g][0]).max() > 1e-9 * sf.range.max():
                mark.add(int(HA[g]))
    for cyc in cycles:
        if not any(int(HA[g]) in mark for g in cyc):
            mark.add(int(HA[cyc[0]]))

    # ---- trims, edges, loops, faces
    c2, c3, srf, verts, edges, trims, loops, faces = [], [], [], [], [], [], [], []
    srf_objs = []
    trim_raw_uv = []
    srf_ix, vert_ix, edge_ix = {}, {}, {}
    edge_path = []
    face_of = {}
    face_loops = {}
    # Tolerances are per vertex and per edge (the gap left along it), not the worst gap of the whole piece:
    # one grazing cut must not make every edge of the solid look loose.
    TOL_MIN = 1e-6

    vtol = 2e-9 * max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)
    vgrid = {}

    def vertex(p):
        if p not in vert_ix:
            x = Xp[p]
            cell = tuple(int(c_) for c_ in np.floor(x / (2 * vtol)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for q in vgrid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                            if np.abs(Xp[q] - x).max() <= vtol:  # one point under two ids is one vertex
                                vert_ix[p] = vert_ix[q]
                                return vert_ix[p]
            vert_ix[p] = len(verts)
            verts.append([tuple(map(float, x)), [], max(float(gap_at[p]), TOL_MIN)])
            vgrid.setdefault(cell, []).append(p)
        return vert_ix[p]

    pending = []  # per loop: (comp, [trim dicts])
    for cyc in cycles:
        t0 = int(ht[cyc[0]])
        cmp_ = int(comp[t0])
        if DEBUG and len(cyc) <= 4 and DEBUG < 12:
            globals()['DEBUG'] += 1
            print('CYC', len(cyc), 'surf', int(tsid[t0]), 'mates', [int(tsid[ht[M[g]]]) for g in cyc], 'tris(comp size)', int(np.sum(comp == cmp_)), [Xp[int(HA[g])].round(4).tolist() for g in cyc], 'uv', [np.round(huv[g][0], 3).tolist() for g in cyc])
        sf = surfs[int(tsid[t0])]
        start = next(i for i, g in enumerate(cyc) if int(HA[g]) in mark)
        cyc = cyc[start:] + cyc[:start]
        runs = []
        for g in cyc:
            if int(HA[g]) in mark:
                runs.append([])
            runs[-1].append(g)
        tl = []
        for ri, run in enumerate(runs):
            path = [int(HA[run[0]])] + [int(HB[g]) for g in run]
            uvs = [huv[run[0]][0]] + [huv[g][1] for g in run]
            for i in range(1, len(run)):
                if np.abs(huv[run[i - 1]][1] - huv[run[i]][0]).max() > 1e-9 * sf.range.max():
                    raise CutError("trim jumps in (u, v)")
            tl.append({"path": path, "uv": np.array(uvs)})
            nxt_run = runs[(ri + 1) % len(runs)]
            a, b = uvs[-1], huv[nxt_run[0]][0]
            if np.abs(a - b).max() > 1e-9 * sf.range.max():
                if path[-1] not in pole_pids:
                    raise CutError("loop jumps in (u, v) away from a pole")
                tl.append({"path": [path[-1], path[-1]], "uv": np.array([a, b]), "singular": True})
        pending.append((cmp_, tl))

    comp_area = {}
    tri_uv = UV
    area2 = ((tri_uv[:, 1, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 2, 1] - tri_uv[:, 0, 1])
             - (tri_uv[:, 2, 0] - tri_uv[:, 0, 0]) * (tri_uv[:, 1, 1] - tri_uv[:, 0, 1]))
    sums = np.bincount(comp, weights=area2, minlength=nt)
    counts = np.bincount(comp, minlength=nt)
    first_tri = np.full(nt, -1, np.int64)
    first_tri[comp[::-1]] = np.arange(nt)[::-1]
    for cmp_ in np.flatnonzero(counts):
        comp_area[int(cmp_)] = float(sums[cmp_])

    def poly_area(tl):
        pts = np.concatenate([t["uv"][:-1] for t in tl])
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    by_comp = {}
    for cmp_, tl in pending:
        rev = comp_area[cmp_] < 0
        if rev:
            tl = [dict(t, path=t["path"][::-1], uv=t["uv"][::-1]) for t in tl[::-1]]
        by_comp.setdefault(cmp_, []).append((poly_area(tl), tl))

    for cmp_, lps in by_comp.items():
        t_any = int(first_tri[cmp_])
        sid = int(tsid[t_any])
        sf = surfs[sid]
        if sid not in srf_ix:
            srf_ix[sid] = len(srf)
            srf.append(sf.blob())
            srf_objs.append(sf)
        lps.sort(key=lambda a: -a[0])
        groups = _group_loops(lps)
        if groups is None and _pass < MAXPASS and counts[cmp_] <= 8:
            # a face of a few triangles that have no area: two of its corners are one point under two ids.
            # They become one vertex, the sliver vanishes and the job starts again
            diag = max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)
            mine = np.flatnonzero(np.isin(ht, np.flatnonzero(comp == cmp_)))
            el = np.linalg.norm(Xp[HA[mine]] - Xp[HB[mine]], axis=1)
            sh = mine[el < 1e-5 * diag]
            if len(sh):
                remap = np.arange(npos)

                def root2(a):
                    while remap[a] != a:
                        remap[a] = remap[remap[a]]
                        a = remap[a]
                    return a

                for h in sh.tolist():
                    ra, rb = root2(int(HA[h])), root2(int(HB[h]))
                    if ra != rb:
                        remap[max(ra, rb)] = min(ra, rb)
                remap = np.array([root2(a_) for a_ in range(npos)])
                P2 = P.copy()
                P2[:, :3] = Xp[pid]
                P2[T.ravel()[lv], 3:5] = node_uv[inv]
                return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1, mirror_planes=mirror_planes)
        if groups is None:
            if DEBUG and counts[cmp_] <= 6:
                for t_ in np.flatnonzero(comp == cmp_):
                    print('FTRI', t_, 'pid', PT[t_].tolist(), 'xyz', [Xp[q_].round(5).tolist() for q_ in PT[t_]], 'uv', UV[t_].round(4).tolist(), 'pole', POLE[t_].tolist(), 'CN', CN[t_].tolist(), 'nuv', [node_uv[c_].round(4).tolist() if c_ >= 0 else None for c_ in CN[t_]])
                    for k_ in range(3):
                        h_ = t_ * 3 + k_
                        print('   he', k_, 'mate tri', int(M[h_] // 3), 'mate comp', int(comp[M[h_] // 3]), 'interior', bool(interior[h_]), 'mate surf', int(tsid[M[h_] // 3]))
            if DEBUG:
                for a, tl in lps[:40]:
                    pa = [q for t in tl for q in t['path']]
                    print('LOOP', round(a / (sf.range[0] * sf.range[1]), 6), len(pa), Xp[pa[0]].round(3).tolist(), [len(t['path']) for t in tl][:6])
            raise CutError("face outline is not one outer loop with holes: areas %s of %s, seam %s pole %s, %d triangles, trims %s"
                           % ([round(a / (sf.range[0] * sf.range[1]), 5) for a, _ in lps], round(comp_area[cmp_] / 2 / (sf.range[0] * sf.range[1]), 5),
                              sf.seam, sf.pole, int(counts[cmp_]),
                              [[(len(t["uv"]), bool(t.get("singular")), np.round((t["uv"][0] - sf.lo) / sf.range, 3).tolist(), np.round((t["uv"][-1] - sf.lo) / sf.range, 3).tolist()) for t in tl][:8] for _, tl in lps][:4]))
        for lps in groups:
            fi = len(faces)
            li_list = []
            for n_l, (_area, tl) in enumerate(lps):
                li = len(loops)
                ti_list = []
                tl2 = []
                mend = False
                for t in tl:
                    pa = t["path"]
                    closed = not t.get("singular") and (pa[0] == pa[-1] or vertex(pa[0]) == vertex(pa[-1]))
                    if closed and len(pa) >= 4:
                        # a closed edge is cut in two, at the vertex with the lowest id (the face on its
                        # other side finds the same vertex): two edges, never a closed one
                        k_ = 1 + int(np.argmin(pa[1:-1]))
                        tl2.append({"path": pa[:k_ + 1], "uv": t["uv"][:k_ + 1]})
                        tl2.append({"path": pa[k_:], "uv": t["uv"][k_:]})
                    elif closed:
                        # Two or three points that start and end on one vertex: a spike of no width (out to a
                        # point and back), left where refinement brought two mesh vertices onto one point.
                        # It bounds nothing, and openNURBS cannot tell which way round it runs. The face on
                        # its other side meets the same test, so the edge goes from both and the solid stays
                        # closed; the loop simply carries on from the same vertex.
                        mend = True
                        stats["spikes"] = stats.get("spikes", 0) + 1
                    else:
                        tl2.append(t)
                if mend:
                    if not tl2:
                        # the whole outline was spikes: a sliver without area, not a face
                        if n_l == 0 and len(lps) > 1:
                            raise CutError("face without area has holes")
                        stats["slivers"] = stats.get("slivers", 0) + 1
                        continue
                    for i_, t in enumerate(tl2):  # close the outline in (u, v) where a spike went
                        prev = tl2[i_ - 1]
                        gap_ = np.abs(prev["uv"][-1] - t["uv"][0]).max()
                        if 0 < gap_ <= 1e-6 * sf.range.max() and not t.get("singular") and vertex(prev["path"][-1]) == vertex(t["path"][0]):
                            uv_ = np.array(t["uv"], float)
                            uv_[0] = prev["uv"][-1]
                            tl2[i_] = dict(t, uv=uv_)
                for t in tl2:
                    uv = t["uv"]
                    keep2 = np.ones(len(uv), bool)
                    keep2[1:] = np.abs(np.diff(uv, axis=0)).max(axis=1) > 1e-13 * sf.range.max()
                    uv2 = uv[keep2]
                    if len(uv2) < 2 and _pass < MAXPASS:
                        # an edge so short that it is one point in (u, v): its ends become one vertex
                        pp = t["path"]
                        diag = max(np.ptp(Xp[np.unique(PT)], axis=0).max(), 1e-9)
                        if sum(float(np.linalg.norm(Xp[pp[i]] - Xp[pp[i + 1]])) for i in range(len(pp) - 1)) < 1e-4 * diag:
                            remap = np.arange(npos)
                            for q_ in pp[1:]:
                                remap[max(q_, pp[0])] = min(q_, pp[0])
                            remap = remap[remap]
                            remap = remap[remap]
                            P2 = P.copy()
                            P2[:, :3] = Xp[pid]
                            P2[T.ravel()[lv], 3:5] = node_uv[inv]
                            return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1, mirror_planes=mirror_planes)
                    if len(uv2) < 2:
                        pp = t["path"]
                        raise CutError("trim shrinks to a point: path %s len3d %s uv %s lo %s hi %s seam %s pole %s nodes %s"
                                       % (pp, [float(np.linalg.norm(Xp[pp[i]] - Xp[pp[i + 1]])) for i in range(len(pp) - 1)], uv.tolist(),
                                          sf.lo, sf.hi, sf.seam, sf.pole,
                                          [[(nd, int(node_sid[nd]), node_uv[nd].tolist(), node_lock[nd].tolist()) for s_ in prim.get(q_, {}).values() for nd in s_] for q_ in pp]))
                    iso = onbrep.NOT_ISO
                    for x, (w_, e_, mid) in ((0, (onbrep.W_ISO, onbrep.E_ISO, onbrep.X_ISO)),
                                             (1, (onbrep.S_ISO, onbrep.N_ISO, onbrep.Y_ISO))):
                        eps_iso = 1e-12 * sf.range[x]
                        if np.ptp(uv2[:, x]) <= eps_iso:
                            val = uv2[0, x]
                            uv2 = uv2.copy()
                            if ENABLE_MIRROR_PLANE_CLIP:
                                if abs(val - sf.lo[x]) <= eps_iso:
                                    val = sf.lo[x]
                                    iso = w_
                                elif abs(val - sf.hi[x]) <= eps_iso:
                                    val = sf.hi[x]
                                    iso = e_
                                else:
                                    iso = mid
                                uv2[:, x] = val
                            else:
                                uv2[:, x] = val
                                iso = w_ if val == sf.lo[x] else e_ if val == sf.hi[x] else mid
                    b2, dom2 = _polyline(uv2[[0, -1]] if iso in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) else uv2, 2)
                    ti = len(trims)
                    va, vb = vertex(t["path"][0]), vertex(t["path"][-1])
                    if t.get("singular"):
                        trims.append([len(c2), dom2, -1, (va, vb), False, onbrep.SINGULAR, iso, li])
                    else:
                        path = tuple(t["path"])
                        rp = path[::-1]
                        k3 = min(path, rp)
                        if k3 not in edge_ix:
                            edge_ix[k3] = len(edges)
                            b3, dom3 = _polyline(Xp[list(path)], 3)
                            ea, eb = vertex(path[0]), vertex(path[-1])
                            edges.append([len(c3), dom3, (ea, eb), [], max(float(gap_at[list(path)].max()), TOL_MIN)])
                            c3.append(b3)
                            edge_path.append(path)
                            verts[ea][1].append(edge_ix[k3])
                            verts[eb][1].append(edge_ix[k3])
                        ei = edge_ix[k3]
                        rev3 = edge_path[ei] != path
                        if path == rp and len(edges[ei][3]) == 1:
                            rev3 = True  # a closed edge read the same both ways: the second use runs backwards
                        edges[ei][3].append(ti)
                        trims.append([len(c2), dom2, ei, (va, vb), rev3, onbrep.MATED, iso, li])
                    c2.append(b2)
                    trim_raw_uv.append(np.array(t["uv"], float))
                    face_of[ti] = fi
                    ti_list.append(ti)
                loops.append((ti_list, onbrep.OUTER if n_l == 0 else onbrep.INNER, fi))
                li_list.append(li)
            if not li_list:
                continue  # a sliver: nothing was written for it
            faces.append((li_list, srf_ix[sid], comp_area[cmp_] < 0))

    for ei, e in enumerate(edges):
        tis = e[3]
        if len(tis) != 2:
            raise CutError("edge used %d times" % len(tis))
        if face_of[tis[0]] == face_of[tis[1]]:
            # a seam lies along the edge of the surface's domain; two uses of one edge in one face anywhere
            # else are a shape that touches itself, an ordinary mated edge
            edge_iso = (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO)
            if trims[tis[0]][6] in edge_iso and trims[tis[1]][6] in edge_iso:
                trims[tis[0]][5] = trims[tis[1]][5] = onbrep.SEAM

    parts, srf_objs, trim_raw_uv, edge_path = _prune_void_shells(
        c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path, stats
    )
    if ENABLE_CONSTRAINED_SMOOTH_FIT:
        parts, srf_objs, trim_raw_uv, edge_path = _prune_grazing_hole_blisters(
            *parts, srf_objs, trim_raw_uv, edge_path, Xp, stats
        )
    if refine:
        mp_by_obj = None
        if mirror_planes:
            mp_by_obj = {
                (min(id(surfs[a]), id(surfs[b])), max(id(surfs[a]), id(surfs[b]))): pl
                for (a, b), pl in mirror_planes.items()
                if a in surfs and b in surfs
            }
        parts = _refine_brep_curves(*parts, srf_objs, trim_raw_uv, edge_path, Xp, stats, mirror_planes_by_obj=mp_by_obj)
    c2, c3, srf, verts, edges, trims, loops, faces = parts
    stats.update(faces=len(faces), edges=len(edges), vertices=len(verts), trims=len(trims))
    parts = (c2, c3, srf, [tuple(v) for v in verts], [tuple(e) for e in edges], trims, loops, faces)
    return parts, stats


def _compact_brep_parts(keep_f, drop_loops, c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path):
    """Compact Brep tuples after dropping faces or inner loops cleanly."""
    new_srf, new_srf_objs, srf_map = [], [], {}
    new_verts, vert_map = [], {}
    new_edges, new_edge_path, edge_map = [], [], {}
    new_trims, new_raw_uv = [], []
    new_loops, new_faces = [], []
    new_c2, new_c3 = [], []

    def get_vert(vi):
        if vi not in vert_map:
            vert_map[vi] = len(new_verts)
            new_verts.append([verts[vi][0], [], verts[vi][2]])
        return vert_map[vi]

    def get_srf(si):
        if si not in srf_map:
            srf_map[si] = len(new_srf)
            new_srf.append(srf[si])
            new_srf_objs.append(srf_objs[si])
        return srf_map[si]

    for fi in keep_f:
        nfi = len(new_faces)
        li_list, si, rev = faces[fi]
        nli_list = []
        for li in li_list:
            if li in drop_loops:
                continue
            nli = len(new_loops)
            ti_list, ltyp, _ = loops[li]
            nti_list = []
            for ti in ti_list:
                nti = len(new_trims)
                ci, dom2, ei, (va, vb), rev3, ttyp, iso, _ = trims[ti]
                nva, nvb = get_vert(va), get_vert(vb)
                if ei < 0:
                    nei = -1
                else:
                    if ei not in edge_map:
                        nei = len(new_edges)
                        edge_map[ei] = nei
                        c3i, dom3, (eva, evb), _, tol_old = edges[ei]
                        neva, nevb = get_vert(eva), get_vert(evb)
                        new_edges.append([len(new_c3), dom3, (neva, nevb), [], tol_old])
                        new_c3.append(c3[c3i])
                        new_edge_path.append(edge_path[ei])
                        new_verts[neva][1].append(nei)
                        new_verts[nevb][1].append(nei)
                    nei = edge_map[ei]
                    new_edges[nei][3].append(nti)
                new_trims.append([len(new_c2), dom2, nei, (nva, nvb), rev3, ttyp, iso, nli])
                new_c2.append(c2[ci])
                new_raw_uv.append(trim_raw_uv[ti])
                nti_list.append(nti)
            new_loops.append((nti_list, ltyp, nfi))
            nli_list.append(nli)
        new_faces.append((nli_list, get_srf(si), rev))
    return (new_c2, new_c3, new_srf, new_verts, new_edges, new_trims, new_loops, new_faces), new_srf_objs, new_raw_uv, new_edge_path


def _prune_void_shells(c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path, stats):
    """Drop disconnected internal grazing-void face shells (<= 4 faces) inside a single manifold piece."""
    nf = len(faces)
    if nf <= 4:
        return (c2, c3, srf, verts, edges, trims, loops, faces), srf_objs, trim_raw_uv, edge_path
    f_of_trim = {ti: fi for fi, (llis, _, _) in enumerate(faces) for li in llis for ti in loops[li][0]}
    parent = list(range(nf))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        if len(e[3]) == 2:
            a, b = find(f_of_trim[e[3][0]]), find(f_of_trim[e[3][1]])
            if a != b:
                parent[b] = a
    shells = collections.defaultdict(list)
    for fi in range(nf):
        shells[find(fi)].append(fi)
    if len(shells) <= 1:
        return (c2, c3, srf, verts, edges, trims, loops, faces), srf_objs, trim_raw_uv, edge_path

    main_root = max(shells, key=lambda r: len(shells[r]))
    keep_f = []
    dropped_shells = 0
    for r, flist in shells.items():
        if r == main_root or len(flist) > 4:
            keep_f.extend(flist)
        else:
            dropped_shells += 1
    if not dropped_shells:
        return (c2, c3, srf, verts, edges, trims, loops, faces), srf_objs, trim_raw_uv, edge_path
    keep_f.sort()
    stats["void_shells_pruned"] = stats.get("void_shells_pruned", 0) + dropped_shells
    return _compact_brep_parts(keep_f, set(), c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path)


def _prune_grazing_hole_blisters(c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path, Xp, stats):
    """Remove folded zero-area 2-trim grazing blisters capping a 2-trim inner hole on a mating surface."""
    f_of_trim = {ti: fi for fi, (llis, _, _) in enumerate(faces) for li in llis for ti in loops[li][0]}
    drop_faces = set()
    drop_loops = set()

    for fi, (llis, si, _rev) in enumerate(faces):
        if fi in drop_faces or len(llis) != 1:
            continue
        tis = loops[llis[0]][0]
        if len(tis) != 2:
            continue
        mates = []
        for ti in tis:
            ei = trims[ti][2]
            if ei < 0 or trims[ti][5] != onbrep.MATED or len(edges[ei][3]) != 2:
                mates = []
                break
            tj = edges[ei][3][0] if edges[ei][3][1] == ti else edges[ei][3][1]
            mates.append((f_of_trim[tj], trims[tj][7], ei))
        if len(mates) != 2 or mates[0][0] != mates[1][0] or mates[0][1] != mates[1][1] or mates[0][0] == fi:
            continue
        fh, lh = mates[0][0], mates[0][1]
        if fh in drop_faces or loops[lh][1] != onbrep.INNER or len(loops[lh][0]) != 2:
            continue

        # Reconstruct closed 2D UV loop polygon of cap face `fi`
        sf_cap = srf_objs[si]
        uv0 = trim_raw_uv[tis[0]]
        uv1 = trim_raw_uv[tis[1]]
        if np.linalg.norm(uv0[-1] - uv1[0]) > np.linalg.norm(uv0[-1] - uv1[-1]):
            uv1 = uv1[::-1]
        U_poly = np.vstack([uv0, uv1[1:]])
        if len(U_poly) < 3:
            continue
        uv_area = 0.5 * abs(float((U_poly[:, 0] * np.roll(U_poly[:, 1], -1) - np.roll(U_poly[:, 0], -1) * U_poly[:, 1]).sum()))
        uv_domain_area = max(float(sf_cap.range[0] * sf_cap.range[1]), 1e-12)
        uv_frac = uv_area / uv_domain_area
        if uv_frac >= 1e-4:
            continue

        # Verify 3D grazing thinness: signed vector area < 0.005 mm2 AND ribbon midpoint within 0.005 mm of host surface
        P_loop = sf_cap.eval(U_poly[:, 0], U_poly[:, 1])
        ctr3 = P_loop.mean(axis=0)
        fan_area = 0.5 * float(np.linalg.norm(np.cross(P_loop[:-1] - ctr3, P_loop[1:] - ctr3).sum(axis=0)))
        if fan_area >= 0.005:
            continue
        sf_host = srf_objs[faces[fh][1]]
        u_a = uv0[len(uv0) // 2]
        j_b = int(np.argmin(np.linalg.norm(uv1 - u_a, axis=1)))
        u_mid = (0.5 * (u_a + uv1[j_b])).reshape(1, 2)
        X_mid = sf_cap.eval(u_mid[:, 0], u_mid[:, 1])
        ei0 = trims[tis[0]][2]
        tj_mate = next((tj for tj in loops[lh][0] if trims[tj][2] == ei0), loops[lh][0][0])
        uv_h_seed = trim_raw_uv[tj_mate]
        seed_idx = (len(uv_h_seed) - 1 - (len(uv0) // 2)) if trims[tj_mate][4] != trims[tis[0]][4] else (len(uv0) // 2)
        seed_h = uv_h_seed[max(0, min(len(uv_h_seed) - 1, seed_idx))].reshape(1, 2)
        uv_proj = _project(sf_host, X_mid, seed_h, rounds=10)
        X_proj = sf_host.eval(uv_proj[:, 0], uv_proj[:, 1])
        if float(np.linalg.norm(X_mid - X_proj)) >= 0.005:
            continue

        drop_faces.add(fi)
        drop_loops.add(lh)

    if not drop_faces:
        return (c2, c3, srf, verts, edges, trims, loops, faces), srf_objs, trim_raw_uv, edge_path

    stats["grazing_blisters_pruned"] = stats.get("grazing_blisters_pruned", 0) + len(drop_faces)
    keep_f = [fi for fi in range(len(faces)) if fi not in drop_faces]
    return _compact_brep_parts(keep_f, drop_loops, c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path)


def _crease_knots(sf, axis):
    ck = getattr(sf, "_cks", None)
    if ck is None:
        res = []
        for ax, (k, d, n) in enumerate(((sf.ku, sf.p, sf.nu), (sf.kv, sf.q, sf.nv))):
            inner = k[d + 1:n]
            cands = []
            if len(inner):
                u, cnt = np.unique(np.round(inner, 11), return_counts=True)
                for v, c in zip(u, cnt):
                    if c < d:
                        continue
                    eps = 1e-6 * sf.range[ax]
                    other_lo, other_hi = sf.lo[1 - ax], sf.hi[1 - ax]
                    ts_o = np.linspace(other_lo + 0.13 * (other_hi - other_lo), other_hi - 0.13 * (other_hi - other_lo), 5)
                    if ax == 0:
                        _, dm, _ = sf.eval(np.full(5, max(sf.lo[0], v - eps)), ts_o, True)
                        _, dp, _ = sf.eval(np.full(5, min(sf.hi[0], v + eps)), ts_o, True)
                    else:
                        _, _, dm = sf.eval(ts_o, np.full(5, max(sf.lo[1], v - eps)), True)
                        _, _, dp = sf.eval(ts_o, np.full(5, min(sf.hi[1], v + eps)), True)
                    nm = np.linalg.norm(dm, axis=1)
                    np_ = np.linalg.norm(dp, axis=1)
                    ok = (nm > 1e-10) & (np_ > 1e-10)
                    if not ok.any():
                        cands.append(float(v))
                        continue
                    cos_a = np.clip((dm[ok] * dp[ok]).sum(1) / (nm[ok] * np_[ok]), -1.0, 1.0)
                    if float(cos_a.min()) < 0.999998:
                        cands.append(float(v))
            res.append(cands)
        sf._cks = ck = res
    return ck[axis]


def _subpatch_bounds(sf, ua, ub, iso=0):
    lo, hi = np.zeros(2), np.zeros(2)
    for ax in (0, 1):
        arr = [sf.lo[ax]] + _crease_knots(sf, ax) + [sf.hi[ax]]
        mid = 0.5 * (ua[ax] + ub[ax])
        ix = 0
        for j in range(len(arr) - 1):
            if arr[j] <= mid <= arr[j + 1]:
                ix = j
                break
        lo[ax] = min(arr[ix], ua[ax], ub[ax])
        hi[ax] = max(arr[ix + 1], ua[ax], ub[ax])
    if iso == onbrep.W_ISO:
        lo[0] = hi[0] = sf.lo[0]
    elif iso == onbrep.E_ISO:
        lo[0] = hi[0] = sf.hi[0]
    elif iso == onbrep.S_ISO:
        lo[1] = hi[1] = sf.lo[1]
    elif iso == onbrep.N_ISO:
        lo[1] = hi[1] = sf.hi[1]
    elif iso == onbrep.X_ISO and abs(ua[0] - ub[0]) < 1e-12:
        lo[0] = hi[0] = ua[0]
    elif iso == onbrep.Y_ISO and abs(ua[1] - ub[1]) < 1e-12:
        lo[1] = hi[1] = ua[1]
    return lo, hi


def _eval_grouped(sfs_list, s_idx, uv, deriv=False):
    m = len(s_idx)
    X = np.zeros((m, 3))
    if not deriv:
        for s in np.unique(s_idx):
            mask = s_idx == s
            X[mask] = sfs_list[int(s)].eval(uv[mask, 0], uv[mask, 1], False)
        return X
    Xu, Xv = np.zeros((m, 3)), np.zeros((m, 3))
    for s in np.unique(s_idx):
        mask = s_idx == s
        X[mask], Xu[mask], Xv[mask] = sfs_list[int(s)].eval(uv[mask, 0], uv[mask, 1], True)
    return X, Xu, Xv


def _project_grouped(sfs_list, s_idx, X_tgt, uv_seed, lo, hi, rounds=12):
    uv = np.clip(uv_seed.copy(), lo, hi)
    lim = 0.25 * (hi - lo)
    best_uv = uv.copy()
    best_d = np.linalg.norm(_eval_grouped(sfs_list, s_idx, uv) - X_tgt, axis=1)
    rows = np.arange(len(s_idx))
    for _ in range(rounds):
        act = best_d[rows] > 1e-11
        if not act.any():
            break
        rows = rows[act]
        ur = uv[rows]
        S0, Su, Sv = _eval_grouped(sfs_list, s_idx[rows], ur, True)
        r = S0 - X_tgt[rows]
        d = np.linalg.norm(r, axis=1)
        imp = d < best_d[rows]
        br = rows[imp]
        best_uv[br] = ur[imp]
        best_d[br] = d[imp]
        locked = (hi[rows] - lo[rows]) < 1e-14
        Su = np.where(locked[:, 0:1], 0.0, Su)
        Sv = np.where(locked[:, 1:2], 0.0, Sv)
        a, b, c = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
        g0, g1 = (Su * r).sum(1), (Sv * r).sum(1)
        lam = 1e-9 * (a + c) + 1e-26
        det = (a + lam) * (c + lam) - b * b
        step = np.stack([-((c + lam) * g0 - b * g1) / det, -((a + lam) * g1 - b * g0) / det], 1)
        uv[rows] = np.clip(ur + np.clip(step, -lim[rows], lim[rows]), lo[rows], hi[rows])
    if len(rows):
        d = np.linalg.norm(_eval_grouped(sfs_list, s_idx[rows], uv[rows]) - X_tgt[rows], axis=1)
        imp = d < best_d[rows]
        br = rows[imp]
        best_uv[br] = uv[rows][imp]
    return best_uv


ENABLE_MONOTONE_SSI = False


def _solve_mirror_plane_rows(sfs_list, s0_idx, s1_idx, uv0, uv1, X_chord, tau, max_drift, lo0, hi0, lo1, hi1, mirror_planes):
    """Exact orthogonal plane+normal-plane solver for mirror-clipped pairs (s0, s1) meeting on x_ax = c0."""
    for r in range(len(s0_idx)):
        sa, sb = int(s0_idx[r]), int(s1_idx[r])
        mkey = (min(sa, sb), max(sa, sb))
        if mkey not in mirror_planes:
            continue
        ax, c0 = mirror_planes[mkey]
        sf0, sf1 = sfs_list[sa], sfs_list[sb]
        u0 = uv0[r].copy()
        u1 = uv1[r].copy()
        l0, h0, l1, h1 = lo0[r], hi0[r], lo1[r], hi1[r]
        lk0 = (h0 - l0) < 1e-14
        lk1 = (h1 - l1) < 1e-14
        lim0 = 0.35 * (h0 - l0)
        lim1 = 0.35 * (h1 - l1)
        tr = tau[r]
        Xc = X_chord[r]
        best_u0 = u0.copy()
        best_fx = 1e9
        for _ in range(12):
            X0, Xu0, Xv0 = sf0.eval(u0[None, 0], u0[None, 1], True)
            f0 = float(X0[0, ax] - c0)
            f1 = float((X0[0] - Xc) @ tr)
            if abs(f0) < best_fx and float(np.linalg.norm(X0[0] - Xc)) <= float(max_drift[r]):
                best_fx = abs(f0)
                best_u0 = u0.copy()
            if abs(f0) <= 1e-13 and abs(f1) <= 1e-12:
                best_u0 = u0.copy()
                break
            if lk0[0] or lk0[1]:
                g = np.array([0.0 if lk0[0] else float(Xu0[0, ax]), 0.0 if lk0[1] else float(Xv0[0, ax])])
                g2 = float(g @ g)
                if g2 <= 1e-24:
                    break
                step = -(f0 / g2) * g
            else:
                J = np.array([
                    [float(Xu0[0, ax]), float(Xv0[0, ax])],
                    [float(Xu0[0] @ tr), float(Xv0[0] @ tr)],
                ])
                det = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
                if abs(det) <= 1e-20:
                    g = np.array([float(Xu0[0, ax]), float(Xv0[0, ax])])
                    g2 = float(g @ g)
                    if g2 <= 1e-24:
                        break
                    step = -(f0 / g2) * g
                else:
                    step = np.array([
                        (-J[1, 1] * f0 + J[0, 1] * f1) / det,
                        (J[1, 0] * f0 - J[0, 0] * f1) / det,
                    ])
            u0 = np.clip(u0 + np.clip(step, -lim0, lim0), l0, h0)
        u0_f = best_u0 if best_fx < 1e-6 else u0
        X0f = sf0.eval(u0_f[None, 0], u0_f[None, 1])[0]
        _, u1_f = _solve_mirror_vertex_pair(sf0, u0_f, sf1, u1, ax, c0, lk0, lk1, l0, h0, l1, h1, lim0, lim1)
        # Keep exact X0f projection on sf1
        uv0[r], uv1[r] = u0_f, u1_f


def _solve_ssi_grouped(
    sfs_list, s0_idx, s1_idx, uv0_init, uv1_init, X_chord, tau, max_drift, lo0, hi0, lo1, hi1, max_tan_drift=None, mirror_planes=None
):
    if ENABLE_MONOTONE_SSI:
        td_lim = (0.10 * max_drift) if max_tan_drift is None else max_tan_drift

        def _valid_drift(Q0, Q1, r_idx):
            M_q = 0.5 * (Q0 + Q1)
            d_q = M_q - X_chord[r_idx]
            t_q = (d_q * tau[r_idx]).sum(1, keepdims=True)
            tan_ok = np.abs(t_q[:, 0]) <= td_lim[r_idx]
            nrm_ok = np.linalg.norm(d_q - t_q * tau[r_idx], axis=1) <= max_drift[r_idx]
            return tan_ok & nrm_ok

        P0_lin = _eval_grouped(sfs_list, s0_idx, uv0_init)
        P1_lin = _eval_grouped(sfs_list, s1_idx, uv1_init)
        d0 = np.linalg.norm(P0_lin - X_chord, axis=1)
        d1 = np.linalg.norm(P1_lin - X_chord, axis=1)
        X_guide = np.where(
            (d0 < d1)[:, None],
            np.where((d0 < 0.3 * d1)[:, None], P0_lin, X_chord),
            np.where((d1 < 0.3 * d0)[:, None], P1_lin, X_chord),
        )
        dg = X_guide - X_chord
        tg = (dg * tau).sum(1, keepdims=True)
        X_guide = X_guide - tg * tau + np.clip(tg, -td_lim[:, None], td_lim[:, None]) * tau
        uv0 = _project_grouped(sfs_list, s0_idx, X_guide, uv0_init, lo0, hi0, rounds=12)
        uv1 = _project_grouped(sfs_list, s1_idx, X_guide, uv1_init, lo1, hi1, rounds=12)

        lim0 = 0.25 * (hi0 - lo0)
        lim1 = 0.25 * (hi1 - lo1)
        P0 = _eval_grouped(sfs_list, s0_idx, uv0)
        P1 = _eval_grouped(sfs_list, s1_idx, uv1)
        init_ok = _valid_drift(P0, P1, np.arange(len(s0_idx)))
        best_uv0 = np.where(init_ok[:, None], uv0, uv0_init).copy()
        best_uv1 = np.where(init_ok[:, None], uv1, uv1_init).copy()
        P0_b = np.where(init_ok[:, None], P0, P0_lin)
        P1_b = np.where(init_ok[:, None], P1, P1_lin)
        best_gap = np.linalg.norm(P0_b - P1_b, axis=1)
        uv0, uv1 = best_uv0.copy(), best_uv1.copy()

        lk0 = (hi0 - lo0) < 1e-14
        lk1 = (hi1 - lo1) < 1e-14
        rows = np.arange(len(s0_idx))
        for _ in range(12):
            act = best_gap[rows] > 1e-9
            if not act.any():
                break
            rows = rows[act]
            u0r, u1r = uv0[rows], uv1[rows]
            P0, S0u, S0v = _eval_grouped(sfs_list, s0_idx[rows], u0r, True)
            P1, S1u, S1v = _eval_grouped(sfs_list, s1_idx[rows], u1r, True)
            S0u = np.where(lk0[rows, 0:1], 0.0, S0u)
            S0v = np.where(lk0[rows, 1:2], 0.0, S0v)
            S1u = np.where(lk1[rows, 0:1], 0.0, S1u)
            S1v = np.where(lk1[rows, 1:2], 0.0, S1v)
            tr = tau[rows]
            Xc = X_chord[rows]
            res = np.concatenate([P0 - P1, ((0.5 * (P0 + P1) - Xc) * tr).sum(1, keepdims=True)], axis=1)
            J = np.zeros((len(rows), 4, 4))
            J[:, :3, 0] = S0u
            J[:, :3, 1] = S0v
            J[:, :3, 2] = -S1u
            J[:, :3, 3] = -S1v
            J[:, 3, 0] = 0.5 * (S0u * tr).sum(1)
            J[:, 3, 1] = 0.5 * (S0v * tr).sum(1)
            J[:, 3, 2] = 0.5 * (S1u * tr).sum(1)
            J[:, 3, 3] = 0.5 * (S1v * tr).sum(1)
            cn = np.linalg.norm(J, axis=1) + 1e-15
            Jn = J / cn[:, None, :]
            JTJ = np.einsum("nji,njk->nik", Jn, Jn)
            JTJ[:, np.arange(4), np.arange(4)] += 1e-6
            step = np.linalg.solve(JTJ, (-np.einsum("nji,nj->ni", Jn, res))[..., None])[..., 0] / cn
            nu0 = np.clip(u0r + np.clip(step[:, :2], -lim0[rows], lim0[rows]), lo0[rows], hi0[rows])
            nu1 = np.clip(u1r + np.clip(step[:, 2:], -lim1[rows], lim1[rows]), lo1[rows], hi1[rows])
            Q0 = _eval_grouped(sfs_list, s0_idx[rows], nu0)
            Q1 = _eval_grouped(sfs_list, s1_idx[rows], nu1)
            g = np.linalg.norm(Q0 - Q1, axis=1)
            valid = _valid_drift(Q0, Q1, rows)
            uv0[rows[valid]] = nu0[valid]
            uv1[rows[valid]] = nu1[valid]
            imp = valid & (g < best_gap[rows])
            br = rows[imp]
            best_uv0[br] = nu0[imp]
            best_uv1[br] = nu1[imp]
            best_gap[br] = g[imp]

        uv0, uv1 = best_uv0, best_uv1
        graz = np.flatnonzero(best_gap > 1e-6)
        if len(graz):
            u0g, u1g = uv0[graz], uv1[graz]
            s0g, s1g = s0_idx[graz], s1_idx[graz]
            l0g, h0g, l1g, h1g = lo0[graz], hi0[graz], lo1[graz], hi1[graz]
            for _ in range(4):
                M = 0.5 * (_eval_grouped(sfs_list, s0g, u0g) + _eval_grouped(sfs_list, s1g, u1g))
                dM = M - X_chord[graz]
                M = M - (dM * tau[graz]).sum(1, keepdims=True) * tau[graz]
                u0g = _project_grouped(sfs_list, s0g, M, u0g, l0g, h0g, rounds=6)
                u1g = _project_grouped(sfs_list, s1g, M, u1g, l1g, h1g, rounds=6)
            Q0, Q1 = _eval_grouped(sfs_list, s0g, u0g), _eval_grouped(sfs_list, s1g, u1g)
            ok = (np.linalg.norm(Q0 - Q1, axis=1) <= best_gap[graz] + 1e-7) & _valid_drift(Q0, Q1, graz)
            uv0[graz[ok]] = u0g[ok]
            uv1[graz[ok]] = u1g[ok]

        P0 = _eval_grouped(sfs_list, s0_idx, uv0)
        P1 = _eval_grouped(sfs_list, s1_idx, uv1)
        return uv0, uv1, 0.5 * (P0 + P1), np.linalg.norm(P0 - P1, axis=1)
    else:
        P0_lin = _eval_grouped(sfs_list, s0_idx, uv0_init)
        P1_lin = _eval_grouped(sfs_list, s1_idx, uv1_init)
        d0 = np.linalg.norm(P0_lin - X_chord, axis=1)
        d1 = np.linalg.norm(P1_lin - X_chord, axis=1)
        X_guide = np.where(
            (d0 < d1)[:, None],
            np.where((d0 < 0.3 * d1)[:, None], P0_lin, X_chord),
            np.where((d1 < 0.3 * d0)[:, None], P1_lin, X_chord),
        )
        uv0 = _project_grouped(sfs_list, s0_idx, X_guide, uv0_init, lo0, hi0, rounds=12)
        uv1 = _project_grouped(sfs_list, s1_idx, X_guide, uv1_init, lo1, hi1, rounds=12)

        lim0 = 0.25 * (hi0 - lo0)
        lim1 = 0.25 * (hi1 - lo1)
        P0 = _eval_grouped(sfs_list, s0_idx, uv0)
        P1 = _eval_grouped(sfs_list, s1_idx, uv1)
        best_uv0, best_uv1 = uv0.copy(), uv1.copy()
        best_gap = np.linalg.norm(P0 - P1, axis=1)

        lk0 = (hi0 - lo0) < 1e-14
        lk1 = (hi1 - lo1) < 1e-14
        rows = np.arange(len(s0_idx))
        for _ in range(12):
            act = best_gap[rows] > 1e-9
            if not act.any():
                break
            rows = rows[act]
            u0r, u1r = uv0[rows], uv1[rows]
            P0, S0u, S0v = _eval_grouped(sfs_list, s0_idx[rows], u0r, True)
            P1, S1u, S1v = _eval_grouped(sfs_list, s1_idx[rows], u1r, True)
            S0u = np.where(lk0[rows, 0:1], 0.0, S0u)
            S0v = np.where(lk0[rows, 1:2], 0.0, S0v)
            S1u = np.where(lk1[rows, 0:1], 0.0, S1u)
            S1v = np.where(lk1[rows, 1:2], 0.0, S1v)
            tr = tau[rows]
            Xc = X_chord[rows]
            res = np.concatenate([P0 - P1, ((0.5 * (P0 + P1) - Xc) * tr).sum(1, keepdims=True)], axis=1)
            J = np.zeros((len(rows), 4, 4))
            J[:, :3, 0] = S0u
            J[:, :3, 1] = S0v
            J[:, :3, 2] = -S1u
            J[:, :3, 3] = -S1v
            J[:, 3, 0] = 0.5 * (S0u * tr).sum(1)
            J[:, 3, 1] = 0.5 * (S0v * tr).sum(1)
            J[:, 3, 2] = 0.5 * (S1u * tr).sum(1)
            J[:, 3, 3] = 0.5 * (S1v * tr).sum(1)
            cn = np.linalg.norm(J, axis=1) + 1e-15
            Jn = J / cn[:, None, :]
            JTJ = np.einsum("nji,njk->nik", Jn, Jn)
            JTJ[:, np.arange(4), np.arange(4)] += 1e-6
            step = np.linalg.solve(JTJ, (-np.einsum("nji,nj->ni", Jn, res))[..., None])[..., 0] / cn
            nu0 = np.clip(u0r + np.clip(step[:, :2], -lim0[rows], lim0[rows]), lo0[rows], hi0[rows])
            nu1 = np.clip(u1r + np.clip(step[:, 2:], -lim1[rows], lim1[rows]), lo1[rows], hi1[rows])
            Q0 = _eval_grouped(sfs_list, s0_idx[rows], nu0)
            Q1 = _eval_grouped(sfs_list, s1_idx[rows], nu1)
            g = np.linalg.norm(Q0 - Q1, axis=1)
            valid = np.linalg.norm(0.5 * (Q0 + Q1) - Xc, axis=1) <= max_drift[rows]
            uv0[rows[valid]] = nu0[valid]
            uv1[rows[valid]] = nu1[valid]
            imp = valid & (g < best_gap[rows])
            br = rows[imp]
            best_uv0[br] = nu0[imp]
            best_uv1[br] = nu1[imp]
            best_gap[br] = g[imp]

        uv0, uv1 = best_uv0, best_uv1
        graz = np.flatnonzero(best_gap > 1e-6)
        if len(graz):
            u0g, u1g = uv0[graz], uv1[graz]
            s0g, s1g = s0_idx[graz], s1_idx[graz]
            l0g, h0g, l1g, h1g = lo0[graz], hi0[graz], lo1[graz], hi1[graz]
            for _ in range(4):
                M = 0.5 * (_eval_grouped(sfs_list, s0g, u0g) + _eval_grouped(sfs_list, s1g, u1g))
                u0g = _project_grouped(sfs_list, s0g, M, u0g, l0g, h0g, rounds=6)
                u1g = _project_grouped(sfs_list, s1g, M, u1g, l1g, h1g, rounds=6)
            Q0, Q1 = _eval_grouped(sfs_list, s0g, u0g), _eval_grouped(sfs_list, s1g, u1g)
            ok = (np.linalg.norm(Q0 - Q1, axis=1) <= best_gap[graz] + 1e-7) & (
                np.linalg.norm(0.5 * (Q0 + Q1) - X_chord[graz], axis=1) <= max_drift[graz]
            )
            uv0[graz[ok]] = u0g[ok]
            uv1[graz[ok]] = u1g[ok]

        if mirror_planes:
            _solve_mirror_plane_rows(sfs_list, s0_idx, s1_idx, uv0, uv1, X_chord, tau, max_drift, lo0, hi0, lo1, hi1, mirror_planes)
        P0 = _eval_grouped(sfs_list, s0_idx, uv0)
        P1 = _eval_grouped(sfs_list, s1_idx, uv1)
        return uv0, uv1, 0.5 * (P0 + P1), np.linalg.norm(P0 - P1, axis=1)


def _solve_locked_crease_single(sf_free, sf_creased, axis_c, val_c, uv_free_init, uv_c_init):
    uf = np.array(uv_free_init, float).reshape(1, 2)
    uc = np.array(uv_c_init, float).reshape(1, 2)
    uc[0, axis_c] = val_c
    other = 1 - axis_c
    lim_f = 0.3 * sf_free.range
    lim_c = 0.3 * float(sf_creased.range[other])
    best_uf, best_uc = uf.copy(), uc.copy()
    best_g = float(np.linalg.norm(sf_free.eval(uf[:, 0], uf[:, 1]) - sf_creased.eval(uc[:, 0], uc[:, 1])))
    for _ in range(16):
        if best_g < 1e-11:
            break
        Pf, Sfu, Sfv = sf_free.eval(uf[:, 0], uf[:, 1], True)
        Pc, Scu, Scv = sf_creased.eval(uc[:, 0], uc[:, 1], True)
        Sco = Scu if other == 0 else Scv
        r = (Pf - Pc)[0]
        J = np.column_stack([Sfu[0], Sfv[0], -Sco[0]])
        cn = np.linalg.norm(J, axis=0) + 1e-15
        Jn = J / cn[None, :]
        step = np.linalg.solve(Jn.T @ Jn + 1e-7 * np.eye(3), -(Jn.T @ r)) / cn
        nuf = np.clip(uf + np.clip(step[:2], -lim_f, lim_f), sf_free.lo, sf_free.hi)
        nuc = uc.copy()
        nuc[0, other] = np.clip(uc[0, other] + np.clip(step[2], -lim_c, lim_c), sf_creased.lo[other], sf_creased.hi[other])
        g = float(np.linalg.norm(sf_free.eval(nuf[:, 0], nuf[:, 1]) - sf_creased.eval(nuc[:, 0], nuc[:, 1])))
        uf, uc = nuf, nuc
        if g < best_g:
            best_uf, best_uc, best_g = nuf.copy(), nuc.copy(), g
    return best_uf[0], best_uc[0]


def _make_poly_curve(pts, dim):
    pts = np.asarray(pts, float)
    n = len(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(np.maximum(seg, 1e-12))])
    U = np.concatenate([[0.0], t, [t[-1]]])
    nc = rhino3dm.NurbsCurve(dim, False, 2, n)
    for i in range(n):
        x = pts[i]
        nc.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
    for i in range(n):
        nc.Knots[i] = float(t[i])
    return onbrep.blob(nc), (0.0, float(t[-1])), 1, pts, U


def _eval_curve_fast(deg, ctrl, U, ts):
    if deg == 1:
        u_nodes = U[1:len(ctrl) + 1]
        return np.column_stack([np.interp(ts, u_nodes, ctrl[:, d]) for d in range(ctrl.shape[1])])
    sp, N, _ = _local_basis(len(ctrl), deg, U, ts, False)
    j = sp[:, None] - deg + np.arange(deg + 1)
    return np.einsum("ma,mad->md", N, ctrl[j])


def _pt_to_poly_dist(A, B):
    if len(B) <= 1:
        return float(np.linalg.norm(A - B[0], axis=1).max()) if len(B) else 0.0
    P = B[:-1]
    V = B[1:] - P
    vv = (V * V).sum(1) + 1e-30
    mx = 0.0
    for i in range(0, len(A), 128):
        a = A[i:i + 128]
        w = a[:, None, :] - P[None, :, :]
        t = np.clip((w * V[None, :, :]).sum(-1) / vv[None, :], 0.0, 1.0)
        proj = P[None, :, :] + t[:, :, None] * V[None, :, :]
        d = np.sqrt(((a[:, None, :] - proj) ** 2).sum(-1)).min(1)
        mx = max(mx, float(d.max()))
    return mx


def _fit_nurbs_curve(pts, dim, tol_s=3e-5, tol_m=2.5e-4, sf=None, X_ref=None, iso=0):
    """Fit a clamped degree-3 NURBS curve (multiplicity-3 C0 knots at sharp corners, pinned endpoints)."""
    pts = np.asarray(pts, float)
    if iso in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) or len(pts) <= 2:
        return _make_poly_curve(pts[[0, -1]] if len(pts) >= 2 else pts, dim)
    if sf is not None:
        keep2 = np.ones(len(pts), bool)
        keep2[1:-1] = np.abs(np.diff(pts, axis=0))[:-1].max(axis=1) > 1e-13 * sf.range.max()
        pts = pts[keep2]
        if X_ref is not None:
            X_ref = X_ref[keep2]
    if len(pts) <= 2:
        return _make_poly_curve(pts[[0, -1]] if len(pts) == 2 else np.vstack([pts, pts]), dim)

    ref_arr = pts if X_ref is None else X_ref
    total = float(np.linalg.norm(np.diff(ref_arr, axis=0), axis=1).sum())
    if total <= 1e-11:
        return _make_poly_curve(pts[[0, -1]], dim)
    keep = [0]
    for i in range(1, len(pts) - 1):
        if np.linalg.norm(ref_arr[i] - ref_arr[keep[-1]]) > 1e-6 * total:
            keep.append(i)
    if len(keep) > 1 and np.linalg.norm(ref_arr[-1] - ref_arr[keep[-1]]) <= 1e-6 * total:
        keep.pop()
    keep.append(len(pts) - 1)
    P = pts[keep]
    Xr = X_ref[keep] if X_ref is not None else None
    if len(P) <= 3:
        return _make_poly_curve(P, dim)

    seg_v = np.diff(P, axis=0)
    if sf is not None:
        seg_v = seg_v / np.maximum(sf.range, 1e-12)
    seg_l = np.linalg.norm(seg_v, axis=1, keepdims=True)
    tang = seg_v / np.maximum(seg_l, 1e-30)
    dots = (tang[:-1] * tang[1:]).sum(1)
    corners = [0] + (np.flatnonzero(dots < 0.97) + 1).tolist() + [len(P) - 1]

    span_ctrls, span_knots = [], []
    t_offset = 0.0
    for ca, cb in zip(corners[:-1], corners[1:]):
        Ps = P[ca:cb + 1]
        Xs = Xr[ca:cb + 1] if Xr is not None else None
        M = len(Ps) - 1
        ds = np.linalg.norm(np.diff(Ps / np.maximum(sf.range, 1e-12) if sf is not None else Ps, axis=0), axis=1)
        L_span = max(float(ds.sum()), 1e-9)
        ts = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-12 * L_span))])
        T1 = float(ts[-1])

        if M == 1:
            ctrl = np.vstack([Ps[0] * (1 - f) + Ps[1] * f for f in (0.0, 1 / 3, 2 / 3, 1.0)])
            ik = np.empty(0)
        elif M == 2:
            ctrl = np.vstack([Ps[0], (2 * Ps[1] + Ps[0]) / 3, (2 * Ps[1] + Ps[2]) / 3, Ps[2]])
            u_m = ts[1] / T1
            b0, b1, b2, b3 = (1 - u_m) ** 3, 3 * u_m * (1 - u_m) ** 2, 3 * u_m ** 2 * (1 - u_m), u_m ** 3
            rem = Ps[1] - (b0 * ctrl[0] + b1 * ctrl[1] + b2 * ctrl[2] + b3 * ctrl[3])
            den = b1 ** 2 + b2 ** 2 + 1e-30
            ctrl[1] += rem * (b1 / den)
            ctrl[2] += rem * (b2 / den)
            if sf is not None:
                ctrl[1:3] = np.clip(ctrl[1:3], sf.lo, sf.hi)
            ik = np.empty(0)
            U = np.array([0.0] * 4 + [T1] * 4)
            fit_m = _eval_curve_fast(3, ctrl, U, 0.5 * (ts[:-1] + ts[1:]))
            Xm = sf.eval(0.5 * (Ps[:-1, 0] + Ps[1:, 0]), 0.5 * (Ps[:-1, 1] + Ps[1:, 1])) if sf is not None else 0.5 * (Ps[:-1] + Ps[1:])
            em = float(np.linalg.norm((sf.eval(fit_m[:, 0], fit_m[:, 1]) if sf is not None else fit_m) - Xm, axis=1).max())
            if em > tol_m:
                return _make_poly_curve(P, dim)
        else:
            n_max = max(4, min(M, int(0.75 * M) + 2))
            n = max(4, min(n_max, M // 5 + 4))
            ts_m = 0.5 * (ts[:-1] + ts[1:])
            Xm = sf.eval(0.5 * (Ps[:-1, 0] + Ps[1:, 0]), 0.5 * (Ps[:-1, 1] + Ps[1:, 1])) if sf is not None else 0.5 * (Ps[:-1] + Ps[1:])
            fitted = False
            while n <= n_max:
                ik = np.empty(0) if n == 4 else np.interp(np.linspace(0, M, n - 2)[1:-1], np.arange(M + 1), ts)
                U = np.concatenate([[0.0] * 4, ik, [T1] * 4])
                sp_s, N_s, _ = _local_basis(n, 3, U, ts, False)
                B = np.zeros((M + 1, n))
                B[np.arange(M + 1)[:, None], sp_s[:, None] - 3 + np.arange(4)] = N_s
                rhs = Ps[1:-1] - B[1:-1, 0:1] * Ps[0:1] - B[1:-1, -1:] * Ps[-1:]
                Bi = B[1:-1, 1:-1]
                ctrl_i, _, _, _ = np.linalg.lstsq(Bi, rhs, rcond=1e-10)
                ctrl = np.vstack([Ps[0:1], ctrl_i, Ps[-1:]])
                if sf is not None:
                    ctrl[1:-1] = np.clip(ctrl[1:-1], sf.lo, sf.hi)
                if iso == onbrep.X_ISO:
                    ctrl[:, 0] = Ps[0, 0]
                elif iso == onbrep.Y_ISO:
                    ctrl[:, 1] = Ps[0, 1]
                fit_s = B @ ctrl
                fit_m = _eval_curve_fast(3, ctrl, U, ts_m)
                if sf is not None and Xs is not None:
                    err_s = float(np.linalg.norm(sf.eval(fit_s[:, 0], fit_s[:, 1]) - Xs, axis=1).max())
                    err_m = float(np.linalg.norm(sf.eval(fit_m[:, 0], fit_m[:, 1]) - Xm, axis=1).max())
                else:
                    err_s = float(np.linalg.norm(fit_s - Ps, axis=1).max())
                    err_m = float(np.linalg.norm(fit_m - Xm, axis=1).max())
                if err_s <= tol_s and err_m <= tol_m:
                    fitted = True
                    break
                if n == n_max:
                    break
                n = min(n_max, max(n + 2, int(n * 1.6)))
            if not fitted:
                return _make_poly_curve(P, dim)

        if not span_ctrls:
            span_ctrls.append(ctrl)
            span_knots.extend([0.0] * 4)
        else:
            span_ctrls.append(ctrl[1:])
            span_knots.extend([t_offset] * 3)
        span_knots.extend((ik + t_offset).tolist())
        t_offset += T1

    span_knots.extend([t_offset] * 4)
    all_ctrl = np.vstack(span_ctrls)
    if iso == onbrep.X_ISO:
        all_ctrl[:, 0] = P[0, 0]
    elif iso == onbrep.Y_ISO:
        all_ctrl[:, 1] = P[0, 1]
    U_all = np.array(span_knots, float)
    nc = rhino3dm.NurbsCurve(dim, False, 4, len(all_ctrl))
    for i, x in enumerate(all_ctrl):
        nc.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
    for i, kv in enumerate(U_all[1:-1]):
        nc.Knots[i] = float(kv)
    if nc.IsValid:
        return onbrep.blob(nc), (0.0, float(t_offset)), 3, all_ctrl, U_all
    return _make_poly_curve(P, dim)


def _sample_surface_curve_3d(sf, deg, ctrl, U, n_out):
    """Evaluate a 2D trim curve on `sf` at `n_out` points uniformly spaced in 3D arc length."""
    n_dense = max(n_out * 3, len(ctrl) * 4, 64)
    ts = np.linspace(U[deg], U[len(ctrl)], n_dense)
    uv = _eval_curve_fast(deg, ctrl, U, ts)
    X = sf.eval(uv[:, 0], uv[:, 1])
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-12:
        return X[[0, -1]]
    s_tgt = np.linspace(0.0, s[-1], n_out)
    t_tgt = np.interp(s_tgt, s, ts)
    uv_u = _eval_curve_fast(deg, ctrl, U, t_tgt)
    return sf.eval(uv_u[:, 0], uv_u[:, 1])


def _curve_params(deg, U, n_ctrl, n_min=200, n_max=1500):
    """Parameter samples including endpoints, all interior knots (exact vertices for deg=1), and span subdivisions."""
    t0, t1 = float(U[deg]), float(U[n_ctrl])
    inner = [float(k) for k in U[deg + 1:n_ctrl] if t0 < float(k) < t1]
    ks = sorted(set([t0, t1] + inner))
    if deg == 1:
        return np.array(ks, float)
    n_sp = max(len(ks) - 1, 1)
    per_sp = max(2, min(12, int(np.ceil(n_min / n_sp))))
    parts = [np.linspace(a, b, per_sp + 1)[:-1] for a, b in zip(ks[:-1], ks[1:])]
    parts.append(np.array([ks[-1]], float))
    ts = np.concatenate(parts)
    if len(ts) > n_max:
        uq, cnt = np.unique(np.round(inner, 10), return_counts=True)
        c0 = [float(k) for k, c in zip(uq, cnt) if c >= deg]
        ts = np.unique(np.concatenate([np.linspace(t0, t1, n_max), np.array([t0, t1] + c0, float)]))
    return ts


def _sample_trim_3d_exact(sf, deg2, ctrl2, U2, bow_tol=2e-5):
    """Evaluate a 2D trim on `sf`, keeping all knots, C0 surface crease crossings, and curved-span subdivisions."""
    t0, t1 = float(U2[deg2]), float(U2[len(ctrl2)])
    inner = [float(k) for k in U2[deg2 + 1:len(ctrl2)] if t0 < float(k) < t1]
    ks = sorted(set([t0, t1] + inner))
    ts_k = np.array(ks, float)
    uv_k = _eval_curve_fast(deg2, ctrl2, U2, ts_k)
    if deg2 == 1 and len(uv_k) >= 2:
        extra = []
        for ax in (0, 1):
            for ck in _crease_knots(sf, ax):
                cross = np.flatnonzero((uv_k[:-1, ax] - ck) * (uv_k[1:, ax] - ck) < -1e-16)
                for idx in cross:
                    al = (ck - uv_k[idx, ax]) / (uv_k[idx + 1, ax] - uv_k[idx, ax])
                    extra.append(ks[idx] + al * (ks[idx + 1] - ks[idx]))
        if extra:
            ts_k = np.unique(np.concatenate([ts_k, np.array(extra, float)]))
            uv_k = _eval_curve_fast(deg2, ctrl2, U2, ts_k)
    if len(ts_k) < 2:
        return ts_k, sf.eval(uv_k[:, 0], uv_k[:, 1])
    pts_k = sf.eval(uv_k[:, 0], uv_k[:, 1])
    tm = 0.5 * (ts_k[:-1] + ts_k[1:])
    uvm = _eval_curve_fast(deg2, ctrl2, U2, tm)
    ptsm = sf.eval(uvm[:, 0], uvm[:, 1])
    sag = np.linalg.norm(ptsm - 0.5 * (pts_k[:-1] + pts_k[1:]), axis=1)
    seg3 = np.linalg.norm(pts_k[1:] - pts_k[:-1], axis=1)
    duv = np.linalg.norm(uv_k[1:] - uv_k[:-1], axis=1)
    need = (sag > bow_tol) | ((deg2 > 1) & (seg3 > 0.05)) | ((duv > 0.25) & (sag > 0.5 * bow_tol))
    if not need.any():
        return ts_k, pts_k
    sub_ts = []
    for k in np.flatnonzero(need):
        m = max(4, min(64, int(np.ceil(np.sqrt(max(float(sag[k]), 1e-12) / 1e-5) * 1.5))))
        if seg3[k] > 0.05:
            m = max(m, min(64, int(np.ceil(float(seg3[k]) / 0.04))))
        sub_ts.append(np.linspace(ts_k[k], ts_k[k + 1], m + 1)[1:-1])
    ts_all = np.unique(np.concatenate([ts_k] + sub_ts))
    uv_all = _eval_curve_fast(deg2, ctrl2, U2, ts_all)
    return ts_all, sf.eval(uv_all[:, 0], uv_all[:, 1])


def _refined_pt_to_curve(A, ts_B, pts_B, eval_fn, top_k=5, rounds=2):
    """Max distance from points `A` to continuous curve `eval_fn(t)` with local refinement on worst polyline candidates."""
    if len(A) == 0:
        return 0.0
    if len(pts_B) <= 1:
        return float(np.linalg.norm(A - pts_B[0], axis=1).max()) if len(pts_B) else 0.0
    P = pts_B[:-1]
    V = pts_B[1:] - P
    vv = (V * V).sum(1) + 1e-30
    d_poly = np.empty(len(A), float)
    for i in range(0, len(A), 128):
        a = A[i:i + 128]
        w = a[:, None, :] - P[None, :, :]
        t = np.clip((w * V[None, :, :]).sum(-1) / vv[None, :], 0.0, 1.0)
        proj = P[None, :, :] + t[:, :, None] * V[None, :, :]
        d_poly[i:i + len(a)] = np.sqrt(((a[:, None, :] - proj) ** 2).sum(-1)).min(1)
    mx_poly = float(d_poly.max())
    if mx_poly <= 1e-7:
        return mx_poly
    order = np.argsort(d_poly)[::-1][:top_k]
    best = 0.0
    for idx in order:
        if d_poly[idx] <= best:
            break
        p = A[idx]
        w = p - P
        u = np.clip((w * V).sum(1) / vv, 0.0, 1.0)
        k = int(((w - u[:, None] * V) ** 2).sum(1).argmin())
        a0, b0 = float(ts_B[k]), float(ts_B[k + 1])
        d_ex = float(d_poly[idx])
        for _ in range(rounds):
            ts = np.linspace(a0, b0, 13)
            pts = eval_fn(ts)
            P2, V2 = pts[:-1], pts[1:] - pts[:-1]
            vv2 = (V2 * V2).sum(1) + 1e-30
            w2 = p - P2
            u2 = np.clip((w2 * V2).sum(1) / vv2, 0.0, 1.0)
            d2 = ((w2 - u2[:, None] * V2) ** 2).sum(1)
            j = int(d2.argmin())
            d_ex = float(np.sqrt(d2[j]))
            a0, b0 = float(ts[j]), float(ts[j + 1])
        best = max(best, d_ex)
    return best


def _edge_curve_dev(sf0, c20, c3_info, sf1=None, c21=None):
    """Exact knot/crease/bow-aware bidirectional Hausdorff deviation (t->c, c->t) and face-vs-face d_ff."""
    deg3, ctrl3, U3 = c3_info
    ts3 = _curve_params(deg3, U3, len(ctrl3))
    pts3 = _eval_curve_fast(deg3, ctrl3, U3, ts3)
    fn3 = lambda ts: _eval_curve_fast(deg3, ctrl3, U3, ts)

    deg20, ctrl20, U20 = c20
    ts0, pts0 = _sample_trim_3d_exact(sf0, deg20, ctrl20, U20)
    fn0 = lambda ts: sf0.eval(*_eval_curve_fast(deg20, ctrl20, U20, ts).T)

    dev_tc = _refined_pt_to_curve(pts0, ts3, pts3, fn3)
    dev_ct = _refined_pt_to_curve(pts3, ts0, pts0, fn0)
    dff = 0.0
    if sf1 is not None and c21 is not None:
        deg21, ctrl21, U21 = c21
        ts1, pts1 = _sample_trim_3d_exact(sf1, deg21, ctrl21, U21)
        fn1 = lambda ts: sf1.eval(*_eval_curve_fast(deg21, ctrl21, U21, ts).T)
        dev_tc = max(dev_tc, _refined_pt_to_curve(pts1, ts3, pts3, fn3))
        dev_ct = max(dev_ct, _refined_pt_to_curve(pts3, ts1, pts1, fn1))
        dff = max(
            _refined_pt_to_curve(pts0, ts1, pts1, fn1),
            _refined_pt_to_curve(pts1, ts0, pts0, fn0),
        )
    return max(dev_tc, dev_ct), dff


def _refine_bowed_trim_uv(sf, ctrl2, iso, deg3, ctrl3, U3, thresh=5e-4, max_rounds=3, max_add=256):
    """Subdivide degree-1 trim UV spans that bow off `C3` (e.g., polar flat caps) by projecting onto `sf`.

    Endpoints remain bit-for-bit identical so Brep loop closure is preserved.
    """
    if iso in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) or len(ctrl2) < 2:
        return None
    ts3 = _curve_params(deg3, U3, len(ctrl3))
    pts3 = _eval_curve_fast(deg3, ctrl3, U3, ts3)
    fn3 = lambda ts: _eval_curve_fast(deg3, ctrl3, U3, ts)
    uv = np.asarray(ctrl2, float).copy()
    added = 0
    for _ in range(max_rounds):
        if added >= max_add:
            break
        uvm = 0.5 * (uv[:-1] + uv[1:])
        pm = sf.eval(uvm[:, 0], uvm[:, 1])
        pa = sf.eval(uv[:-1, 0], uv[:-1, 1])
        pb = sf.eval(uv[1:, 0], uv[1:, 1])
        bow = np.linalg.norm(pm - 0.5 * (pa + pb), axis=1)
        cand = np.flatnonzero(bow > thresh)
        if not len(cand):
            break
        # Find spans whose UV midpoint actually drifts off C3 (skip spans already sitting on C3)
        P = pts3[:-1]
        V = pts3[1:] - P
        vv = (V * V).sum(1) + 1e-30
        ins = {}
        for k in cand:
            if added + len(ins) >= max_add:
                break
            w = pm[k] - P
            u = np.clip((w * V).sum(1) / vv, 0.0, 1.0)
            d2 = ((w - u[:, None] * V) ** 2).sum(1)
            j = int(d2.argmin())
            d_old = float(np.sqrt(d2[j]))
            if d_old <= thresh:
                continue
            # Project the nearest point on C3 (and midpoint seed) onto the same subpatch of `sf`
            x_tgt = P[j] + u[j] * V[j]
            lo, hi = _subpatch_bounds(sf, uv[k], uv[k + 1], iso)
            seeds = np.array([uvm[k], 0.75 * uv[k] + 0.25 * uv[k + 1], 0.25 * uv[k] + 0.75 * uv[k + 1]], float)
            s_idx = np.zeros(len(seeds), int)
            proj_uv = _project_grouped(
                [sf], s_idx, np.repeat(x_tgt[None, :], len(seeds), axis=0),
                seeds, np.repeat(lo[None, :], len(seeds), axis=0), np.repeat(hi[None, :], len(seeds), axis=0),
                rounds=12,
            )
            proj_x = sf.eval(proj_uv[:, 0], proj_uv[:, 1])
            d_to_tgt = np.linalg.norm(proj_x - x_tgt, axis=1)
            bi = int(d_to_tgt.argmin())
            cand_uv = proj_uv[bi]
            # Verify the new point strictly improves distance to C3 over the unsubdivided midpoint
            d_new = _refined_pt_to_curve(proj_x[bi:bi + 1], ts3, pts3, fn3, top_k=1, rounds=2)
            if d_new < 0.8 * d_old and min(np.linalg.norm(cand_uv - uv[k]), np.linalg.norm(cand_uv - uv[k + 1])) > 1e-10:
                ins[int(k)] = cand_uv
        if not ins:
            break
        out = [uv[0]]
        for k in range(len(uv) - 1):
            if k in ins:
                out.append(ins[k])
                added += 1
            out.append(uv[k + 1])
        uv = np.asarray(out, float)
    return uv if added else None


ENABLE_EDGE_HAIRPIN_CLEANUP = False
ENABLE_CONSTRAINED_SMOOTH_FIT = True
ENABLE_SHARP_CORNER_SPLIT = True
ENABLE_ENDPOINT_CHATTER_CLEANUP = True
ENABLE_MIRROR_PLANE_CLIP = True
_CAPTURE_CONSTRAINED_FIT_EDGES = False
_CONSTRAINED_FIT_CALL_STATS = []


def _pt_to_seg_dist(pts, a, b):
    ab = b - a
    ab2 = float((ab * ab).sum())
    if ab2 <= 1e-30:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) * ab).sum(axis=1) / ab2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def _count_chain_hairpins(edge_chains, dot_thresh=-0.5):
    turns = 0
    hp_edges = 0
    for u0, u1, ch, s0, s1, iso0, iso1 in edge_chains.values():
        if len(ch) < 3:
            continue
        v = np.diff(ch, axis=0)
        l = np.linalg.norm(v, axis=1)
        ok = (l[:-1] > 1e-10) & (l[1:] > 1e-10)
        if not ok.any():
            continue
        c = (v[:-1][ok] * v[1:][ok]).sum(1) / (l[:-1][ok] * l[1:][ok])
        cnt = int((c < dot_thresh).sum())
        if cnt > 0:
            turns += cnt
            hp_edges += 1
    return turns, hp_edges


def _cleanup_edge_hairpins(edge_chains, srf_objs, stats, max_excursion=5e-4, dot_thresh=-0.5):
    """Remove sub-5e-4 mm back-and-forth hairpin micro-clusters in (U0, U1, XM), pinning endpoints and creases."""
    bt, be = _count_chain_hairpins(edge_chains, dot_thresh=dot_thresh)
    stats["hairpin_before_turns"] = stats.get("hairpin_before_turns", 0) + int(bt)
    stats["hairpin_before_edges"] = stats.get("hairpin_before_edges", 0) + int(be)
    clusters_removed = 0
    nodes_removed = 0
    max_exc = 0.0
    for ei, (u0, u1, ch, s0, s1, iso0, iso1) in edge_chains.items():
        n = len(ch)
        if n <= 3:
            continue
        sf0, sf1 = srf_objs[s0], srf_objs[s1]
        pinned = np.zeros(n, dtype=bool)
        pinned[0] = True
        pinned[-1] = True
        for ax in (0, 1):
            for ck in _crease_knots(sf0, ax):
                pinned |= np.abs(u0[:, ax] - ck) < 1e-9
            for ck in _crease_knots(sf1, ax):
                pinned |= np.abs(u1[:, ax] - ck) < 1e-9

        surv = list(range(n))
        while len(surv) > 2:
            best_exc = max_excursion
            best_pos = -1
            for k in range(1, len(surv) - 1):
                ib = surv[k]
                if pinned[ib]:
                    continue
                ia = surv[k - 1]
                ic = surv[k + 1]
                v1 = ch[ib] - ch[ia]
                v2 = ch[ic] - ch[ib]
                l1 = float(np.linalg.norm(v1))
                l2 = float(np.linalg.norm(v2))
                if l1 <= 1e-12 or l2 <= 1e-12:
                    continue
                if float((v1 * v2).sum()) / (l1 * l2) >= dot_thresh:
                    continue
                exc = float(_pt_to_seg_dist(ch[ia + 1:ic], ch[ia], ch[ic]).max())
                if exc < best_exc:
                    best_exc = exc
                    best_pos = k
            if best_pos < 0:
                break
            del surv[best_pos]

        if len(surv) < n:
            for j in range(len(surv) - 1):
                a, b = surv[j], surv[j + 1]
                if b - a > 1:
                    run_exc = float(_pt_to_seg_dist(ch[a + 1:b], ch[a], ch[b]).max())
                    if run_exc > max_exc:
                        max_exc = run_exc
                    clusters_removed += 1
                    nodes_removed += (b - a - 1)
            edge_chains[ei] = [u0[surv], u1[surv], ch[surv], s0, s1, iso0, iso1]

    at, ae = _count_chain_hairpins(edge_chains, dot_thresh=dot_thresh)
    stats["hairpin_after_turns"] = stats.get("hairpin_after_turns", 0) + int(at)
    stats["hairpin_after_edges"] = stats.get("hairpin_after_edges", 0) + int(ae)
    stats["hairpin_clusters_removed"] = stats.get("hairpin_clusters_removed", 0) + int(clusters_removed)
    stats["hairpin_nodes_removed"] = stats.get("hairpin_nodes_removed", 0) + int(nodes_removed)
    stats["hairpin_max_excursion"] = max(float(stats.get("hairpin_max_excursion", 0.0)), float(max_exc))


def _poly_hairpins_arr(pts, dot_thresh=-0.5):
    if len(pts) < 3:
        return 0
    v = np.diff(pts, axis=0)
    l = np.linalg.norm(v, axis=1)
    idx = np.flatnonzero(l > 1e-10)
    if len(idx) < 2:
        return 0
    vv = v[idx]
    ll = l[idx]
    c = (vv[:-1] * vv[1:]).sum(1) / (ll[:-1] * ll[1:])
    return int((c < dot_thresh).sum())


def _curve_hairpins_arr(deg, ctrl, U, dot_thresh=-0.5, mult=4):
    if deg == 1:
        return _poly_hairpins_arr(ctrl, dot_thresh=dot_thresh)
    n_s = max(128, len(ctrl) * mult)
    ts = np.linspace(float(U[deg]), float(U[len(ctrl)]), n_s)
    pts = _eval_curve_fast(deg, ctrl, U, ts)
    return _poly_hairpins_arr(pts, dot_thresh=dot_thresh)


def _transverse_crease_pins(u, sf):
    """Pin nodes that cross or enter/exit a C0 surface crease without pinning interior bounces sliding along the same crease."""
    n = len(u)
    pin = np.zeros(n, dtype=bool)
    for ax in (0, 1):
        for ck in _crease_knots(sf, ax):
            on_c = np.abs(u[:, ax] - ck) < 1e-9
            if not on_c.any():
                continue
            for k in range(1, n - 1):
                if on_c[k]:
                    if not (on_c[k - 1] and on_c[k + 1]):
                        pin[k] = True
                elif (u[k - 1, ax] - ck) * (u[k + 1, ax] - ck) < -1e-18:
                    pin[k] = True
    return pin


def _clean_3d_chain_hooks(Xs, pinned_mask=None, max_excursion=5e-4, dot_thresh=-0.5):
    """Clean closed self-retracing spurs + 1/2-vertex <5e-4 mm reversals on a standalone 3D chain (e.g. SEAM Xs)."""
    n = len(Xs)
    is_closed_edge = float(np.linalg.norm(Xs[0] - Xs[-1])) < 2e-5
    min_rem = 4 if is_closed_edge else 2
    if n <= min_rem:
        return Xs, 0, 0
    pin = np.zeros(n, dtype=bool) if pinned_mask is None else pinned_mask.copy()
    pin[0] = True
    pin[-1] = True

    spurs = 0
    surv = list(range(n))
    changed = True
    while changed and len(surv) > min_rem:
        changed = False
        m = len(surv)
        for a in range(m - 2):
            pa = Xs[surv[a]]
            for b in range(min(m - 1, a + 24), a + 1, -1):
                if m - (b - a) < min_rem:
                    continue
                pb = Xs[surv[b]]
                if float(np.linalg.norm(pa - pb)) < 2e-5:
                    sub = Xs[[surv[k] for k in range(a + 1, b + 1)]]
                    if float(np.linalg.norm(sub - pa, axis=1).max()) < 5e-3:
                        if b == m - 1:
                            del surv[a:b]
                        else:
                            del surv[a + 1:b + 1]
                        spurs += 1
                        changed = True
                        break
            if changed:
                break

    ch = Xs[surv]
    pin = pin[surv]
    pin[0] = True
    pin[-1] = True
    clusters = 0
    surv2 = list(range(len(ch)))
    while len(surv2) > min_rem:
        best_exc = max_excursion
        best_slice = None
        for k in range(1, len(surv2) - 1):
            ib = surv2[k]
            if not pin[ib]:
                ia, ic = surv2[k - 1], surv2[k + 1]
                v1, v2 = ch[ib] - ch[ia], ch[ic] - ch[ib]
                l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if l1 > 1e-12 and l2 > 1e-12 and float((v1 * v2).sum()) / (l1 * l2) < dot_thresh:
                    exc = float(_pt_to_seg_dist(ch[ia + 1:ic], ch[ia], ch[ic]).max())
                    if exc < best_exc:
                        best_exc = exc
                        best_slice = (k, k + 1)
            if k + 2 < len(surv2) and len(surv2) - 2 >= min_rem and (not pin[surv2[k]]) and (not pin[surv2[k + 1]]):
                ia, ib1, ib2, id_ = surv2[k - 1], surv2[k], surv2[k + 1], surv2[k + 2]
                vi, vo = ch[ib1] - ch[ia], ch[id_] - ch[ib2]
                li, lo = float(np.linalg.norm(vi)), float(np.linalg.norm(vo))
                if li > 1e-12 and lo > 1e-12 and float((vi * vo).sum()) / (li * lo) < dot_thresh:
                    exc = float(_pt_to_seg_dist(ch[ia + 1:id_], ch[ia], ch[id_]).max())
                    if exc < best_exc:
                        best_exc = exc
                        best_slice = (k, k + 2)
        if best_slice is None:
            break
        del surv2[best_slice[0]:best_slice[1]]
        clusters += 1
    return ch[surv2], spurs, clusters


def _cleanup_mated_chain_v2(U0, U1, XM, sf0, sf1, iso0, iso1, max_excursion=5e-4, dot_thresh=-0.5):
    """Unified cleanup v2 on (U0, U1, XM) with Xa, Xb already pinned at XM[0], XM[-1]:
    pre-thins near-zero steps, collapses closed self-retracing spurs, and removes 1/2-vertex 3D boxy & UV micro-reversals.
    """
    n = len(XM)
    is_closed_edge = float(np.linalg.norm(XM[0] - XM[-1])) < 2e-5
    min_rem = 4 if is_closed_edge else 2
    if n <= min_rem:
        return U0, U1, XM, 0, 0

    total3 = float(np.linalg.norm(np.diff(XM, axis=0), axis=1).sum())
    if total3 > 1e-11:
        pin0 = _transverse_crease_pins(U0, sf0) | _transverse_crease_pins(U1, sf1)
        keep0 = [0]
        thresh0 = 1e-6 * total3
        for i in range(1, n - 1):
            if pin0[i] or float(np.linalg.norm(XM[i] - XM[keep0[-1]])) > thresh0:
                keep0.append(i)
        if len(keep0) > 1 and (not pin0[keep0[-1]]) and float(np.linalg.norm(XM[-1] - XM[keep0[-1]])) <= thresh0:
            keep0.pop()
        keep0.append(n - 1)
        if len(keep0) >= min_rem:
            U0, U1, XM = U0[keep0], U1[keep0], XM[keep0]
            n = len(XM)

    spurs = 0
    surv = list(range(n))
    changed = True
    while changed and len(surv) > min_rem:
        changed = False
        m = len(surv)
        for a in range(m - 2):
            pa = XM[surv[a]]
            for b in range(min(m - 1, a + 24), a + 1, -1):
                if m - (b - a) < min_rem:
                    continue
                pb = XM[surv[b]]
                if float(np.linalg.norm(pa - pb)) < 2e-5:
                    sub = XM[[surv[k] for k in range(a + 1, b + 1)]]
                    if float(np.linalg.norm(sub - pa, axis=1).max()) < 5e-3:
                        if b == m - 1:
                            del surv[a:b]
                        else:
                            del surv[a + 1:b + 1]
                        spurs += 1
                        changed = True
                        break
            if changed:
                break

    u0, u1, ch = U0[surv], U1[surv], XM[surv]
    n = len(ch)
    if n <= min_rem:
        return u0, u1, ch, spurs, 0

    p0 = sf0.eval(u0[:, 0], u0[:, 1])
    p1 = sf1.eval(u1[:, 0], u1[:, 1])
    pinned = _transverse_crease_pins(u0, sf0) | _transverse_crease_pins(u1, sf1)
    pinned[0] = True
    pinned[-1] = True

    chk_uv0 = iso0 not in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO)
    chk_uv1 = iso1 not in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO)
    sc0 = np.maximum(sf0.range, 1e-12)
    sc1 = np.maximum(sf1.range, 1e-12)

    def _bad_mask_1(arr, sc=None):
        v = np.diff(arr, axis=0)
        l = np.linalg.norm(v, axis=1)
        ok = (l[:-1] > 1e-12) & (l[1:] > 1e-12)
        bad = np.zeros(len(arr) - 2, dtype=bool)
        if ok.any():
            bad[ok] = ((v[:-1][ok] * v[1:][ok]).sum(1) / (l[:-1][ok] * l[1:][ok])) < dot_thresh
        if sc is not None:
            vs = v / sc
            ls = np.linalg.norm(vs, axis=1)
            oks = (ls[:-1] > 1e-12) & (ls[1:] > 1e-12)
            if oks.any():
                bad[oks] |= ((vs[:-1][oks] * vs[1:][oks]).sum(1) / (ls[:-1][oks] * ls[1:][oks])) < dot_thresh
        return bad

    def _bad_mask_2(arr, sc=None):
        if len(arr) < 4:
            return np.zeros(0, dtype=bool)
        v = np.diff(arr, axis=0)
        v_in, v_out = v[:-2], v[2:]
        li, lo = np.linalg.norm(v_in, axis=1), np.linalg.norm(v_out, axis=1)
        ok = (li > 1e-12) & (lo > 1e-12)
        bad = np.zeros(len(arr) - 3, dtype=bool)
        if ok.any():
            bad[ok] = ((v_in[ok] * v_out[ok]).sum(1) / (li[ok] * lo[ok])) < dot_thresh
        if sc is not None:
            vsi, vso = v_in / sc, v_out / sc
            lsi, lso = np.linalg.norm(vsi, axis=1), np.linalg.norm(vso, axis=1)
            oks = (lsi > 1e-12) & (lso > 1e-12)
            if oks.any():
                bad[oks] |= ((vsi[oks] * vso[oks]).sum(1) / (lsi[oks] * lso[oks])) < dot_thresh
        return bad

    def _exc_3d(ia, id_):
        e_xm = float(_pt_to_seg_dist(ch[ia + 1:id_], ch[ia], ch[id_]).max())
        if e_xm >= max_excursion:
            return e_xm
        e_p0 = float(_pt_to_seg_dist(p0[ia + 1:id_], p0[ia], p0[id_]).max())
        if e_p0 >= max_excursion:
            return e_p0
        e_p1 = float(_pt_to_seg_dist(p1[ia + 1:id_], p1[ia], p1[id_]).max())
        return max(e_xm, e_p0, e_p1)

    clusters = 0
    surv2 = list(range(n))
    while len(surv2) > min_rem:
        idx_arr = np.asarray(surv2, dtype=int)
        ch_s = ch[idx_arr]
        pin_s = pinned[idx_arr]
        b1 = _bad_mask_1(ch_s)
        if chk_uv0:
            b1 |= _bad_mask_1(u0[idx_arr], sc0)
        if chk_uv1:
            b1 |= _bad_mask_1(u1[idx_arr], sc1)
        b1 &= ~pin_s[1:-1]

        if len(surv2) >= 4 and len(surv2) - 2 >= min_rem:
            b2 = _bad_mask_2(ch_s)
            if chk_uv0:
                b2 |= _bad_mask_2(u0[idx_arr], sc0)
            if chk_uv1:
                b2 |= _bad_mask_2(u1[idx_arr], sc1)
            b2 &= (~pin_s[1:-2]) & (~pin_s[2:-1])
        else:
            b2 = np.zeros(0, dtype=bool)

        cand1 = np.flatnonzero(b1) + 1
        cand2 = np.flatnonzero(b2) + 1
        if len(cand1) == 0 and len(cand2) == 0:
            break

        best_exc = max_excursion
        best_slice = None
        for k in cand1:
            exc = _exc_3d(surv2[k - 1], surv2[k + 1])
            if exc < best_exc:
                best_exc = exc
                best_slice = (int(k), int(k) + 1)
        for k in cand2:
            exc = _exc_3d(surv2[k - 1], surv2[k + 2])
            if exc < best_exc:
                best_exc = exc
                best_slice = (int(k), int(k) + 2)
        if best_slice is None:
            break
        del surv2[best_slice[0]:best_slice[1]]
        clusters += 1

    u0_o, u1_o, ch_o = u0[surv2], u1[surv2], ch[surv2]
    if ENABLE_ENDPOINT_CHATTER_CLEANUP and len(ch_o) >= 4:
        pin_o = _transverse_crease_pins(u0_o, sf0) | _transverse_crease_pins(u1_o, sf1)
        pin_o[0] = True
        pin_o[-1] = True
        u0_o, u1_o, ch_o, ec_rem = _strip_endpoint_chatter(
            u0_o, u1_o, ch_o, pin_o, sf0, sf1, chk_uv0, chk_uv1, min_rem, dot_thresh
        )
        clusters += ec_rem
    return u0_o, u1_o, ch_o, spurs, clusters


def _strip_endpoint_chatter(u0, u1, ch, pinned, sf0, sf1, chk_uv0, chk_uv1, min_rem=2, dot_thresh=-0.5, max_dist=1e-3):
    """Strip multi-bounce (>=2 reversals) sub-max_dist oscillations abutting pinned endpoints, guarded by max_cp/d_ff."""
    removed = 0
    rng0 = max(float(sf0.range.max()), 1e-12)
    rng1 = max(float(sf1.range.max()), 1e-12)
    ts = np.linspace(0.0, 1.0, 17)

    def _revs(arr):
        if len(arr) < 3:
            return 0
        v = np.diff(arr, axis=0)
        l = np.linalg.norm(v, axis=1)
        ok = (l[:-1] > 1e-12) & (l[1:] > 1e-12)
        if not ok.any():
            return 0
        return int((((v[:-1][ok] * v[1:][ok]).sum(1) / (l[:-1][ok] * l[1:][ok])) < dot_thresh).sum())

    def _seg_ok(ia, ib):
        # Verify linear chord [ia, ib] keeps surface-to-surface d_ff and surface-to-chord max_cp <= max_dist
        p_ch = (1.0 - ts[:, None]) * ch[ia] + ts[:, None] * ch[ib]
        uv0_s = (1.0 - ts[:, None]) * u0[ia] + ts[:, None] * u0[ib]
        uv1_s = (1.0 - ts[:, None]) * u1[ia] + ts[:, None] * u1[ib]
        P0 = sf0.eval(uv0_s[:, 0], uv0_s[:, 1])
        P1 = sf1.eval(uv1_s[:, 0], uv1_s[:, 1])
        d_ff_new = float(np.linalg.norm(P0 - P1, axis=1).max())
        max_cp = max(float(np.linalg.norm(P0 - p_ch, axis=1).max()), float(np.linalg.norm(P1 - p_ch, axis=1).max()))
        if d_ff_new > max_dist or max_cp > max_dist:
            return False
        # Do not worsen d_ff over the original interior nodes
        Q0 = sf0.eval(u0[ia:ib + 1, 0], u0[ia:ib + 1, 1])
        Q1 = sf1.eval(u1[ia:ib + 1, 0], u1[ia:ib + 1, 1])
        d_ff_old = float(np.linalg.norm(Q0 - Q1, axis=1).max())
        return d_ff_new <= max(d_ff_old + 1e-4, 5e-4)

    # Check suffix abutting ch[-1], then prefix abutting ch[0]
    for side in ("end", "start"):
        n = len(ch)
        if n <= max(min_rem, 3):
            break
        if side == "end":
            p_end = ch[-1]
            # Walk inward through unpinned vertices strictly within max_dist of p_end
            j = n - 2
            while j >= 1 and (not pinned[j]) and float(np.linalg.norm(ch[j] - p_end)) < max_dist:
                j -= 1
            a, b = j, n - 1  # interior nodes to consider dropping: (a+1 .. b-1)
        else:
            p_end = ch[0]
            j = 1
            while j <= n - 2 and (not pinned[j]) and float(np.linalg.norm(ch[j] - p_end)) < max_dist:
                j += 1
            a, b = 0, j

        m_drop = (b - a) - 1
        if m_drop < 2 or (n - m_drop) < min_rem:
            continue
        revs = _revs(ch[a:b + 1])
        if chk_uv0:
            revs = max(revs, _revs(u0[a:b + 1]))
        if chk_uv1:
            revs = max(revs, _revs(u1[a:b + 1]))
        if revs < 2:
            continue
        if not _seg_ok(a, b):
            continue
        keep = np.ones(n, dtype=bool)
        keep[a + 1:b] = False
        if float(np.ptp(u0[keep], axis=0).max()) <= 1e-12 * rng0 or float(np.ptp(u1[keep], axis=0).max()) <= 1e-12 * rng1:
            continue
        u0, u1, ch, pinned = u0[keep], u1[keep], ch[keep], pinned[keep]
        removed += m_drop

    return u0, u1, ch, removed


def _collapse_sharp_apex_bevels(U0, U1, XM, s0, s1, iso0, iso1, srf_objs, max_bevel=2e-4, dot_thresh=-0.5):
    """Collapse sub-max_bevel micro-chords bridging sharp reversals (dot < dot_thresh) into a single apex point."""
    sf0, sf1 = srf_objs[s0], srf_objs[s1]
    is_closed = float(np.linalg.norm(XM[0] - XM[-1])) < 2e-5
    min_rem = 4 if is_closed else 3
    collapsed = 0
    while len(XM) > min_rem:
        n = len(XM)
        pinned = _transverse_crease_pins(U0, sf0) | _transverse_crease_pins(U1, sf1)
        pinned[0] = True
        pinned[-1] = True
        best_k = None
        best_d = max_bevel
        for k in range(1, n - 2):
            if pinned[k] and pinned[k + 1]:
                continue
            d_bev = float(np.linalg.norm(XM[k + 1] - XM[k]))
            if d_bev >= best_d:
                continue
            v_in = XM[k] - XM[k - 1]
            v_out = XM[k + 2] - XM[k + 1]
            ni, no = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if ni <= 1e-12 or no <= 1e-12:
                continue
            if float(np.dot(v_in, v_out)) / (ni * no) < dot_thresh:
                best_d = d_bev
                best_k = k
        if best_k is None:
            break
        k = best_k
        if pinned[k]:
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[k + 1] = False
            U0, U1, XM = U0[keep_mask], U1[keep_mask], XM[keep_mask]
        elif pinned[k + 1]:
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[k] = False
            U0, U1, XM = U0[keep_mask], U1[keep_mask], XM[keep_mask]
        else:
            u0_m = 0.5 * (U0[k] + U0[k + 1])
            u1_m = 0.5 * (U1[k] + U1[k + 1])
            p0_m = sf0.eval(u0_m[None, 0], u0_m[None, 1])[0]
            p1_m = sf1.eval(u1_m[None, 0], u1_m[None, 1])[0]
            p_tgt = 0.5 * (p0_m + p1_m)
            lo0, hi0 = _subpatch_bounds(sf0, U0[k], U0[k + 1], iso0)
            lo1, hi1 = _subpatch_bounds(sf1, U1[k], U1[k + 1], iso1)
            u0_p = _project_grouped(srf_objs, np.array([s0], np.int64), p_tgt[None, :], u0_m[None, :], lo0[None, :], hi0[None, :], rounds=8)[0]
            u1_p = _project_grouped(srf_objs, np.array([s1], np.int64), p_tgt[None, :], u1_m[None, :], lo1[None, :], hi1[None, :], rounds=8)[0]
            q0 = sf0.eval(u0_p[None, 0], u0_p[None, 1])[0]
            q1 = sf1.eval(u1_p[None, 0], u1_p[None, 1])[0]
            if float(np.linalg.norm(q0 - q1)) <= max(float(np.linalg.norm(p0_m - p1_m)), 1e-6) + 1e-5:
                u0_m, u1_m = u0_p, u1_p
                p_apex = 0.5 * (q0 + q1)
            else:
                p_apex = p_tgt
            U0 = U0.copy()
            U1 = U1.copy()
            XM = XM.copy()
            U0[k] = u0_m
            U1[k] = u1_m
            XM[k] = p_apex
            keep_mask = np.ones(n, dtype=bool)
            keep_mask[k + 1] = False
            U0, U1, XM = U0[keep_mask], U1[keep_mask], XM[keep_mask]
        collapsed += 1
    return U0, U1, XM, collapsed


def _find_sharp_reversal_splits(U0, U1, XM, sf0, sf1, min_angle_deg=120.0, min_subedge_len=0.005):
    """Return sorted interior indices where net 3D turn >= min_angle_deg and all sub-edges stay >= min_subedge_len."""
    n = len(XM)
    if n < 3:
        return []
    seg_len = np.linalg.norm(np.diff(XM, axis=0), axis=1)
    arc = np.zeros(n, dtype=float)
    arc[1:] = np.cumsum(seg_len)
    total_len = float(arc[-1])
    if total_len < 2.0 * min_subedge_len:
        return []

    cos_thresh = math.cos(math.radians(min_angle_deg))
    rng0 = max(float(sf0.range.max()), 1e-12)
    rng1 = max(float(sf1.range.max()), 1e-12)
    cands = []
    for k in range(1, n - 1):
        if arc[k] < min_subedge_len or (total_len - arc[k]) < min_subedge_len:
            continue
        v_in = XM[k] - XM[k - 1]
        v_out = XM[k + 1] - XM[k]
        ni, no = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        if ni <= 1e-12 or no <= 1e-12:
            continue
        cs = float(np.dot(v_in, v_out)) / (ni * no)
        if cs <= cos_thresh:
            cands.append((cs, -min(arc[k], total_len - arc[k]), k))
    if not cands:
        return []

    cands.sort()
    kept = [0, n - 1]
    for _, _, k in cands:
        pos = bisect.bisect_left(kept, k)
        left, right = kept[pos - 1], kept[pos]
        if k - left < 1 or right - k < 1:
            continue
        if (arc[k] - arc[left]) < min_subedge_len or (arc[right] - arc[k]) < min_subedge_len:
            continue
        if float(np.ptp(U0[left:k + 1], axis=0).max()) <= 1e-12 * rng0:
            continue
        if float(np.ptp(U0[k:right + 1], axis=0).max()) <= 1e-12 * rng0:
            continue
        if float(np.ptp(U1[left:k + 1], axis=0).max()) <= 1e-12 * rng1:
            continue
        if float(np.ptp(U1[k:right + 1], axis=0).max()) <= 1e-12 * rng1:
            continue
        kept.insert(pos, k)
    return kept[1:-1]


def _split_mated_edge_at_indices(
    ei, split_idx, U0, U1, XM, s0, s1, iso0, iso1,
    c2, c3, verts, edges, trims, loops, f_of_trim, trim_raw_uv, edge_chains, orig_chains, vert_max_tol, tol_min,
):
    """Split mated edge ei at split_idx along (U0, U1, XM) cleanly before curve fitting."""
    e = edges[ei]
    t0, t1 = e[3]
    ea, eb = e[2]
    pts_idx = [0] + list(split_idx) + [len(XM) - 1]
    m = len(pts_idx) - 1
    rev_t0 = bool(trims[t0][4])
    rev_t1 = bool(trims[t1][4])

    v_seq = [ea]
    for k in split_idx:
        vi_new = len(verts)
        verts.append([tuple(map(float, XM[k])), [], tol_min])
        vert_max_tol.append(tol_min)
        v_seq.append(vi_new)
    v_seq.append(eb)

    sub_eis, sub_t0s, sub_t1s = [], [], []
    for j in range(m):
        a, b = pts_idx[j], pts_idx[j + 1]
        va_j, vb_j = v_seq[j], v_seq[j + 1]
        sub_U0 = U0[a:b + 1].copy()
        sub_U1 = U1[a:b + 1].copy()
        sub_XM = XM[a:b + 1].copy()
        raw_sub0 = sub_U0[::-1].copy() if rev_t0 else sub_U0.copy()
        raw_sub1 = sub_U1[::-1].copy() if rev_t1 else sub_U1.copy()
        tv0 = (vb_j, va_j) if rev_t0 else (va_j, vb_j)
        tv1 = (vb_j, va_j) if rev_t1 else (va_j, vb_j)

        if j == 0:
            sub_ei, st0, st1 = ei, t0, t1
            e[2] = (va_j, vb_j)
            trims[t0][3] = tv0
            trims[t1][3] = tv1
            trim_raw_uv[t0] = raw_sub0
            trim_raw_uv[t1] = raw_sub1
        else:
            sub_ei = len(edges)
            c3_i = len(c3)
            c3.append(None)
            st0 = len(trims)
            c2_i0 = len(c2)
            c2.append(None)
            trims.append([c2_i0, trims[t0][1], sub_ei, tv0, rev_t0, onbrep.MATED, iso0, trims[t0][7]])
            trim_raw_uv.append(raw_sub0)
            f_of_trim[st0] = f_of_trim[t0]

            st1 = len(trims)
            c2_i1 = len(c2)
            c2.append(None)
            trims.append([c2_i1, trims[t1][1], sub_ei, tv1, rev_t1, onbrep.MATED, iso1, trims[t1][7]])
            trim_raw_uv.append(raw_sub1)
            f_of_trim[st1] = f_of_trim[t1]

            edges.append([c3_i, e[1], (va_j, vb_j), [st0, st1], e[4]])

        edge_chains[sub_ei] = [sub_U0, sub_U1, sub_XM, s0, s1, iso0, iso1]
        orig_chains[sub_ei] = (sub_U0.copy(), sub_U1.copy(), sub_XM.copy())
        sub_eis.append(sub_ei)
        sub_t0s.append(st0)
        sub_t1s.append(st1)

    if ei in verts[eb][1]:
        verts[eb][1][verts[eb][1].index(ei)] = sub_eis[-1]
    elif sub_eis[-1] not in verts[eb][1]:
        verts[eb][1].append(sub_eis[-1])
    for j in range(1, m):
        verts[v_seq[j]][1] = [sub_eis[j - 1], sub_eis[j]]

    seq0 = list(reversed(sub_t0s)) if rev_t0 else list(sub_t0s)
    lp0 = loops[trims[t0][7]][0]
    p0 = lp0.index(t0)
    lp0[p0:p0 + 1] = seq0

    seq1 = list(reversed(sub_t1s)) if rev_t1 else list(sub_t1s)
    lp1 = loops[trims[t1][7]][0]
    p1 = lp1.index(t1)
    lp1[p1:p1 + 1] = seq1


def _surface_uv_metric(sf, U, P_3d):
    n = len(U)
    du = 1e-5 * max(float(sf.range[0]), 1e-6)
    dv = 1e-5 * max(float(sf.range[1]), 1e-6)
    su = np.where(U[:, 0] + du <= sf.hi[0], du, -du)
    sv = np.where(U[:, 1] + dv <= sf.hi[1], dv, -dv)
    u_q = np.concatenate([U[:, 0] + su, U[:, 0]])
    v_q = np.concatenate([U[:, 1], U[:, 1] + sv])
    Pq = sf.eval(u_q, v_q)
    Ju = np.linalg.norm(Pq[:n] - P_3d, axis=1) / np.abs(su)
    Jv = np.linalg.norm(Pq[n:] - P_3d, axis=1) / np.abs(sv)
    floor = 1e-3 / np.maximum(sf.range, 1e-12)
    return np.maximum(np.column_stack([Ju, Jv]), floor[None, :])


def _de_boor_knots(ts, n):
    if n <= 4:
        return np.empty(0)
    M = len(ts) - 1
    idx_f = np.linspace(0, M, n - 2)[1:-1]
    if M >= 4:
        a = np.clip(idx_f - 1.5, 0.0, float(M - 3))
        ia = np.floor(a).astype(int)
        fr = a - ia
        v0 = (ts[ia + 1] + ts[ia + 2] + ts[ia + 3]) / 3.0
        ia1 = np.minimum(ia + 1, M - 3)
        v1 = (ts[ia1 + 1] + ts[ia1 + 2] + ts[ia1 + 3]) / 3.0
        ik = (1.0 - fr) * v0 + fr * v1
    else:
        ik = np.interp(idx_f, np.arange(M + 1), ts)
    ik = np.asarray(ik, float)
    eps = 1e-9 * float(ts[-1] - ts[0])
    for i in range(len(ik)):
        lo = (ts[0] + eps) if i == 0 else (ik[i - 1] + eps)
        hi = ts[-1] - eps * (len(ik) - i)
        ik[i] = min(max(ik[i], lo), hi)
    return ik


def _g1_hermite_span_strict(Ps, ts, tol_per_chord, pin_start_tangent=False, pin_end_tangent=False):
    M = len(Ps) - 1
    if M == 1:
        ctrl = np.vstack([Ps[0] * (1.0 - f) + Ps[1] * f for f in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)])
        return ctrl, np.empty(0)
    dP = np.diff(Ps, axis=0)
    h = np.linalg.norm(dP, axis=1)
    v_hat = dP / np.maximum(h[:, None], 1e-30)

    T = np.zeros_like(Ps)
    T[0] = v_hat[0]
    T[-1] = v_hat[-1]
    for k in range(1, M):
        tk = h[k] * v_hat[k - 1] + h[k - 1] * v_hat[k]
        tn = float(np.linalg.norm(tk))
        tk = (tk / tn) if tn > 1e-15 else v_hat[k]
        if float((tk * v_hat[k - 1]).sum()) < 0.7071 or float((tk * v_hat[k]).sum()) < 0.7071:
            tk = 0.5 * (v_hat[k - 1] + v_hat[k])
            tn2 = float(np.linalg.norm(tk))
            tk = (tk / tn2) if tn2 > 1e-12 else v_hat[k]
        T[k] = tk
    if M >= 2:
        if not pin_start_tangent:
            t0 = 2.0 * v_hat[0] - T[1]
            if float((t0 * v_hat[0]).sum()) > 0.866:
                T[0] = t0 / max(float(np.linalg.norm(t0)), 1e-15)
        if not pin_end_tangent:
            tM = 2.0 * v_hat[-1] - T[-2]
            if float((tM * v_hat[-1]).sum()) > 0.866:
                T[-1] = tM / max(float(np.linalg.norm(tM)), 1e-15)

    ctrls = [Ps[0:1]]
    ik_list = []
    for k in range(M):
        ca = max(-1.0, min(1.0, float((T[k] * v_hat[k]).sum())))
        cb = max(-1.0, min(1.0, float((T[k + 1] * v_hat[k]).sum())))
        s_max = max((max(0.0, 1.0 - ca * ca)) ** 0.5, (max(0.0, 1.0 - cb * cb)) ** 0.5)
        al = h[k] / 3.0
        if s_max > 1e-9:
            al = min(al, (4.0 / 3.0) * float(tol_per_chord[k]) / s_max)
        q1 = Ps[k] + al * T[k]
        q2 = Ps[k + 1] - al * T[k + 1]
        ctrls.append(np.vstack([q1, q2, Ps[k + 1]]))
        if k + 1 < M:
            ik_list.extend([float(ts[k + 1])] * 3)
    return np.vstack(ctrls), np.array(ik_list, float)


def _rdp_monotone_indices(Ps, tol, J_nodes=None):
    m = len(Ps)
    if m <= 3 or tol <= 0.0:
        return np.arange(m, dtype=int)
    keep = np.zeros(m, dtype=bool)
    keep[0] = True
    keep[-1] = True
    # Pin vertices with discrete turn > 30 deg (dot < 0.866) so simplification never merges two turns into >120 deg
    v0 = np.diff(Ps, axis=0)
    l0 = np.linalg.norm(v0, axis=1)
    ok0 = (l0[:-1] > 1e-12) & (l0[1:] > 1e-12)
    if ok0.any():
        c0 = np.ones(m - 2, dtype=float)
        c0[ok0] = (v0[:-1][ok0] * v0[1:][ok0]).sum(1) / (l0[:-1][ok0] * l0[1:][ok0])
        keep[1:-1] |= (c0 < 0.866)
    stack = []
    anchors = np.flatnonzero(keep)
    for a_i, b_i in zip(anchors[:-1], anchors[1:]):
        if b_i - a_i > 1:
            stack.append((int(a_i), int(b_i)))
    while stack:
        a, b = stack.pop()
        if b - a <= 1:
            continue
        sub = Ps[a + 1:b]
        A, B = Ps[a], Ps[b]
        AB = B - A
        if J_nodes is not None:
            J = np.maximum(J_nodes[a], np.maximum(J_nodes[b], J_nodes[a + 1:b].max(axis=0)))
            ABw = AB * J
            ab2 = float((ABw * ABw).sum())
            Ww = (sub - A) * J
            d = np.linalg.norm(Ww, axis=1) if ab2 <= 1e-30 else np.linalg.norm(Ww - np.clip((Ww * ABw).sum(1) / ab2, 0.0, 1.0)[:, None] * ABw, axis=1)
        else:
            ab2 = float((AB * AB).sum())
            W = sub - A
            d = np.linalg.norm(W, axis=1) if ab2 <= 1e-30 else np.linalg.norm(W - np.clip((W * AB).sum(1) / ab2, 0.0, 1.0)[:, None] * AB, axis=1)
        im = int(d.argmax())
        if float(d[im]) > tol:
            mid = a + 1 + im
            keep[mid] = True
            stack.append((a, mid))
            stack.append((mid, b))
    idx = np.flatnonzero(keep)
    for _ in range(4):
        P_s = Ps[idx]
        if len(P_s) < 3:
            break
        v = np.diff(P_s, axis=0)
        l = np.linalg.norm(v, axis=1)
        ok = (l[:-1] > 1e-12) & (l[1:] > 1e-12)
        bad = np.zeros(len(P_s) - 2, dtype=bool)
        if ok.any():
            bad[ok] = ((v[:-1][ok] * v[1:][ok]).sum(1) / (l[:-1][ok] * l[1:][ok])) < 0.5
        if not bad.any():
            break
        added = False
        for k in np.flatnonzero(bad):
            a, b, c = int(idx[k]), int(idx[k + 1]), int(idx[k + 2])
            if b - a > 1:
                keep[(a + b) // 2] = True
                added = True
            if c - b > 1:
                keep[(b + c) // 2] = True
                added = True
        if not added:
            break
        idx = np.flatnonzero(keep)
    return idx


def _local_weighted_chord_dist(fit_pts, chord_idx, Ps, J_chord=None):
    M = len(Ps) - 1
    best = np.full(len(fit_pts), 1e30, float)
    for off in (-1, 0, 1):
        k = np.clip(chord_idx + off, 0, M - 1)
        A = Ps[k]
        V = Ps[k + 1] - A
        if J_chord is not None:
            J = J_chord[k]
            Vw = V * J
            Ww = (fit_pts - A) * J
            vv = (Vw * Vw).sum(1) + 1e-30
            t = np.clip((Ww * Vw).sum(1) / vv, 0.0, 1.0)
            d = np.linalg.norm(Ww - t[:, None] * Vw, axis=1)
        else:
            vv = (V * V).sum(1) + 1e-30
            t = np.clip(((fit_pts - A) * V).sum(1) / vv, 0.0, 1.0)
            d = np.linalg.norm(fit_pts - (A + t[:, None] * V), axis=1)
        best = np.minimum(best, d)
    return float(best.max())


def _adaptive_g1_hermite_span(Ps, ts, tol_geom, J_span_nodes=None, pin_start_tangent=False, pin_end_tangent=False, pin_end_chords=False):
    """Adaptive G1-continuous chord-clamped cubic Hermite spline: minimal CVs on smooth arcs while guaranteeing <= tol_geom."""
    M = len(Ps) - 1
    if M <= 2:
        tol_ch = (tol_geom / np.maximum(np.linalg.norm(np.maximum(J_span_nodes[:-1], J_span_nodes[1:]), axis=1), 1e-6)) if J_span_nodes is not None else np.full(M, tol_geom, float)
        return _g1_hermite_span_strict(Ps, ts, tol_ch, pin_start_tangent=pin_start_tangent, pin_end_tangent=pin_end_tangent)

    keep = np.zeros(M + 1, dtype=bool)
    keep[0] = True
    keep[-1] = True
    if pin_end_chords:
        if pin_start_tangent:
            keep[:min(4, M + 1)] = True
        if pin_end_tangent:
            keep[max(0, M - 3):] = True
    v0 = np.diff(Ps, axis=0)
    l0 = np.linalg.norm(v0, axis=1)
    ok0 = (l0[:-1] > 1e-12) & (l0[1:] > 1e-12)
    if ok0.any():
        c0 = np.ones(M - 1, dtype=float)
        c0[ok0] = (v0[:-1][ok0] * v0[1:][ok0]).sum(1) / (l0[:-1][ok0] * l0[1:][ok0])
        keep[1:-1] |= (c0 < 0.866)
        sharp = np.flatnonzero(c0 < 0.7071) + 1
        for si_k in sharp:
            if si_k - 1 >= 0:
                keep[si_k - 1] = True
            if si_k + 1 <= M:
                keep[si_k + 1] = True

    r_coarse = _rdp_monotone_indices(Ps, 4.0 * tol_geom, J_span_nodes)
    keep[r_coarse] = True
    T1 = float(ts[-1])
    ts_mid = 0.5 * (ts[:-1] + ts[1:])
    J_ch_all = np.maximum(J_span_nodes[:-1], J_span_nodes[1:]) if J_span_nodes is not None else None

    for _ in range(6):
        r_idx = np.flatnonzero(keep)
        Ps_h, ts_h = Ps[r_idx], ts[r_idx]
        Mh = len(Ps_h) - 1
        tol_ch = (0.85 * tol_geom / np.maximum(np.linalg.norm(np.maximum(J_span_nodes[r_idx[:-1]], J_span_nodes[r_idx[1:]]), axis=1), 1e-6)) if J_span_nodes is not None else np.full(Mh, 0.85 * tol_geom, float)
        ctrl, ik = _g1_hermite_span_strict(Ps_h, ts_h, tol_ch, pin_start_tangent=pin_start_tangent, pin_end_tangent=pin_end_tangent)
        if Mh == M:
            return ctrl, ik
        U_sp = np.concatenate([[0.0] * 4, ik, [T1] * 4])
        fit_s = _eval_curve_fast(3, ctrl, U_sp, ts)
        fit_m = _eval_curve_fast(3, ctrl, U_sp, ts_mid)

        err_node = np.zeros(M + 1, float)
        if J_span_nodes is not None:
            err_node[1:-1] = np.linalg.norm((fit_s[1:-1] - Ps[1:-1]) * J_span_nodes[1:-1], axis=1)
        else:
            err_node[1:-1] = np.linalg.norm(fit_s[1:-1] - Ps[1:-1], axis=1)
        if float(err_node.max()) > tol_geom:
            best_n = np.full(M + 1, 1e30, float)
            best_n[0] = best_n[-1] = 0.0
            k_base = np.arange(1, M)
            for off in (-1, 0):
                kk = np.clip(k_base + off, 0, M - 1)
                A = Ps[kk]
                V = Ps[kk + 1] - A
                if J_ch_all is not None:
                    J = J_ch_all[kk]
                    Vw, Ww = V * J, (fit_s[1:-1] - A) * J
                    t_p = np.clip((Ww * Vw).sum(1) / ((Vw * Vw).sum(1) + 1e-30), 0.0, 1.0)
                    dn = np.linalg.norm(Ww - t_p[:, None] * Vw, axis=1)
                else:
                    W = fit_s[1:-1] - A
                    t_p = np.clip((W * V).sum(1) / ((V * V).sum(1) + 1e-30), 0.0, 1.0)
                    dn = np.linalg.norm(W - t_p[:, None] * V, axis=1)
                best_n[1:-1] = np.minimum(best_n[1:-1], dn)
            err_node = best_n

        best_m = np.full(M, 1e30, float)
        km_base = np.arange(M)
        for off in (-1, 0, 1):
            kk = np.clip(km_base + off, 0, M - 1)
            A = Ps[kk]
            V = Ps[kk + 1] - A
            if J_ch_all is not None:
                J = J_ch_all[kk]
                Vw, Ww = V * J, (fit_m - A) * J
                t_p = np.clip((Ww * Vw).sum(1) / ((Vw * Vw).sum(1) + 1e-30), 0.0, 1.0)
                dm = np.linalg.norm(Ww - t_p[:, None] * Vw, axis=1)
            else:
                W = fit_m - A
                t_p = np.clip((W * V).sum(1) / ((V * V).sum(1) + 1e-30), 0.0, 1.0)
                dm = np.linalg.norm(W - t_p[:, None] * V, axis=1)
            best_m = np.minimum(best_m, dm)

        if float(err_node.max()) <= tol_geom and float(best_m.max()) <= tol_geom:
            return ctrl, ik

        added = False
        for a_i, b_i in zip(r_idx[:-1], r_idx[1:]):
            if b_i - a_i <= 1:
                continue
            en_sub = err_node[a_i + 1:b_i]
            em_sub = best_m[a_i:b_i]
            mx_n = float(en_sub.max()) if len(en_sub) else 0.0
            mx_m = float(em_sub.max()) if len(em_sub) else 0.0
            if max(mx_n, mx_m) > tol_geom:
                if mx_n >= mx_m and len(en_sub):
                    k_add = int(a_i + 1 + int(en_sub.argmax()))
                else:
                    k_add = int(min(b_i - 1, max(a_i + 1, a_i + int(em_sub.argmax()))))
                if not keep[k_add]:
                    keep[k_add] = True
                    added = True
                else:
                    mid_i = (int(a_i) + int(b_i)) // 2
                    if not keep[mid_i]:
                        keep[mid_i] = True
                        added = True
        if not added:
            return ctrl, ik

    r_idx = np.flatnonzero(keep)
    Ps_h, ts_h = Ps[r_idx], ts[r_idx]
    Mh = len(Ps_h) - 1
    tol_ch = (0.85 * tol_geom / np.maximum(np.linalg.norm(np.maximum(J_span_nodes[r_idx[:-1]], J_span_nodes[r_idx[1:]]), axis=1), 1e-6)) if J_span_nodes is not None else np.full(Mh, 0.85 * tol_geom, float)
    return _g1_hermite_span_strict(Ps_h, ts_h, tol_ch, pin_start_tangent=pin_start_tangent, pin_end_tangent=pin_end_tangent)


def _encode_nurbs_curve_deg3(ctrl, U):
    dim = ctrl.shape[1]
    nc = rhino3dm.NurbsCurve(dim, False, 4, len(ctrl))
    for i, p in enumerate(ctrl):
        if dim == 2:
            nc.Points[i] = rhino3dm.Point4d(float(p[0]), float(p[1]), 0.0, 1.0)
        else:
            nc.Points[i] = rhino3dm.Point4d(float(p[0]), float(p[1]), float(p[2]), 1.0)
    for i, kv in enumerate(U[1:-1]):
        nc.Knots[i] = float(kv)
    dom = (float(U[3]), float(U[len(ctrl)]))
    return onbrep.blob(nc), dom, 3, ctrl, U


def _fast_chain_curve_hausdorff(XM, deg, ctrl, U):
    """Exact bidirectional Hausdorff distance between cleaned polyline XM and fitted curve (deg, ctrl, U)."""
    if len(XM) <= 1:
        return 0.0
    if deg == 1:
        pts_c = ctrl
        if len(XM) == len(ctrl) and np.allclose(XM, ctrl):
            return 0.0
    else:
        ks = np.unique(U[deg:len(ctrl) + 1])
        if len(ks) < 2:
            ts = np.linspace(float(U[deg]), float(U[len(ctrl)]), max(64, len(XM) * 3))
        else:
            per = max(4, min(10, int(np.ceil(max(96, len(XM) * 2) / max(len(ks) - 1, 1)))))
            ts = np.concatenate([np.linspace(float(a), float(b), per + 1)[:-1] for a, b in zip(ks[:-1], ks[1:])] + [np.array([float(ks[-1])])])
        pts_c = _eval_curve_fast(deg, ctrl, U, ts)
    if len(pts_c) <= 1:
        return 0.0
    xm_mid = 0.5 * (XM[:-1] + XM[1:])
    A_pts = np.vstack([XM, xm_mid])
    step_c = max(1, len(pts_c) // 96)
    sub_c = pts_c[::step_c]
    idx_a = np.argmin(((A_pts[:, None, :] - sub_c[None, :, :]) ** 2).sum(-1), axis=1) * step_c
    W_c = max(32, step_c * 3)
    P_c = pts_c[:-1]
    V_c = pts_c[1:] - P_c
    vv_c = (V_c * V_c).sum(1) + 1e-30
    offs_c = np.arange(-W_c, W_c + 1)
    seg_ix = np.clip(idx_a[:, None] + offs_c[None, :], 0, len(P_c) - 1)
    pa, va_s, vva = P_c[seg_ix], V_c[seg_ix], vv_c[seg_ix]
    wa = A_pts[:, None, :] - pa
    ta = np.clip((wa * va_s).sum(-1) / vva, 0.0, 1.0)
    d1 = float(np.sqrt(((wa - ta[:, :, None] * va_s) ** 2).sum(-1)).min(1).max())

    step_x = max(1, len(XM) // 96)
    sub_x = XM[::step_x]
    idx_b = np.argmin(((pts_c[:, None, :] - sub_x[None, :, :]) ** 2).sum(-1), axis=1) * step_x
    W_x = max(24, step_x * 3)
    P_x = XM[:-1]
    V_x = XM[1:] - P_x
    vv_x = (V_x * V_x).sum(1) + 1e-30
    offs_x = np.arange(-W_x, W_x + 1)
    seg_jx = np.clip(idx_b[:, None] + offs_x[None, :], 0, len(P_x) - 1)
    pb, vb_s, vvb = P_x[seg_jx], V_x[seg_jx], vv_x[seg_jx]
    wb = pts_c[:, None, :] - pb
    tb = np.clip((wb * vb_s).sum(-1) / vvb, 0.0, 1.0)
    d2 = float(np.sqrt(((wb - tb[:, :, None] * vb_s) ** 2).sum(-1)).min(1).max())
    dev = max(d1, d2)
    if dev > 4e-4:
        # Exact all-segments check if coarse window saw > 0.4 um
        return max(_pt_to_poly_dist(A_pts, pts_c), _pt_to_poly_dist(pts_c, XM))
    return dev


def _fit_constrained_pspline(pts, dim, tol_geom=2.5e-4, sf=None, X_ref=None, iso=0, stats_cnt=None):
    """Constrained P-spline smoothing approximation + CV monotonicity guard + G1 Hermite fallback."""
    pts = np.asarray(pts, float)
    if iso in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) or len(pts) <= 2:
        res = _make_poly_curve(pts[[0, -1]] if len(pts) >= 2 else pts, dim)
        if stats_cnt is not None:
            stats_cnt["pspline_spans"] = stats_cnt.get("pspline_spans", 0) + 1
        return res
    if sf is not None:
        keep2 = np.ones(len(pts), bool)
        keep2[1:-1] = np.abs(np.diff(pts, axis=0))[:-1].max(axis=1) > 1e-13 * sf.range.max()
        if not keep2.all():
            pts = pts[keep2]
            if X_ref is not None:
                X_ref = X_ref[keep2]
    if len(pts) <= 2:
        res = _make_poly_curve(pts[[0, -1]] if len(pts) == 2 else np.vstack([pts, pts]), dim)
        if stats_cnt is not None:
            stats_cnt["pspline_spans"] = stats_cnt.get("pspline_spans", 0) + 1
        return res

    ref_arr = pts if X_ref is None else np.asarray(X_ref, float)
    total = float(np.linalg.norm(np.diff(ref_arr, axis=0), axis=1).sum())
    if total <= 1e-11:
        res = _make_poly_curve(pts[[0, -1]], dim)
        if stats_cnt is not None:
            stats_cnt["pspline_spans"] = stats_cnt.get("pspline_spans", 0) + 1
        return res

    P = pts
    Xr = ref_arr if X_ref is not None else None
    if len(P) == 2:
        res = _make_poly_curve(P, dim)
        if stats_cnt is not None:
            stats_cnt["pspline_spans"] = stats_cnt.get("pspline_spans", 0) + 1
        return res

    in_hp = _poly_hairpins_arr(P, -0.5)
    scale = np.maximum(sf.range, 1e-12) if sf is not None else 1.0
    P_sc = P / scale if sf is not None else P
    sv_raw = np.diff(P, axis=0)
    l_raw = np.linalg.norm(sv_raw, axis=1, keepdims=True)
    tg_raw = sv_raw / np.maximum(l_raw, 1e-30)
    is_corner = (tg_raw[:-1] * tg_raw[1:]).sum(1) < 0.5
    if sf is not None:
        sv_sc = np.diff(P_sc, axis=0)
        tg_sc = sv_sc / np.maximum(np.linalg.norm(sv_sc, axis=1, keepdims=True), 1e-30)
        is_corner |= ((tg_sc[:-1] * tg_sc[1:]).sum(1) < 0.5) | _transverse_crease_pins(P, sf)[1:-1]
        J_nodes = _surface_uv_metric(sf, P, Xr)
    else:
        J_nodes = None

    corners = [0] + (np.flatnonzero(is_corner) + 1).tolist() + [len(P) - 1]
    n_spans = len(corners) - 1
    span_ctrls, span_knots, t_offset = [], [], 0.0
    p_cnt = h_cnt = 0

    for si, (ca, cb) in enumerate(zip(corners[:-1], corners[1:])):
        Ps, Ps_sc = P[ca:cb + 1], P_sc[ca:cb + 1]
        Xs = Xr[ca:cb + 1] if Xr is not None else Ps
        M = len(Ps) - 1
        ds3 = np.linalg.norm(np.diff(Xs, axis=0), axis=1)
        if sf is not None:
            ds_raw = np.maximum(ds3, 1e-3 * np.linalg.norm(np.diff(Ps_sc, axis=0), axis=1))
            J_span_nodes = J_nodes[ca:cb + 1]
            J_span = np.maximum(J_span_nodes[:-1], J_span_nodes[1:])
        else:
            ds_raw, J_span_nodes, J_span = ds3, None, None
        ds = np.power(np.maximum(ds_raw, 1e-15), 0.75)
        L_span = max(float(ds.sum()), 1e-9)
        ts = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-12 * L_span))])
        T1 = float(ts[-1])

        if M == 1:
            ctrl = np.vstack([Ps[0] * (1.0 - f) + Ps[1] * f for f in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)])
            ik = np.empty(0)
            p_cnt += 1
        else:
            accepted = None
            ts_q = np.concatenate([0.75 * ts[:-1] + 0.25 * ts[1:], 0.5 * ts[:-1] + 0.5 * ts[1:], 0.25 * ts[:-1] + 0.75 * ts[1:]])
            c_idx = np.tile(np.arange(M), 3)
            n_max = max(4, min(M + 1, int(0.45 * M) + 4, 56))
            n_init = max(4, min(n_max, M // 5 + 4))
            n_cands = (n_init,) if n_init == n_max else (n_init, n_max)
            lams = (1e-5, 3e-7) if sf is not None else (1e-4, 3e-6)
            for n in n_cands:
                ik = _de_boor_knots(ts, n)
                U = np.concatenate([[0.0] * 4, ik, [T1] * 4])
                sp_s, N_s, _ = _local_basis(n, 3, U, ts, False)
                B = np.zeros((M + 1, n))
                B[np.arange(M + 1)[:, None], sp_s[:, None] - 3 + np.arange(4)] = N_s
                D2 = np.zeros((n - 2, n))
                ir = np.arange(n - 2)
                D2[ir, ir], D2[ir, ir + 1], D2[ir, ir + 2] = 1.0, -2.0, 1.0
                Bi, Di = B[1:-1, 1:-1], D2[:, 1:-1]
                rhs_b = Ps_sc[1:-1] - B[1:-1, 0:1] * Ps_sc[0:1] - B[1:-1, -1:] * Ps_sc[-1:]
                rhs_d = -(D2[:, 0:1] * Ps_sc[0:1] + D2[:, -1:] * Ps_sc[-1:])
                BtB, DtD, Btr, Dtr, eye_n = Bi.T @ Bi, Di.T @ Di, Bi.T @ rhs_b, Di.T @ rhs_d, 1e-12 * np.eye(n - 2)
                for lam in lams:
                    ctrl_i_sc = np.linalg.solve(BtB + lam * DtD + eye_n, Btr + lam * Dtr)
                    cand_sc = np.vstack([Ps_sc[0:1], ctrl_i_sc, Ps_sc[-1:]])
                    cand = cand_sc * scale if sf is not None else cand_sc
                    if sf is not None:
                        cand[1:-1] = np.clip(cand[1:-1], sf.lo, sf.hi)
                    if iso == onbrep.X_ISO:
                        cand[:, 0] = Ps[0, 0]
                    elif iso == onbrep.Y_ISO:
                        cand[:, 1] = Ps[0, 1]
                    dcv_r = np.diff(cand, axis=0)
                    lcv_r = np.linalg.norm(dcv_r, axis=1)
                    ok_r = (lcv_r[:-1] > 1e-11) & (lcv_r[1:] > 1e-11)
                    if ok_r.any() and float(((dcv_r[:-1][ok_r] * dcv_r[1:][ok_r]).sum(1) / (lcv_r[:-1][ok_r] * lcv_r[1:][ok_r])).min()) < -0.05:
                        continue
                    if si > 0 and lcv_r[0] > 1e-12 and float(l_raw[ca, 0]) > 1e-12:
                        if float((dcv_r[0] * tg_raw[ca]).sum()) / lcv_r[0] < 0.9063:
                            continue
                    if si + 1 < n_spans and lcv_r[-1] > 1e-12 and float(l_raw[cb - 1, 0]) > 1e-12:
                        if float((dcv_r[-1] * tg_raw[cb - 1]).sum()) / lcv_r[-1] < 0.9063:
                            continue
                    fit_s = B @ cand
                    fit_q = _eval_curve_fast(3, cand, U, ts_q)
                    if max(_local_weighted_chord_dist(fit_s, np.arange(M + 1), Ps, J_span), _local_weighted_chord_dist(fit_q, c_idx, Ps, J_span)) <= tol_geom:
                        # Per-span variation-diminishing verification on evaluated points (zero extra curve eval: sort ts + ts_q!)
                        ord_p = np.empty((4 * M + 1, cand.shape[1]), float)
                        ord_p[0::4] = fit_s
                        ord_p[1::4] = fit_q[:M]
                        ord_p[2::4] = fit_q[M:2 * M]
                        ord_p[3::4] = fit_q[2 * M:]
                        if _poly_hairpins_arr(ord_p, -0.5) == 0:
                            accepted = (cand, ik)
                            break
                if accepted is not None:
                    break
            if accepted is not None:
                ctrl, ik = accepted
                p_cnt += 1
            else:
                ctrl, ik = _adaptive_g1_hermite_span(Ps, ts, tol_geom, J_span_nodes, pin_start_tangent=(si > 0), pin_end_tangent=(si + 1 < n_spans))
                if sf is not None:
                    ctrl[1:-1] = np.clip(ctrl[1:-1], sf.lo, sf.hi)
                if iso == onbrep.X_ISO:
                    ctrl[:, 0] = Ps[0, 0]
                elif iso == onbrep.Y_ISO:
                    ctrl[:, 1] = Ps[0, 1]
                U_sp = np.concatenate([[0.0] * 4, ik, [T1] * 4])
                if _curve_hairpins_arr(3, ctrl, U_sp, -0.5, 4) > 0:
                    tol_ch_u = (tol_geom / np.maximum(np.linalg.norm(J_span, axis=1), 1e-6)) if sf is not None else np.full(M, tol_geom, float)
                    ctrl, ik = _g1_hermite_span_strict(Ps, ts, tol_ch_u, pin_start_tangent=(si > 0), pin_end_tangent=(si + 1 < n_spans))
                    if sf is not None:
                        ctrl[1:-1] = np.clip(ctrl[1:-1], sf.lo, sf.hi)
                    if iso == onbrep.X_ISO:
                        ctrl[:, 0] = Ps[0, 0]
                    elif iso == onbrep.Y_ISO:
                        ctrl[:, 1] = Ps[0, 1]
                h_cnt += 1
        if not span_ctrls:
            span_ctrls.append(ctrl)
            span_knots.extend([0.0] * 4)
        else:
            span_ctrls.append(ctrl[1:])
            span_knots.extend([t_offset] * 3)
        span_knots.extend((ik + t_offset).tolist())
        t_offset += T1

    span_knots.extend([t_offset] * 4)
    all_ctrl = np.vstack(span_ctrls)
    if iso == onbrep.X_ISO:
        all_ctrl[:, 0] = P[0, 0]
    elif iso == onbrep.Y_ISO:
        all_ctrl[:, 1] = P[0, 1]
    U_all = np.array(span_knots, float)
    if _curve_hairpins_arr(3, all_ctrl, U_all, -0.5, 4) > in_hp:
        # Step 1 fallback: adaptive strict G1 Hermite with C0-corner neighbor chords pinned
        span_ctrls, span_knots, t_offset = [], [], 0.0
        p_cnt, h_cnt = 0, n_spans
        for si, (ca, cb) in enumerate(zip(corners[:-1], corners[1:])):
            Ps, Ps_sc = P[ca:cb + 1], P_sc[ca:cb + 1]
            Xs = Xr[ca:cb + 1] if Xr is not None else Ps
            ds3 = np.linalg.norm(np.diff(Xs, axis=0), axis=1)
            ds_raw = np.maximum(ds3, 1e-3 * np.linalg.norm(np.diff(Ps_sc, axis=0), axis=1)) if sf is not None else ds3
            ds = np.power(np.maximum(ds_raw, 1e-15), 0.75)
            L_span = max(float(ds.sum()), 1e-9)
            ts = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-12 * L_span))])
            J_span_nodes = J_nodes[ca:cb + 1] if sf is not None else None
            ctrl, ik = _adaptive_g1_hermite_span(Ps, ts, tol_geom, J_span_nodes, pin_start_tangent=(si > 0), pin_end_tangent=(si + 1 < n_spans), pin_end_chords=True)
            if sf is not None:
                ctrl[1:-1] = np.clip(ctrl[1:-1], sf.lo, sf.hi)
            if not span_ctrls:
                span_ctrls.append(ctrl)
                span_knots.extend([0.0] * 4)
            else:
                span_ctrls.append(ctrl[1:])
                span_knots.extend([t_offset] * 3)
            span_knots.extend((ik + t_offset).tolist())
            t_offset += float(ts[-1])
        span_knots.extend([t_offset] * 4)
        all_ctrl = np.vstack(span_ctrls)
        if iso == onbrep.X_ISO:
            all_ctrl[:, 0] = P[0, 0]
        elif iso == onbrep.Y_ISO:
            all_ctrl[:, 1] = P[0, 1]
        U_all = np.array(span_knots, float)
        # Step 2 fallback (only ~0.1% of curves): un-decimated strict G1 Hermite guarantees <= in_hp
        if _curve_hairpins_arr(3, all_ctrl, U_all, -0.5, 4) > in_hp:
            span_ctrls, span_knots, t_offset = [], [], 0.0
            for si, (ca, cb) in enumerate(zip(corners[:-1], corners[1:])):
                Ps, Ps_sc = P[ca:cb + 1], P_sc[ca:cb + 1]
                Xs = Xr[ca:cb + 1] if Xr is not None else Ps
                M = len(Ps) - 1
                ds3 = np.linalg.norm(np.diff(Xs, axis=0), axis=1)
                ds_raw = np.maximum(ds3, 1e-3 * np.linalg.norm(np.diff(Ps_sc, axis=0), axis=1)) if sf is not None else ds3
                ds = np.power(np.maximum(ds_raw, 1e-15), 0.75)
                L_span = max(float(ds.sum()), 1e-9)
                ts = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-12 * L_span))])
                tol_ch = (tol_geom / np.maximum(np.linalg.norm(np.maximum(J_nodes[ca:cb], J_nodes[ca + 1:cb + 1]), axis=1), 1e-6)) if sf is not None else np.full(M, tol_geom, float)
                ctrl, ik = _g1_hermite_span_strict(Ps, ts, tol_ch, pin_start_tangent=(si > 0), pin_end_tangent=(si + 1 < n_spans))
                if sf is not None:
                    ctrl[1:-1] = np.clip(ctrl[1:-1], sf.lo, sf.hi)
                if not span_ctrls:
                    span_ctrls.append(ctrl)
                    span_knots.extend([0.0] * 4)
                else:
                    span_ctrls.append(ctrl[1:])
                    span_knots.extend([t_offset] * 3)
                span_knots.extend((ik + t_offset).tolist())
                t_offset += float(ts[-1])
            span_knots.extend([t_offset] * 4)
            all_ctrl = np.vstack(span_ctrls)
            if iso == onbrep.X_ISO:
                all_ctrl[:, 0] = P[0, 0]
            elif iso == onbrep.Y_ISO:
                all_ctrl[:, 1] = P[0, 1]
            U_all = np.array(span_knots, float)

    if stats_cnt is not None:
        stats_cnt["pspline_spans"] = stats_cnt.get("pspline_spans", 0) + p_cnt
        stats_cnt["hermite_spans"] = stats_cnt.get("hermite_spans", 0) + h_cnt
    return _encode_nurbs_curve_deg3(all_ctrl, U_all)


def _refine_brep_curves(c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path, Xp, stats, *, mirror_planes_by_obj=None):
    """Solve true surface-surface intersections along all edges, fit degree-3 NURBS curves, and set per-edge tolerances."""
    TOL_MIN = 1e-6
    mp_srf = None
    if mirror_planes_by_obj:
        mp_srf = {}
        for i in range(len(srf_objs)):
            ida = id(srf_objs[i])
            for j in range(i + 1, len(srf_objs)):
                idb = id(srf_objs[j])
                k = (ida, idb) if ida < idb else (idb, ida)
                if k in mirror_planes_by_obj:
                    mp_srf[(i, j)] = mirror_planes_by_obj[k]
    f_of_trim = {ti: fi for fi, (llis, _, _) in enumerate(faces) for li in llis for ti in loops[li][0]}
    vert_max_tol = [TOL_MIN] * len(verts)
    if ENABLE_CONSTRAINED_SMOOTH_FIT:
        fit_call_stats = {
            "num_faces": len(faces),
            "num_edges": len(edges),
            "closed_spurs_removed": 0,
            "clusters_removed": 0,
            "pspline_spans": 0,
            "hermite_spans": 0,
        }
        fit_captured_edges = [] if _CAPTURE_CONSTRAINED_FIT_EDGES else None

    # 1. Exact smooth degree-3 3D curves for SEAM edges (including interior C0 surface crease knots)
    edge_chains = {}
    orig_chains = {}
    for ei, e in enumerate(edges):
        t0, t1 = e[3]
        ttyp = trims[t0][5]
        s0 = faces[f_of_trim[t0]][1]
        sf0 = srf_objs[s0]
        va, vb = e[2]
        Xa, Xb = np.array(verts[va][0], float), np.array(verts[vb][0], float)
        if ttyp == onbrep.SEAM:
            u0 = trim_raw_uv[t0]
            ua, ub = u0[0], u0[-1]
            al = np.linspace(0.0, 1.0, 65)
            extra_al = []
            for ax in (0, 1):
                du_ax = float(ub[ax] - ua[ax])
                if abs(du_ax) <= 1e-12:
                    continue
                for ck in _crease_knots(sf0, ax):
                    f_al = (ck - float(ua[ax])) / du_ax
                    if 1e-9 < f_al < 1.0 - 1e-9:
                        extra_al.append(f_al)
            if extra_al:
                al = np.unique(np.concatenate([al, np.array(extra_al, float)]))
            uvs = (1.0 - al[:, None]) * ua + al[:, None] * ub
            Xs = sf0.eval(uvs[:, 0], uvs[:, 1])
            if np.linalg.norm(Xs[-1] - Xa) + np.linalg.norm(Xs[0] - Xb) < np.linalg.norm(Xs[0] - Xa) + np.linalg.norm(Xs[-1] - Xb):
                Xs = Xs[::-1]
            end_gap = max(float(np.linalg.norm(Xs[0] - Xa)), float(np.linalg.norm(Xs[-1] - Xb)))
            Xs[0], Xs[-1] = Xa, Xb
            if ENABLE_CONSTRAINED_SMOOTH_FIT:
                c3_start = sf0.eval(u0[0:1, 0], u0[0:1, 1])[0]
                want_start = sf0.eval(u0[-1:, 0], u0[-1:, 1])[0] if trims[t0][4] else c3_start
                if np.linalg.norm(Xs[-1] - want_start) + 1e-9 < np.linalg.norm(Xs[0] - want_start):
                    Xs = Xs[::-1]
                p_uv1 = sf0.eval(uvs[1:2, 0], uvs[1:2, 1])[0]
                uvs_s = uvs if np.linalg.norm(Xs[1] - p_uv1) <= np.linalg.norm(Xs[-2] - p_uv1) else uvs[::-1]
                Xs_raw = Xs.copy() if fit_captured_edges is not None else None
                Xs, sp_s, cl_s = _clean_3d_chain_hooks(Xs, _transverse_crease_pins(uvs_s, sf0))
                fit_call_stats["closed_spurs_removed"] += sp_s
                fit_call_stats["clusters_removed"] += cl_s
                b3, dom3, deg3, ctrl3, U3 = _fit_constrained_pspline(Xs, 3, tol_geom=5e-5, stats_cnt=fit_call_stats)
                if fit_captured_edges is not None:
                    fit_captured_edges.append(("seam", Xs_raw, Xs, deg3, ctrl3, U3))
            else:
                b3, dom3, deg3, ctrl3, U3 = _fit_nurbs_curve(Xs, 3, tol_s=1e-5, tol_m=5e-5)
                # Ensure c3 orientation still matches trims[t0][4] (rev3): if rev3 is False, c3 runs in same direction as t0
                c3_start = sf0.eval(u0[0:1, 0], u0[0:1, 1])[0]
                want_start = sf0.eval(u0[-1:, 0], u0[-1:, 1])[0] if trims[t0][4] else c3_start
                if np.linalg.norm(Xs[-1] - want_start) + 1e-9 < np.linalg.norm(Xs[0] - want_start):
                    Xs = Xs[::-1]
                    b3, dom3, deg3, ctrl3, U3 = _fit_nurbs_curve(Xs, 3, tol_s=1e-5, tol_m=5e-5)
            c3[e[0]] = b3
            e[1] = dom3
            _, _, sdeg, sctrl, sU = _make_poly_curve(np.vstack([ua, ub]), 2)
            dev_h, _ = _edge_curve_dev(sf0, (sdeg, sctrl, sU), (deg3, ctrl3, U3))
            tol_e = max(dev_h, end_gap, TOL_MIN)
            e[4] = tol_e
            vert_max_tol[va] = max(vert_max_tol[va], end_gap, TOL_MIN)
            vert_max_tol[vb] = max(vert_max_tol[vb], end_gap, TOL_MIN)
            continue
        if ttyp != onbrep.MATED:
            continue

        s1 = faces[f_of_trim[t1]][1]
        sf1 = srf_objs[s1]
        iso0, iso1 = trims[t0][6], trims[t1][6]
        u0 = trim_raw_uv[t0].copy()
        u1 = trim_raw_uv[t1].copy()
        if trims[t0][4]:
            u0 = u0[::-1]
        if trims[t1][4]:
            u1 = u1[::-1]
        ch = Xp[list(edge_path[ei])].copy()
        # Verify orientation matches ch endpoints even on closed/symmetric paths
        if len(ch) >= 2 and np.linalg.norm(ch[0] - ch[-1]) > 1e-9:
            p0s, p0e = sf0.eval(u0[[0, -1], 0], u0[[0, -1], 1])
            if np.linalg.norm(p0e - ch[0]) + 1e-9 < np.linalg.norm(p0s - ch[0]):
                u0 = u0[::-1]
            p1s, p1e = sf1.eval(u1[[0, -1], 0], u1[[0, -1], 1])
            if np.linalg.norm(p1e - ch[0]) + 1e-9 < np.linalg.norm(p1s - ch[0]):
                u1 = u1[::-1]
        orig_chains[ei] = (u0.copy(), u1.copy(), ch.copy())

        # Insert exact C0 crease-knot crossings on non-boundary trims
        for which, sf, iso_w in ((0, sf0, iso0), (1, sf1, iso1)):
            if iso_w in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO):
                continue
            for ax in (0, 1):
                for ck in _crease_knots(sf, ax):
                    u_arr = u0 if which == 0 else u1
                    cross = np.flatnonzero((u_arr[:-1, ax] - ck) * (u_arr[1:, ax] - ck) < -1e-18)
                    if not len(cross):
                        continue
                    nu0, nu1, nch = [u0[0]], [u1[0]], [ch[0]]
                    cross_set = set(cross.tolist())
                    for k in range(len(ch) - 1):
                        if k in cross_set:
                            va_u, vb_u = u_arr[k, ax], u_arr[k + 1, ax]
                            al = (ck - va_u) / (vb_u - va_u)
                            sd0 = (1 - al) * u0[k] + al * u0[k + 1]
                            sd1 = (1 - al) * u1[k] + al * u1[k + 1]
                            if which == 0:
                                u1s, u0s = _solve_locked_crease_single(sf1, sf0, ax, ck, sd1, sd0)
                            else:
                                u0s, u1s = _solve_locked_crease_single(sf0, sf1, ax, ck, sd0, sd1)
                            p0s = sf0.eval(u0s[None, 0], u0s[None, 1])[0]
                            p1s = sf1.eval(u1s[None, 0], u1s[None, 1])[0]
                            nu0.append(u0s)
                            nu1.append(u1s)
                            nch.append(0.5 * (p0s + p1s))
                        nu0.append(u0[k + 1])
                        nu1.append(u1[k + 1])
                        nch.append(ch[k + 1])
                    u0, u1, ch = np.array(nu0), np.array(nu1), np.array(nch)
        edge_chains[ei] = [u0, u1, ch, s0, s1, iso0, iso1]

    # 2. Vectorized interior-node SSI + projection averaging across all mated edges
    if ENABLE_MONOTONE_SSI:
        MAX_SUBDIV_DEPTH = 8

        def _elevate_piecewise_linear_deg3(Ps, ts_loc):
            sp_c, sp_k = [], []
            for j in range(len(Ps) - 1):
                pa, pb = Ps[j], Ps[j + 1]
                c4 = np.vstack([pa, (2.0 * pa + pb) / 3.0, (pa + 2.0 * pb) / 3.0, pb])
                if j == 0:
                    sp_c.append(c4)
                else:
                    sp_c.append(c4[1:])
                    sp_k.extend([float(ts_loc[j])] * 3)
            return np.vstack(sp_c), np.array(sp_k, float)

        def _fit_nurbs_curve_per_seg(pts, dim, tol_s=3e-5, tol_m=2.0e-4, sf=None, X_ref=None, iso=0):
            """Per-segment degree-3 NURBS fitter: never aborts the whole chain to a degree-1 polyline."""
            pts = np.asarray(pts, float)
            if iso in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO):
                return _make_poly_curve(pts[[0, -1]] if len(pts) >= 2 else pts, dim)
            if sf is not None and len(pts) > 2:
                keep2 = np.ones(len(pts), bool)
                keep2[1:-1] = np.abs(np.diff(pts, axis=0))[:-1].max(axis=1) > 1e-13 * sf.range.max()
                pts = pts[keep2]
                if X_ref is not None:
                    X_ref = X_ref[keep2]
            if len(pts) <= 1:
                p2 = np.vstack([pts, pts]) if len(pts) == 1 else np.zeros((2, dim))
                return _make_poly_curve(p2, dim)

            ref_arr = pts if X_ref is None else X_ref
            total = float(np.linalg.norm(np.diff(ref_arr, axis=0), axis=1).sum())
            if total <= 1e-11 or len(pts) == 2:
                pa, pb = pts[0], pts[-1]
                T1 = max(total, float(np.linalg.norm(pb - pa)), 1e-9)
                ctrl = np.vstack([pa, (2.0 * pa + pb) / 3.0, (pa + 2.0 * pb) / 3.0, pb])
                if iso == onbrep.X_ISO:
                    ctrl[:, 0] = pa[0]
                elif iso == onbrep.Y_ISO:
                    ctrl[:, 1] = pa[1]
                U_all = np.array([0.0] * 4 + [T1] * 4, float)
                nc = rhino3dm.NurbsCurve(dim, False, 4, 4)
                for i, x in enumerate(ctrl):
                    nc.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
                for i, kv in enumerate(U_all[1:-1]):
                    nc.Knots[i] = float(kv)
                if nc.IsValid:
                    return onbrep.blob(nc), (0.0, T1), 3, ctrl, U_all
                return _make_poly_curve(pts[[0, -1]], dim)

            keep = [0]
            for i in range(1, len(pts) - 1):
                if np.linalg.norm(ref_arr[i] - ref_arr[keep[-1]]) > 1e-6 * total:
                    keep.append(i)
            if len(keep) > 1 and np.linalg.norm(ref_arr[-1] - ref_arr[keep[-1]]) <= 1e-6 * total:
                keep.pop()
            keep.append(len(pts) - 1)
            P = pts[keep]
            Xr = X_ref[keep] if X_ref is not None else None
            if len(P) == 2:
                return _fit_nurbs_curve_per_seg(P, dim, tol_s=tol_s, tol_m=tol_m, sf=sf, X_ref=Xr, iso=iso)

            seg_v = np.diff(P, axis=0)
            if sf is not None:
                seg_v = seg_v / np.maximum(sf.range, 1e-12)
            seg_l = np.linalg.norm(seg_v, axis=1, keepdims=True)
            tang = seg_v / np.maximum(seg_l, 1e-30)
            dots = (tang[:-1] * tang[1:]).sum(1)
            corners = [0] + (np.flatnonzero(dots < 0.97) + 1).tolist() + [len(P) - 1]

            span_ctrls, span_knots = [], []
            t_offset = 0.0
            for ca, cb in zip(corners[:-1], corners[1:]):
                Ps = P[ca:cb + 1]
                Xs = Xr[ca:cb + 1] if Xr is not None else None
                M = len(Ps) - 1
                ds = np.linalg.norm(np.diff(Ps / np.maximum(sf.range, 1e-12) if sf is not None else Ps, axis=0), axis=1)
                L_span = max(float(ds.sum()), 1e-9)
                ts = np.concatenate([[0.0], np.cumsum(np.maximum(ds, 1e-9 * L_span))])
                T1 = float(ts[-1])

                if M == 1:
                    ctrl = np.vstack([Ps[0] * (1.0 - f) + Ps[1] * f for f in (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)])
                    ik = np.empty(0)
                elif M == 2:
                    ctrl = np.vstack([Ps[0], (2.0 * Ps[1] + Ps[0]) / 3.0, (2.0 * Ps[1] + Ps[2]) / 3.0, Ps[2]])
                    u_m = ts[1] / T1
                    b0, b1, b2, b3 = (1.0 - u_m) ** 3, 3.0 * u_m * (1.0 - u_m) ** 2, 3.0 * u_m ** 2 * (1.0 - u_m), u_m ** 3
                    rem = Ps[1] - (b0 * ctrl[0] + b1 * ctrl[1] + b2 * ctrl[2] + b3 * ctrl[3])
                    den = b1 ** 2 + b2 ** 2 + 1e-30
                    ctrl[1] += rem * (b1 / den)
                    ctrl[2] += rem * (b2 / den)
                    if sf is not None:
                        ctrl[1:3] = np.clip(ctrl[1:3], sf.lo, sf.hi)
                    U_q = np.array([0.0] * 4 + [T1] * 4)
                    fit_m = _eval_curve_fast(3, ctrl, U_q, 0.5 * (ts[:-1] + ts[1:]))
                    Xm = sf.eval(0.5 * (Ps[:-1, 0] + Ps[1:, 0]), 0.5 * (Ps[:-1, 1] + Ps[1:, 1])) if sf is not None else 0.5 * (Ps[:-1] + Ps[1:])
                    em = float(np.linalg.norm((sf.eval(fit_m[:, 0], fit_m[:, 1]) if sf is not None else fit_m) - Xm, axis=1).max())
                    if em <= tol_m:
                        ik = np.empty(0)
                    else:
                        ctrl, ik = _elevate_piecewise_linear_deg3(Ps, ts)
                else:
                    n_max = max(4, min(M, int(0.75 * M) + 2))
                    n_cands = []
                    n_cur = max(4, min(n_max, M // 5 + 4))
                    while True:
                        n_cands.append(n_cur)
                        if n_cur >= n_max:
                            break
                        n_cur = min(n_max, max(n_cur + 2, int(n_cur * 1.6)))
                    if M + 1 not in n_cands:
                        n_cands.append(M + 1)
                    ts_m = 0.5 * (ts[:-1] + ts[1:])
                    Xm = sf.eval(0.5 * (Ps[:-1, 0] + Ps[1:, 0]), 0.5 * (Ps[:-1, 1] + Ps[1:, 1])) if sf is not None else 0.5 * (Ps[:-1] + Ps[1:])
                    best_fit = None
                    fitted = False
                    for n in n_cands:
                        if n == 4:
                            ik_c = np.empty(0)
                        elif n == M + 1 and M >= 4:
                            ik_c = ts[2:M - 1].copy()
                        else:
                            ik_c = np.interp(np.linspace(0, M, n - 2)[1:-1], np.arange(M + 1), ts)
                        U_c = np.concatenate([[0.0] * 4, ik_c, [T1] * 4])
                        sp_s, N_s, _ = _local_basis(n, 3, U_c, ts, False)
                        B = np.zeros((M + 1, n))
                        B[np.arange(M + 1)[:, None], sp_s[:, None] - 3 + np.arange(4)] = N_s
                        rhs = Ps[1:-1] - B[1:-1, 0:1] * Ps[0:1] - B[1:-1, -1:] * Ps[-1:]
                        ctrl_i, _, _, _ = np.linalg.lstsq(B[1:-1, 1:-1], rhs, rcond=1e-10)
                        ctrl_c = np.vstack([Ps[0:1], ctrl_i, Ps[-1:]])
                        if sf is not None:
                            ctrl_c[1:-1] = np.clip(ctrl_c[1:-1], sf.lo, sf.hi)
                        if iso == onbrep.X_ISO:
                            ctrl_c[:, 0] = Ps[0, 0]
                        elif iso == onbrep.Y_ISO:
                            ctrl_c[:, 1] = Ps[0, 1]
                        fit_s = B @ ctrl_c
                        fit_m = _eval_curve_fast(3, ctrl_c, U_c, ts_m)
                        if sf is not None and Xs is not None:
                            err_s = float(np.linalg.norm(sf.eval(fit_s[:, 0], fit_s[:, 1]) - Xs, axis=1).max())
                            err_m = float(np.linalg.norm(sf.eval(fit_m[:, 0], fit_m[:, 1]) - Xm, axis=1).max())
                        else:
                            err_s = float(np.linalg.norm(fit_s - Ps, axis=1).max())
                            err_m = float(np.linalg.norm(fit_m - Xm, axis=1).max())
                        worst_e = max(err_s, err_m)
                        if best_fit is None or worst_e < best_fit[0]:
                            best_fit = (worst_e, ctrl_c, ik_c)
                        if err_s <= tol_s and err_m <= tol_m:
                            ctrl, ik = ctrl_c, ik_c
                            fitted = True
                            break
                    if not fitted:
                        if best_fit is not None and best_fit[0] <= 4.5e-4:
                            _, ctrl, ik = best_fit
                        else:
                            ctrl, ik = _elevate_piecewise_linear_deg3(Ps, ts)

                if not span_ctrls:
                    span_ctrls.append(ctrl)
                    span_knots.extend([0.0] * 4)
                else:
                    span_ctrls.append(ctrl[1:])
                    span_knots.extend([t_offset] * 3)
                span_knots.extend((ik + t_offset).tolist())
                t_offset += T1

            span_knots.extend([t_offset] * 4)
            all_ctrl = np.vstack(span_ctrls)
            if iso == onbrep.X_ISO:
                all_ctrl[:, 0] = P[0, 0]
            elif iso == onbrep.Y_ISO:
                all_ctrl[:, 1] = P[0, 1]
            U_all = np.array(span_knots, float)
            nc = rhino3dm.NurbsCurve(dim, False, 4, len(all_ctrl))
            for i, x in enumerate(all_ctrl):
                nc.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
            for i, kv in enumerate(U_all[1:-1]):
                nc.Knots[i] = float(kv)
            if nc.IsValid:
                return onbrep.blob(nc), (0.0, float(t_offset)), 3, all_ctrl, U_all
            # Per-segment elevated fallback across full P if Rhino rejected knot spacing
            ds_all = np.linalg.norm(np.diff(P, axis=0), axis=1)
            ts_all = np.concatenate([[0.0], np.cumsum(np.maximum(ds_all, 1e-9))])
            c_el, ik_el = _elevate_piecewise_linear_deg3(P, ts_all)
            U_el = np.concatenate([[0.0] * 4, ik_el, [float(ts_all[-1])] * 4])
            nc2 = rhino3dm.NurbsCurve(dim, False, 4, len(c_el))
            for i, x in enumerate(c_el):
                nc2.Points[i] = rhino3dm.Point4d(float(x[0]), float(x[1]), float(x[2]) if dim == 3 else 0.0, 1.0)
            for i, kv in enumerate(U_el[1:-1]):
                nc2.Knots[i] = float(kv)
            return onbrep.blob(nc2), (0.0, float(ts_all[-1])), 3, c_el, U_el

        def _uv_no_razor_spike(um, ua, ub, sfx):
            rng = np.maximum(sfx.range, 1e-12)
            d1 = (um - ua) / rng
            d2 = (ub - um) / rng
            l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
            if min(l1, l2) <= 1e-12:
                return True
            return float((d1 * d2).sum()) / (l1 * l2) > -0.985

        def _check_node_monotone_3d(xm, xa, xb, u0m, u0a, u0b, ou0m, ou0a, ou0b, sf0_, u1m, u1a, u1b, ou1m, ou1a, ou1b, sf1_):
            dab = xb - xa
            lab2 = float((dab * dab).sum())
            if lab2 > 1e-16:
                al3 = float(((xm - xa) * dab).sum()) / lab2
                if not (0.02 < al3 < 0.98):
                    return False
                v1, v2 = xm - xa, xb - xm
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if min(n1, n2) <= 1e-12 or float((v1 * v2).sum()) / (n1 * n2) <= -0.5:
                    return False
            if not _uv_no_razor_spike(u0m, u0a, u0b, sf0_):
                if _uv_no_razor_spike(ou0m, ou0a, ou0b, sf0_):
                    return False
            if not _uv_no_razor_spike(u1m, u1a, u1b, sf1_):
                if _uv_no_razor_spike(ou1m, ou1a, ou1b, sf1_):
                    return False
            return True

        # Deduplicate micro-clustered interior mesh vertices (< 5e-5 mm) that starve l_adj without changing crease or endpoint nodes
        for ei in list(edge_chains.keys()):
            u0, u1, ch, s0, s1, iso0, iso1 = edge_chains[ei]
            if len(ch) <= 3:
                continue
            sf0, sf1 = srf_objs[s0], srf_objs[s1]
            on_c = np.zeros(len(ch), bool)
            for ax in (0, 1):
                for ck in _crease_knots(sf0, ax):
                    on_c |= np.abs(u0[:, ax] - ck) < 1e-9
                for ck in _crease_knots(sf1, ax):
                    on_c |= np.abs(u1[:, ax] - ck) < 1e-9
            keep_idx = [0]
            for i in range(1, len(ch) - 1):
                if on_c[i] or (
                    float(np.linalg.norm(ch[i] - ch[keep_idx[-1]])) >= 5e-5
                    and float(np.linalg.norm(ch[-1] - ch[i])) >= 5e-5
                ):
                    keep_idx.append(i)
            keep_idx.append(len(ch) - 1)
            if len(keep_idx) < len(ch):
                edge_chains[ei] = [u0[keep_idx], u1[keep_idx], ch[keep_idx], s0, s1, iso0, iso1]

        # Pass 2A: Primary interior-node SSI with 0.35 * min(L_prev, L_next) drift cap
        v_s0, v_s1, v_u0, v_u1, v_Xc, v_tau, v_md, v_td, v_lspan, v_ginit, v_lo0, v_hi0, v_lo1, v_hi1, v_ref = ([] for _ in range(15))
        for ei, (u0, u1, ch, s0, s1, iso0, iso1) in edge_chains.items():
            if len(ch) <= 2:
                continue
            sf0, sf1 = srf_objs[s0], srf_objs[s1]
            P0_i = sf0.eval(u0[:, 0], u0[:, 1])
            P1_i = sf1.eval(u1[:, 0], u1[:, 1])
            g_init_arr = np.maximum(
                np.linalg.norm(P0_i - P1_i, axis=1),
                0.5 * (np.linalg.norm(P0_i - ch, axis=1) + np.linalg.norm(P1_i - ch, axis=1)),
            )
            on_c = np.zeros(len(ch), bool)
            for ax in (0, 1):
                for ck in _crease_knots(sf0, ax):
                    on_c |= np.abs(u0[:, ax] - ck) < 1e-9
                for ck in _crease_knots(sf1, ax):
                    on_c |= np.abs(u1[:, ax] - ck) < 1e-9
            for i in range(1, len(ch) - 1):
                if on_c[i]:
                    continue
                tv = ch[i + 1] - ch[i - 1]
                tn = float(np.linalg.norm(tv))
                if tn <= 1e-12:
                    continue
                l0, h0 = _subpatch_bounds(sf0, u0[i], u0[i], iso0)
                l1, h1 = _subpatch_bounds(sf1, u1[i], u1[i], iso1)
                l_adj = min(float(np.linalg.norm(ch[i] - ch[i - 1])), float(np.linalg.norm(ch[i + 1] - ch[i])))
                v_s0.append(s0)
                v_s1.append(s1)
                v_u0.append(u0[i])
                v_u1.append(u1[i])
                v_Xc.append(ch[i])
                v_tau.append(tv / tn)
                v_md.append(0.35 * l_adj)
                v_td.append(0.10 * l_adj)
                v_lspan.append(0.5 * tn)
                v_ginit.append(float(g_init_arr[i]))
                v_lo0.append(l0)
                v_hi0.append(h0)
                v_lo1.append(l1)
                v_hi1.append(h1)
                v_ref.append((ei, i))
        if v_s0:
            v_s0_a, v_s1_a = np.array(v_s0), np.array(v_s1)
            v_u0_a, v_u1_a, v_Xc_a, v_tau_a = np.array(v_u0), np.array(v_u1), np.array(v_Xc), np.array(v_tau)
            v_lo0_a, v_hi0_a, v_lo1_a, v_hi1_a = np.array(v_lo0), np.array(v_hi0), np.array(v_lo1), np.array(v_hi1)
            ru0, ru1, rM, rgap = _solve_ssi_grouped(
                srf_objs, v_s0_a, v_s1_a, v_u0_a, v_u1_a,
                v_Xc_a, v_tau_a, np.array(v_md),
                v_lo0_a, v_hi0_a, v_lo1_a, v_hi1_a,
                max_tan_drift=np.array(v_td),
                mirror_planes=mp_srf,
            )
            # Pass 2B: Normal-plane-locked retry where 0.35*l_adj clipped normal facet pull and left gap > 1e-4 mm
            retry_k = np.flatnonzero(rgap > 1e-4)
            if len(retry_k):
                lspan_r = np.array(v_lspan)[retry_k]
                ginit_r = np.array(v_ginit)[retry_k]
                md_r = np.maximum(np.minimum(0.50 * lspan_r, 0.05), np.minimum(3.0 * ginit_r + 2e-3, 0.05))
                td_r = np.minimum(0.05 * np.array(v_md)[retry_k] / 0.35, 1e-4)
                ru0_r, ru1_r, rM_r, rgap_r = _solve_ssi_grouped(
                    srf_objs, v_s0_a[retry_k], v_s1_a[retry_k], v_u0_a[retry_k], v_u1_a[retry_k],
                    v_Xc_a[retry_k], v_tau_a[retry_k], md_r,
                    v_lo0_a[retry_k], v_hi0_a[retry_k], v_lo1_a[retry_k], v_hi1_a[retry_k],
                    max_tan_drift=td_r,
                    mirror_planes=mp_srf,
                )
                imp_r = rgap_r < rgap[retry_k]
                acc_k = retry_k[imp_r]
                ru0[acc_k] = ru0_r[imp_r]
                ru1[acc_k] = ru1_r[imp_r]
                rM[acc_k] = rM_r[imp_r]
                rgap[acc_k] = rgap_r[imp_r]

            upd_by_ei = collections.defaultdict(dict)
            for k, (ei, i) in enumerate(v_ref):
                upd_by_ei[ei][i] = (ru0[k], ru1[k], rM[k])
            for ei, imap in upd_by_ei.items():
                u0_orig, u1_orig, ch_orig, s0, s1, iso0, iso1 = edge_chains[ei]
                sf0, sf1 = srf_objs[s0], srf_objs[s1]
                cu0, cu1, cch = u0_orig.copy(), u1_orig.copy(), ch_orig.copy()
                for i, (a0, a1, aM) in imap.items():
                    cu0[i], cu1[i], cch[i] = a0, a1, aM
                for i in sorted(imap):
                    if not _check_node_monotone_3d(
                        cch[i], cch[i - 1], cch[i + 1],
                        cu0[i], cu0[i - 1], cu0[i + 1], u0_orig[i], u0_orig[i - 1], u0_orig[i + 1], sf0,
                        cu1[i], cu1[i - 1], cu1[i + 1], u1_orig[i], u1_orig[i - 1], u1_orig[i + 1], sf1,
                    ):
                        # Normal-plane projection at monotone chord midpoint (never unprojected linear UV)
                        dab_c = cch[i + 1] - cch[i - 1]
                        lc = float(np.linalg.norm(dab_c))
                        tau_c = (dab_c / lc) if lc > 1e-12 else np.array([1.0, 0.0, 0.0])
                        xm_c = 0.5 * (cch[i - 1] + cch[i + 1])
                        u0_seed = 0.5 * (cu0[i - 1] + cu0[i + 1])
                        u1_seed = 0.5 * (cu1[i - 1] + cu1[i + 1])
                        l0, h0 = _subpatch_bounds(sf0, cu0[i - 1], cu0[i + 1], iso0)
                        l1, h1 = _subpatch_bounds(sf1, cu1[i - 1], cu1[i + 1], iso1)
                        pu0, pu1, pM, _ = _solve_ssi_grouped(
                            srf_objs, np.array([s0]), np.array([s1]),
                            u0_seed[None, :], u1_seed[None, :],
                            xm_c[None, :], tau_c[None, :], np.array([max(0.5 * lc, 0.02)]),
                            l0[None, :], h0[None, :], l1[None, :], h1[None, :],
                            max_tan_drift=np.array([1e-6]),
                            mirror_planes=mp_srf,
                        )
                        cu0[i], cu1[i], cch[i] = pu0[0], pu1[0], pM[0]
                edge_chains[ei][0] = cu0
                edge_chains[ei][1] = cu1
                edge_chains[ei][2] = cch

        # 3. Adaptive segment subdivision with retry up to MAX_SUBDIV_DEPTH = 8 (guaranteeing segment dff <= 0.001 mm)
        def _measure_all_segments():
            b_s0, b_s1, b_ua0, b_ub0, b_ua1, b_ub1, b_Xa, b_Xb, b_L, b_uvspan, b_depth, b_meta = ([] for _ in range(12))
            for ei, (u0, u1, ch, s0, s1, _, _) in edge_chains.items():
                m_seg = len(ch) - 1
                if m_seg <= 0:
                    continue
                b_s0.append(np.full(m_seg, s0, int))
                b_s1.append(np.full(m_seg, s1, int))
                b_ua0.append(u0[:-1])
                b_ub0.append(u0[1:])
                b_ua1.append(u1[:-1])
                b_ub1.append(u1[1:])
                b_Xa.append(ch[:-1])
                b_Xb.append(ch[1:])
                b_L.append(np.linalg.norm(ch[1:] - ch[:-1], axis=1))
                b_uvspan.append(np.maximum(np.linalg.norm(u0[1:] - u0[:-1], axis=1), np.linalg.norm(u1[1:] - u1[:-1], axis=1)))
                b_depth.append(seg_depths[ei])
                b_meta.extend((ei, k) for k in range(m_seg))
            if not b_s0:
                return None
            S0 = np.concatenate(b_s0)
            S1 = np.concatenate(b_s1)
            UA0, UB0 = np.vstack(b_ua0), np.vstack(b_ub0)
            UA1, UB1 = np.vstack(b_ua1), np.vstack(b_ub1)
            XA, XB = np.vstack(b_Xa), np.vstack(b_Xb)
            L_a = np.concatenate(b_L)
            UV_a = np.concatenate(b_uvspan)
            D_a = np.concatenate(b_depth)
            P0_a = _eval_grouped(srf_objs, S0, UA0)
            P0_b = _eval_grouped(srf_objs, S0, UB0)
            P1_a = _eval_grouped(srf_objs, S1, UA1)
            P1_b = _eval_grouped(srf_objs, S1, UB1)
            da = P0_a - P1_a
            db = P0_b - P1_b
            dff_max = np.zeros(len(S0), float)
            bow_max = np.zeros(len(S0), float)
            lin_mid_gap = np.zeros(len(S0), float)
            P0_mid_save = None
            P1_mid_save = None
            for tf in (0.25, 0.50, 0.75):
                P0_t = _eval_grouped(srf_objs, S0, (1.0 - tf) * UA0 + tf * UB0)
                P1_t = _eval_grouped(srf_objs, S1, (1.0 - tf) * UA1 + tf * UB1)
                ramp_t = (1.0 - tf) * da + tf * db
                dff_t = np.linalg.norm((P0_t - P1_t) - ramp_t, axis=1)
                c0_t = (1.0 - tf) * P0_a + tf * P0_b
                c1_t = (1.0 - tf) * P1_a + tf * P1_b
                bow_t = np.maximum(np.linalg.norm(P0_t - c0_t, axis=1), np.linalg.norm(P1_t - c1_t, axis=1))
                dff_max = np.maximum(dff_max, dff_t)
                bow_max = np.maximum(bow_max, bow_t)
                if tf == 0.50:
                    lin_mid_gap = np.linalg.norm(P0_t - P1_t, axis=1)
                    P0_mid_save, P1_mid_save = P0_t, P1_t
            return S0, S1, UA0, UB0, UA1, UB1, XA, XB, L_a, UV_a, D_a, b_meta, dff_max, bow_max, lin_mid_gap, P0_mid_save, P1_mid_save

        seg_depths = {ei: np.zeros(max(len(v[2]) - 1, 0), int) for ei, v in edge_chains.items()}
        n_subdivided = 0
        max_depth_hit = 0
        for _ in range(MAX_SUBDIV_DEPTH):
            meas = _measure_all_segments()
            if meas is None:
                break
            S0_arr, S1_arr, UA0, UB0, UA1, UB1, XA, XB, L_arr, UV_arr, D_arr, b_meta, dff_seg, bow_seg, lin_gaps, P0m, P1m = meas
            need = np.flatnonzero(
                (D_arr < MAX_SUBDIV_DEPTH)
                & (UV_arr > 1e-10)
                & (
                    (dff_seg > 4e-4)
                    | ((bow_seg > 4e-4) & (L_arr > 1e-5))
                    | ((D_arr < 6) & (L_arr > 4e-5) & ((lin_gaps > 1e-4) | (bow_seg > 1e-4)))
                )
            )
            if not len(need):
                break
            q_s0, q_s1 = S0_arr[need], S1_arr[need]
            q_u0 = 0.5 * (UA0[need] + UB0[need])
            q_u1 = 0.5 * (UA1[need] + UB1[need])
            q_Xc = 0.5 * (XA[need] + XB[need])
            q_tau, q_md, q_td, q_lo0, q_hi0, q_lo1, q_hi1 = [], [], [], [], [], [], []
            for idx in need:
                ei, k = b_meta[idx]
                u0, u1, ch, s0, s1, iso0, iso1 = edge_chains[ei]
                tv = ch[k + 1] - ch[k]
                tn = float(np.linalg.norm(tv))
                l_half = 0.5 * float(L_arr[idx])
                q_tau.append(tv / tn if tn > 1e-12 else np.array([1.0, 0.0, 0.0]))
                # Primary drift cap: 0.35 * min(L_prev, L_next) = 0.35 * l_half
                q_md.append(0.35 * l_half)
                q_td.append(0.10 * l_half)
                l0, h0 = _subpatch_bounds(srf_objs[s0], u0[k], u0[k + 1], iso0)
                l1, h1 = _subpatch_bounds(srf_objs[s1], u1[k], u1[k + 1], iso1)
                q_lo0.append(l0)
                q_hi0.append(h0)
                q_lo1.append(l1)
                q_hi1.append(h1)
            q_tau_a = np.array(q_tau)
            q_lo0_a, q_hi0_a = np.array(q_lo0), np.array(q_hi0)
            q_lo1_a, q_hi1_a = np.array(q_lo1), np.array(q_hi1)
            su0, su1, sM, sgap = _solve_ssi_grouped(
                srf_objs, q_s0, q_s1, q_u0, q_u1, q_Xc, q_tau_a, np.array(q_md),
                q_lo0_a, q_hi0_a, q_lo1_a, q_hi1_a,
                max_tan_drift=np.array(q_td),
                mirror_planes=mp_srf,
            )

            by_ei = collections.defaultdict(dict)
            rej_local = []
            for j, idx in enumerate(need):
                ei, k = b_meta[idx]
                u0, u1, ch, s0, s1, _, _ = edge_chains[ei]
                a0, a1, aM = su0[j], su1[j], sM[j]
                ok_prim = float(sgap[j]) <= max(0.75 * float(lin_gaps[idx]), 1e-4)
                if ok_prim and float(L_arr[idx]) > 1e-5:
                    dch = ch[k + 1] - ch[k]
                    l2 = float((dch * dch).sum())
                    al3 = float(((aM - ch[k]) * dch).sum()) / max(l2, 1e-30)
                    if not (0.03 < al3 < 0.97) or float(((aM - ch[k]) * (ch[k + 1] - aM)).sum()) <= 0.0:
                        ok_prim = False
                if ok_prim:
                    if not (_uv_no_razor_spike(a0, u0[k], u0[k + 1], srf_objs[s0]) and _uv_no_razor_spike(a1, u1[k], u1[k + 1], srf_objs[s1])):
                        ok_prim = False
                if ok_prim:
                    by_ei[ei][k] = (a0, a1, aM)
                else:
                    rej_local.append(j)

            # Retry rejected midpoints: subdivide segment at exact chord-normal plane (zero tangential drift) so child segments retry at depth + 1
            if rej_local:
                rj = np.array(rej_local, int)
                r_idx = need[rj]
                md_ret = np.maximum(
                    np.minimum(0.75 * L_arr[r_idx], 0.05),
                    np.minimum(3.0 * np.maximum(dff_seg[r_idx], bow_seg[r_idx]) + 2e-3, 0.12),
                )
                td_ret = np.minimum(0.02 * L_arr[r_idx], 1e-5) + 1e-8
                ru0_s, ru1_s, rM_s, rgap_s = _solve_ssi_grouped(
                    srf_objs, q_s0[rj], q_s1[rj], q_u0[rj], q_u1[rj], q_Xc[rj], q_tau_a[rj], md_ret,
                    q_lo0_a[rj], q_hi0_a[rj], q_lo1_a[rj], q_hi1_a[rj],
                    max_tan_drift=td_ret,
                    mirror_planes=mp_srf,
                )
                for jj, j in enumerate(rej_local):
                    idx = int(need[j])
                    ei, k = b_meta[idx]
                    u0, u1, ch, s0, s1, _, _ = edge_chains[ei]
                    a0, a1, aM = ru0_s[jj], ru1_s[jj], rM_s[jj]
                    if (
                        float(rgap_s[jj]) <= float(lin_gaps[idx]) + 1e-5
                        and _uv_no_razor_spike(a0, u0[k], u0[k + 1], srf_objs[s0])
                        and _uv_no_razor_spike(a1, u1[k], u1[k + 1], srf_objs[s1])
                    ):
                        by_ei[ei][k] = (a0, a1, aM)
                    else:
                        # Normal-plane alternating projection split so child half-spans retry SSI at depth + 1
                        M_uv = P0m[idx] if np.linalg.norm(P0m[idx] - q_Xc[j]) <= np.linalg.norm(P1m[idx] - q_Xc[j]) else P1m[idx]
                        pu0, pu1 = q_u0[j:j + 1].copy(), q_u1[j:j + 1].copy()
                        for _ in range(3):
                            dM_uv = M_uv - q_Xc[j]
                            M_np = M_uv - float((dM_uv * q_tau_a[j]).sum()) * q_tau_a[j]
                            pu0 = _project_grouped([srf_objs[s0]], np.zeros(1, int), M_np[None, :], pu0, q_lo0_a[j:j + 1], q_hi0_a[j:j + 1], rounds=8)
                            pu1 = _project_grouped([srf_objs[s1]], np.zeros(1, int), M_np[None, :], pu1, q_lo1_a[j:j + 1], q_hi1_a[j:j + 1], rounds=8)
                            M_uv = 0.5 * (srf_objs[s0].eval(pu0[:, 0], pu0[:, 1])[0] + srf_objs[s1].eval(pu1[:, 0], pu1[:, 1])[0])
                        by_ei[ei][k] = (pu0[0], pu1[0], M_uv)

            if not by_ei:
                break
            for ei, ins in by_ei.items():
                u0, u1, ch, s0, s1, iso0, iso1 = edge_chains[ei]
                old_d = seg_depths[ei]
                nu0, nu1, nch, ndep = [u0[0]], [u1[0]], [ch[0]], []
                for k in range(len(ch) - 1):
                    d_cur = int(old_d[k])
                    if k in ins:
                        a0, a1, aM = ins[k]
                        nu0.append(a0)
                        nu1.append(a1)
                        nch.append(aM)
                        ndep.append(d_cur + 1)
                        ndep.append(d_cur + 1)
                        n_subdivided += 1
                        if d_cur + 1 > max_depth_hit:
                            max_depth_hit = d_cur + 1
                    else:
                        ndep.append(d_cur)
                    nu0.append(u0[k + 1])
                    nu1.append(u1[k + 1])
                    nch.append(ch[k + 1])
                edge_chains[ei] = [np.array(nu0), np.array(nu1), np.array(nch), s0, s1, iso0, iso1]
                seg_depths[ei] = np.array(ndep, int)

        final_meas = _measure_all_segments()
        stats["ssi_subdivided"] = int(n_subdivided)
        stats["ssi_max_depth"] = int(max_depth_hit)
        stats["ssi_over_1um_after"] = int((final_meas[12] > 1e-3).sum()) if final_meas is not None else 0
    else:
        v_s0, v_s1, v_u0, v_u1, v_Xc, v_tau, v_md, v_lo0, v_hi0, v_lo1, v_hi1, v_ref = ([] for _ in range(12))
        for ei, (u0, u1, ch, s0, s1, iso0, iso1) in edge_chains.items():
            if len(ch) <= 2:
                continue
            sf0, sf1 = srf_objs[s0], srf_objs[s1]
            on_c = np.zeros(len(ch), bool)
            for ax in (0, 1):
                for ck in _crease_knots(sf0, ax):
                    on_c |= np.abs(u0[:, ax] - ck) < 1e-9
                for ck in _crease_knots(sf1, ax):
                    on_c |= np.abs(u1[:, ax] - ck) < 1e-9
            for i in range(1, len(ch) - 1):
                if on_c[i]:
                    continue
                tv = ch[i + 1] - ch[i - 1]
                tn = float(np.linalg.norm(tv))
                if tn <= 1e-12:
                    continue
                l0, h0 = _subpatch_bounds(sf0, u0[i], u0[i], iso0)
                l1, h1 = _subpatch_bounds(sf1, u1[i], u1[i], iso1)
                md = 0.45 * min(float(np.linalg.norm(ch[i] - ch[i - 1])), float(np.linalg.norm(ch[i + 1] - ch[i]))) + 1e-3
                v_s0.append(s0)
                v_s1.append(s1)
                v_u0.append(u0[i])
                v_u1.append(u1[i])
                v_Xc.append(ch[i])
                v_tau.append(tv / tn)
                v_md.append(md)
                v_lo0.append(l0)
                v_hi0.append(h0)
                v_lo1.append(l1)
                v_hi1.append(h1)
                v_ref.append((ei, i))
        if v_s0:
            ru0, ru1, rM, _ = _solve_ssi_grouped(
                srf_objs, np.array(v_s0), np.array(v_s1), np.array(v_u0), np.array(v_u1),
                np.array(v_Xc), np.array(v_tau), np.array(v_md),
                np.array(v_lo0), np.array(v_hi0), np.array(v_lo1), np.array(v_hi1),
                mirror_planes=mp_srf,
            )
            for k, (ei, i) in enumerate(v_ref):
                edge_chains[ei][0][i] = ru0[k]
                edge_chains[ei][1][i] = ru1[k]
                edge_chains[ei][2][i] = rM[k]

        # 3. Six rounds of vectorized adaptive midpoint bisection + coupled SSI
        for _ in range(6):
            if not edge_chains:
                break
            b_s0, b_s1, b_m0, b_m1, b_Xc, b_L, b_meta = [], [], [], [], [], [], []
            for ei, (u0, u1, ch, s0, s1, _, _) in edge_chains.items():
                m0 = 0.5 * (u0[:-1] + u0[1:])
                m1 = 0.5 * (u1[:-1] + u1[1:])
                Xc = 0.5 * (ch[:-1] + ch[1:])
                L = np.linalg.norm(ch[1:] - ch[:-1], axis=1)
                b_s0.append(np.full(len(m0), s0, int))
                b_s1.append(np.full(len(m0), s1, int))
                b_m0.append(m0)
                b_m1.append(m1)
                b_Xc.append(Xc)
                b_L.append(L)
                b_meta.extend((ei, k) for k in range(len(m0)))
            if not b_s0:
                break
            S0_arr, S1_arr = np.concatenate(b_s0), np.concatenate(b_s1)
            M0_arr, M1_arr, XC_arr, L_arr = np.vstack(b_m0), np.vstack(b_m1), np.vstack(b_Xc), np.concatenate(b_L)
            P0m = _eval_grouped(srf_objs, S0_arr, M0_arr)
            P1m = _eval_grouped(srf_objs, S1_arr, M1_arr)
            need = np.flatnonzero(
                ((np.linalg.norm(P0m - P1m, axis=1) > 1e-4) | (np.linalg.norm(0.5 * (P0m + P1m) - XC_arr, axis=1) > 1e-4))
                & (L_arr > 4e-5)
            )
            if not len(need):
                break
            q_s0, q_s1, q_u0, q_u1, q_Xc = S0_arr[need], S1_arr[need], M0_arr[need], M1_arr[need], XC_arr[need]
            q_tau, q_md, q_lo0, q_hi0, q_lo1, q_hi1 = [], [], [], [], [], []
            for idx in need:
                ei, k = b_meta[idx]
                u0, u1, ch, s0, s1, iso0, iso1 = edge_chains[ei]
                tv = ch[k + 1] - ch[k]
                tn = float(np.linalg.norm(tv))
                q_tau.append(tv / tn if tn > 1e-12 else np.array([1.0, 0.0, 0.0]))
                q_md.append(max(1.5 * float(L_arr[idx]), 0.2))
                l0, h0 = _subpatch_bounds(srf_objs[s0], u0[k], u0[k + 1], iso0)
                l1, h1 = _subpatch_bounds(srf_objs[s1], u1[k], u1[k + 1], iso1)
                q_lo0.append(l0)
                q_hi0.append(h0)
                q_lo1.append(l1)
                q_hi1.append(h1)
            su0, su1, sM, _ = _solve_ssi_grouped(
                srf_objs, q_s0, q_s1, q_u0, q_u1, q_Xc, np.array(q_tau), np.array(q_md),
                np.array(q_lo0), np.array(q_hi0), np.array(q_lo1), np.array(q_hi1),
                mirror_planes=mp_srf,
            )
            by_ei = collections.defaultdict(dict)
            for j, idx in enumerate(need):
                ei, k = b_meta[idx]
                by_ei[ei][k] = (su0[j], su1[j], sM[j])
            for ei, ins in by_ei.items():
                u0, u1, ch, s0, s1, iso0, iso1 = edge_chains[ei]
                nu0, nu1, nch = [u0[0]], [u1[0]], [ch[0]]
                for k in range(len(ch) - 1):
                    if k in ins:
                        a0, a1, aM = ins[k]
                        nu0.append(a0)
                        nu1.append(a1)
                        nch.append(aM)
                    nu0.append(u0[k + 1])
                    nu1.append(u1[k + 1])
                    nch.append(ch[k + 1])
                edge_chains[ei] = [np.array(nu0), np.array(nu1), np.array(nch), s0, s1, iso0, iso1]

    if ENABLE_EDGE_HAIRPIN_CLEANUP:
        _cleanup_edge_hairpins(edge_chains, srf_objs, stats)

    cleaned_in_s35 = set()
    if ENABLE_SHARP_CORNER_SPLIT:
        bevels_collapsed = 0
        edges_split_sharp = 0
        for ei in list(edge_chains.keys()):
            U0, U1, XM, s0, s1, iso0, iso1 = edge_chains[ei]
            e = edges[ei]
            va, vb = e[2]
            Xa, Xb = np.array(verts[va][0], float), np.array(verts[vb][0], float)
            if np.linalg.norm(XM[-1] - Xa) + np.linalg.norm(XM[0] - Xb) < np.linalg.norm(XM[0] - Xa) + np.linalg.norm(XM[-1] - Xb):
                U0, U1, XM = U0[::-1].copy(), U1[::-1].copy(), XM[::-1].copy()
            XM[0], XM[-1] = Xa, Xb
            sf0, sf1 = srf_objs[s0], srf_objs[s1]
            if ENABLE_CONSTRAINED_SMOOTH_FIT:
                U0, U1, XM, sp_r, cl_r = _cleanup_mated_chain_v2(U0, U1, XM, sf0, sf1, iso0, iso1)
                fit_call_stats["closed_spurs_removed"] += sp_r
                fit_call_stats["clusters_removed"] += cl_r
                cleaned_in_s35.add(ei)
            U0, U1, XM, bev_c = _collapse_sharp_apex_bevels(U0, U1, XM, s0, s1, iso0, iso1, srf_objs)
            bevels_collapsed += bev_c
            split_idx = _find_sharp_reversal_splits(U0, U1, XM, sf0, sf1, min_angle_deg=120.0, min_subedge_len=0.005)
            if split_idx:
                _split_mated_edge_at_indices(
                    ei, split_idx, U0, U1, XM, s0, s1, iso0, iso1,
                    c2, c3, verts, edges, trims, loops, f_of_trim, trim_raw_uv, edge_chains, orig_chains, vert_max_tol, TOL_MIN,
                )
                for _sei in range(len(edges) - len(split_idx), len(edges)):
                    cleaned_in_s35.add(_sei)
                edges_split_sharp += 1
            else:
                edge_chains[ei] = [U0, U1, XM, s0, s1, iso0, iso1]
        stats["sharp_bevels_collapsed"] = stats.get("sharp_bevels_collapsed", 0) + int(bevels_collapsed)
        stats["sharp_edges_split"] = stats.get("sharp_edges_split", 0) + int(edges_split_sharp)

    # 4. Fit piecewise degree-3 NURBS curves & compute honest per-edge/per-vertex tolerances
    edge_mismatches = []
    for ei, (U0, U1, XM, s0, s1, iso0, iso1) in edge_chains.items():
        e = edges[ei]
        t0, t1 = e[3]
        va, vb = e[2]
        Xa, Xb = np.array(verts[va][0], float), np.array(verts[vb][0], float)
        if np.linalg.norm(XM[-1] - Xa) + np.linalg.norm(XM[0] - Xb) < np.linalg.norm(XM[0] - Xa) + np.linalg.norm(XM[-1] - Xb):
            Xa, Xb = Xb, Xa
            va, vb = vb, va
        XM[0], XM[-1] = Xa, Xb
        sf0, sf1 = srf_objs[s0], srf_objs[s1]
        if ENABLE_CONSTRAINED_SMOOTH_FIT:
            raw0, raw1 = trim_raw_uv[t0], trim_raw_uv[t1]
            chk_iso0 = iso0 not in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO)
            chk_iso1 = iso1 not in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO)
            raw_ref = (XM.copy(), U0, U1) if fit_captured_edges is not None else None

            if ei not in cleaned_in_s35:
                U0, U1, XM, sp_r, cl_r = _cleanup_mated_chain_v2(U0, U1, XM, sf0, sf1, iso0, iso1)
                fit_call_stats["closed_spurs_removed"] += sp_r
                fit_call_stats["clusters_removed"] += cl_r
            elif ENABLE_ENDPOINT_CHATTER_CLEANUP and len(XM) >= 4:
                pin_o = _transverse_crease_pins(U0, sf0) | _transverse_crease_pins(U1, sf1)
                pin_o[0] = True
                pin_o[-1] = True
                U0, U1, XM, ec_rem = _strip_endpoint_chatter(
                    U0, U1, XM, pin_o, sf0, sf1, chk_iso0, chk_iso1,
                    4 if float(np.linalg.norm(XM[0] - XM[-1])) < 2e-5 else 2,
                )
                fit_call_stats["clusters_removed"] += ec_rem

            P0_s = sf0.eval(U0[:, 0], U0[:, 1])
            P1_s = sf1.eval(U1[:, 0], U1[:, 1])
            rev0 = np.linalg.norm(U0[-1] - raw0[0]) + np.linalg.norm(U0[0] - raw0[-1]) < np.linalg.norm(U0[0] - raw0[0]) + np.linalg.norm(U0[-1] - raw0[-1])
            rev1 = np.linalg.norm(U1[-1] - raw1[0]) + np.linalg.norm(U1[0] - raw1[-1]) < np.linalg.norm(U1[0] - raw1[0]) + np.linalg.norm(U1[-1] - raw1[-1])
            U0_t0 = U0[::-1] if rev0 else U0
            P0_t0 = P0_s[::-1] if rev0 else P0_s
            U1_t1 = U1[::-1] if rev1 else U1
            P1_t1 = P1_s[::-1] if rev1 else P1_s

            b3, dom3, deg3, ctrl3, U3 = _fit_constrained_pspline(XM, 3, tol_geom=2.5e-4, stats_cnt=fit_call_stats)
            b20, dom20, deg20, ctrl20, U20 = _fit_constrained_pspline(U0_t0, 2, tol_geom=2.5e-4, sf=sf0, X_ref=P0_t0, iso=iso0, stats_cnt=fit_call_stats)
            b21, dom21, deg21, ctrl21, U21 = _fit_constrained_pspline(U1_t1, 2, tol_geom=2.5e-4, sf=sf1, X_ref=P1_t1, iso=iso1, stats_cnt=fit_call_stats)

            dev_h, dff_exact = _edge_curve_dev(sf0, (deg20, ctrl20, U20), (deg3, ctrl3, U3), sf1, (deg21, ctrl21, U21))
            if dev_h > 5e-4 and (deg20 == 1 or deg21 == 1):
                a_c20_b = _poly_hairpins_arr(U0_t0) if chk_iso0 else 0
                a_c21_b = _poly_hairpins_arr(U1_t1) if chk_iso1 else 0
                nb20 = (b20, dom20, deg20, ctrl20, U20)
                nb21 = (b21, dom21, deg21, ctrl21, U21)
                changed_b = False
                if deg20 == 1:
                    ru0 = _refine_bowed_trim_uv(sf0, ctrl20, iso0, deg3, ctrl3, U3)
                    if ru0 is not None and _poly_hairpins_arr(ru0) <= a_c20_b:
                        pr0 = sf0.eval(ru0[:, 0], ru0[:, 1])
                        cand20 = _fit_constrained_pspline(ru0, 2, tol_geom=2.5e-4, sf=sf0, X_ref=pr0, iso=iso0)
                        if _curve_hairpins_arr(cand20[2], cand20[3], cand20[4]) <= a_c20_b:
                            nb20 = cand20
                            changed_b = True
                if deg21 == 1:
                    ru1 = _refine_bowed_trim_uv(sf1, ctrl21, iso1, deg3, ctrl3, U3)
                    if ru1 is not None and _poly_hairpins_arr(ru1) <= a_c21_b:
                        pr1 = sf1.eval(ru1[:, 0], ru1[:, 1])
                        cand21 = _fit_constrained_pspline(ru1, 2, tol_geom=2.5e-4, sf=sf1, X_ref=pr1, iso=iso1)
                        if _curve_hairpins_arr(cand21[2], cand21[3], cand21[4]) <= a_c21_b:
                            nb21 = cand21
                            changed_b = True
                if changed_b:
                    ndev, ndff = _edge_curve_dev(sf0, nb20[2:], (deg3, ctrl3, U3), sf1, nb21[2:])
                    if ndev < dev_h and ndff <= dff_exact + 1e-6:
                        b20, dom20, deg20, ctrl20, U20 = nb20
                        b21, dom21, deg21, ctrl21, U21 = nb21
                        dev_h, dff_exact = ndev, ndff

            if fit_captured_edges is not None:
                fit_captured_edges.append(("mated", raw_ref[0], raw_ref[1], raw_ref[2], XM, U0_t0, U1_t1, chk_iso0, chk_iso1, deg3, ctrl3, U3, deg20, ctrl20, U20, deg21, ctrl21, U21))

            c3[e[0]] = b3
            e[1] = dom3
            c2[trims[t0][0]] = b20
            trims[t0][1] = dom20
            c2[trims[t1][0]] = b21
            trims[t1][1] = dom21

            end_a = max(float(np.linalg.norm(P0_s[0] - Xa)), float(np.linalg.norm(P1_s[0] - Xa)))
            end_b = max(float(np.linalg.norm(P0_s[-1] - Xb)), float(np.linalg.norm(P1_s[-1] - Xb)))
            tol_e = max(dev_h, 0.5 * dff_exact, end_a, end_b, TOL_MIN)
            e[4] = tol_e
            vert_max_tol[va] = max(vert_max_tol[va], end_a, TOL_MIN)
            vert_max_tol[vb] = max(vert_max_tol[vb], end_b, TOL_MIN)
            edge_mismatches.append(dff_exact)
            continue
        P0_s = sf0.eval(U0[:, 0], U0[:, 1])
        P1_s = sf1.eval(U1[:, 0], U1[:, 1])

        raw0, raw1 = trim_raw_uv[t0], trim_raw_uv[t1]
        rev0 = np.linalg.norm(U0[-1] - raw0[0]) + np.linalg.norm(U0[0] - raw0[-1]) < np.linalg.norm(U0[0] - raw0[0]) + np.linalg.norm(U0[-1] - raw0[-1])
        rev1 = np.linalg.norm(U1[-1] - raw1[0]) + np.linalg.norm(U1[0] - raw1[-1]) < np.linalg.norm(U1[0] - raw1[0]) + np.linalg.norm(U1[-1] - raw1[-1])
        U0_t0 = U0[::-1] if rev0 else U0
        P0_t0 = P0_s[::-1] if rev0 else P0_s
        U1_t1 = U1[::-1] if rev1 else U1
        P1_t1 = P1_s[::-1] if rev1 else P1_s

        if ENABLE_MONOTONE_SSI:
            b3, dom3, deg3, ctrl3, U3 = _fit_nurbs_curve_per_seg(XM, 3, tol_s=3e-5, tol_m=2.0e-4)
            b20, dom20, deg20, ctrl20, U20 = _fit_nurbs_curve_per_seg(U0_t0, 2, tol_s=3e-5, tol_m=2.0e-4, sf=sf0, X_ref=P0_t0, iso=iso0)
            b21, dom21, deg21, ctrl21, U21 = _fit_nurbs_curve_per_seg(U1_t1, 2, tol_s=3e-5, tol_m=2.0e-4, sf=sf1, X_ref=P1_t1, iso=iso1)

            dev_h, dff_exact = _edge_curve_dev(sf0, (deg20, ctrl20, U20), (deg3, ctrl3, U3), sf1, (deg21, ctrl21, U21))
            if dev_h > 4e-4 or dff_exact > 8e-4:
                nb20 = (b20, dom20, deg20, ctrl20, U20)
                nb21 = (b21, dom21, deg21, ctrl21, U21)
                changed = False
                ru0 = _refine_bowed_trim_uv(sf0, U0_t0, iso0, deg3, ctrl3, U3, thresh=2.5e-4, max_rounds=4, max_add=256)
                if ru0 is not None:
                    pr0 = sf0.eval(ru0[:, 0], ru0[:, 1])
                    cand20 = _fit_nurbs_curve_per_seg(ru0, 2, tol_s=3e-5, tol_m=2.0e-4, sf=sf0, X_ref=pr0, iso=iso0)
                    d20_new, _ = _edge_curve_dev(sf0, cand20[2:], (deg3, ctrl3, U3))
                    d20_old, _ = _edge_curve_dev(sf0, (deg20, ctrl20, U20), (deg3, ctrl3, U3))
                    if d20_new < d20_old:
                        nb20 = cand20
                        changed = True
                ru1 = _refine_bowed_trim_uv(sf1, U1_t1, iso1, deg3, ctrl3, U3, thresh=2.5e-4, max_rounds=4, max_add=256)
                if ru1 is not None:
                    pr1 = sf1.eval(ru1[:, 0], ru1[:, 1])
                    cand21 = _fit_nurbs_curve_per_seg(ru1, 2, tol_s=3e-5, tol_m=2.0e-4, sf=sf1, X_ref=pr1, iso=iso1)
                    d21_new, _ = _edge_curve_dev(sf1, cand21[2:], (deg3, ctrl3, U3))
                    d21_old, _ = _edge_curve_dev(sf1, (deg21, ctrl21, U21), (deg3, ctrl3, U3))
                    if d21_new < d21_old:
                        nb21 = cand21
                        changed = True
                if changed:
                    ndev, ndff = _edge_curve_dev(sf0, nb20[2:], (deg3, ctrl3, U3), sf1, nb21[2:])
                    if max(ndev, 0.5 * ndff) < max(dev_h, 0.5 * dff_exact):
                        b20, dom20, deg20, ctrl20, U20 = nb20
                        b21, dom21, deg21, ctrl21, U21 = nb21
                        dev_h, dff_exact = ndev, ndff

            c3[e[0]] = b3
            e[1] = dom3
            c2[trims[t0][0]] = b20
            trims[t0][1] = dom20
            c2[trims[t1][0]] = b21
            trims[t1][1] = dom21

            end_a = max(float(np.linalg.norm(P0_s[0] - Xa)), float(np.linalg.norm(P1_s[0] - Xa)))
            end_b = max(float(np.linalg.norm(P0_s[-1] - Xb)), float(np.linalg.norm(P1_s[-1] - Xb)))
            tol_e = max(dev_h, 0.5 * dff_exact, end_a, end_b, TOL_MIN)
            e[4] = tol_e
            vert_max_tol[va] = max(vert_max_tol[va], end_a, TOL_MIN)
            vert_max_tol[vb] = max(vert_max_tol[vb], end_b, TOL_MIN)
            edge_mismatches.append(dff_exact)
        else:
            b3, dom3, deg3, ctrl3, U3 = _fit_nurbs_curve(XM, 3, tol_s=3e-5, tol_m=2.5e-4)
            b20, dom20, deg20, ctrl20, U20 = _fit_nurbs_curve(U0_t0, 2, tol_s=3e-5, tol_m=2.5e-4, sf=sf0, X_ref=P0_t0, iso=iso0)
            b21, dom21, deg21, ctrl21, U21 = _fit_nurbs_curve(U1_t1, 2, tol_s=3e-5, tol_m=2.5e-4, sf=sf1, X_ref=P1_t1, iso=iso1)

            n_chk = max(240, min(600, len(XM) * 3))
            S0_e = _sample_surface_curve_3d(sf0, deg20, ctrl20, U20, n_chk)
            S1_e = _sample_surface_curve_3d(sf1, deg21, ctrl21, U21, n_chk)
            dff_new = max(_pt_to_poly_dist(S0_e, S1_e), _pt_to_poly_dist(S1_e, S0_e))

            # Monotone quality guard: check pre-SSI baseline if residual exceeds 0.001 mm
            if dff_new > 1e-3:
                ou0, ou1, och = orig_chains[ei]
                _, _, odeg0, octrl0, oU0 = _make_poly_curve(ou0[[0, -1]] if iso0 in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) else ou0, 2)
                _, _, odeg1, octrl1, oU1 = _make_poly_curve(ou1[[0, -1]] if iso1 in (onbrep.W_ISO, onbrep.E_ISO, onbrep.S_ISO, onbrep.N_ISO) else ou1, 2)
                _, _, odeg3, octrl3, oU3 = _make_poly_curve(och, 3)
                oS0 = _sample_surface_curve_3d(sf0, odeg0, octrl0, oU0, n_chk)
                oS1 = _sample_surface_curve_3d(sf1, odeg1, octrl1, oU1, n_chk)
                dff_old = max(_pt_to_poly_dist(oS0, oS1), _pt_to_poly_dist(oS1, oS0))
                if dff_old + 1e-6 < dff_new:
                    dev_h, dff_exact = _edge_curve_dev(sf0, (odeg0, octrl0, oU0), (odeg3, octrl3, oU3), sf1, (odeg1, octrl1, oU1))
                    end_gap = max(
                        float(np.linalg.norm(P0_s[0] - Xa)), float(np.linalg.norm(P1_s[0] - Xa)),
                        float(np.linalg.norm(P0_s[-1] - Xb)), float(np.linalg.norm(P1_s[-1] - Xb)),
                    )
                    tol_e = max(dev_h, 0.5 * dff_exact, end_gap, TOL_MIN)
                    e[4] = tol_e
                    vert_max_tol[va] = max(vert_max_tol[va], end_gap, TOL_MIN)
                    vert_max_tol[vb] = max(vert_max_tol[vb], end_gap, TOL_MIN)
                    edge_mismatches.append(dff_old)
                    continue

            # Refit degree-1 trims whose UV spans bow off C3 (e.g., polar flat caps) before measuring honest tolerance
            dev_h, dff_exact = _edge_curve_dev(sf0, (deg20, ctrl20, U20), (deg3, ctrl3, U3), sf1, (deg21, ctrl21, U21))
            if dev_h > 5e-4 and (deg20 == 1 or deg21 == 1):
                nb20 = (b20, dom20, deg20, ctrl20, U20)
                nb21 = (b21, dom21, deg21, ctrl21, U21)
                changed = False
                if deg20 == 1:
                    ru0 = _refine_bowed_trim_uv(sf0, ctrl20, iso0, deg3, ctrl3, U3)
                    if ru0 is not None:
                        nb20 = _make_poly_curve(ru0, 2)
                        changed = True
                if deg21 == 1:
                    ru1 = _refine_bowed_trim_uv(sf1, ctrl21, iso1, deg3, ctrl3, U3)
                    if ru1 is not None:
                        nb21 = _make_poly_curve(ru1, 2)
                        changed = True
                if changed:
                    ndev, ndff = _edge_curve_dev(sf0, nb20[2:], (deg3, ctrl3, U3), sf1, nb21[2:])
                    if ndev < dev_h and ndff <= dff_exact + 1e-6:
                        b20, dom20, deg20, ctrl20, U20 = nb20
                        b21, dom21, deg21, ctrl21, U21 = nb21
                        dev_h, dff_exact = ndev, ndff
                        dff_new = min(dff_new, ndff)

            c3[e[0]] = b3
            e[1] = dom3
            c2[trims[t0][0]] = b20
            trims[t0][1] = dom20
            c2[trims[t1][0]] = b21
            trims[t1][1] = dom21

            end_a = max(float(np.linalg.norm(P0_s[0] - Xa)), float(np.linalg.norm(P1_s[0] - Xa)))
            end_b = max(float(np.linalg.norm(P0_s[-1] - Xb)), float(np.linalg.norm(P1_s[-1] - Xb)))
            tol_e = max(dev_h, 0.5 * dff_exact, end_a, end_b, TOL_MIN)
            e[4] = tol_e
            vert_max_tol[va] = max(vert_max_tol[va], end_a, TOL_MIN)
            vert_max_tol[vb] = max(vert_max_tol[vb], end_b, TOL_MIN)
            edge_mismatches.append(dff_new)

    for vi, v in enumerate(verts):
        v[2] = max(float(v[2]), vert_max_tol[vi])
    if edge_mismatches:
        arr = np.array(edge_mismatches)
        stats["gap"] = float(arr.max())
        stats["mismatch_p50"] = float(np.percentile(arr, 50))
        stats["mismatch_p90"] = float(np.percentile(arr, 90))
        stats["mismatch_over_1um"] = int((arr > 1e-3).sum())
    if ENABLE_CONSTRAINED_SMOOTH_FIT:
        for k_s in ("closed_spurs_removed", "clusters_removed", "pspline_spans", "hermite_spans"):
            stats[k_s] = stats.get(k_s, 0) + int(fit_call_stats[k_s])
        if fit_captured_edges is not None:
            stats["_captured_edges"] = stats.get("_captured_edges", []) + fit_captured_edges
        _CONSTRAINED_FIT_CALL_STATS.append(fit_call_stats)
    return c2, c3, srf, verts, edges, trims, loops, faces


def _group_loops(lps):
    """[(area, trim list)] of one face component -> [[outer, hole, hole...]] with one outer loop each.

    Normally a face has one outer loop. When the mesh leaves several (islands that touch the rest only
    at a point), each becomes a face of its own on the same surface, holes going to the outer loop they lie in."""
    lps = sorted(lps, key=lambda a: -a[0])
    outers = [l for l in lps if l[0] > 0]
    holes = [l for l in lps if l[0] <= 0]
    if not outers:
        return None
    if len(outers) == 1:
        return [outers + holes]

    def poly(tl):
        return np.concatenate([t["uv"][:-1] for t in tl])

    def inside(pt, pg):
        x, y = pt
        xs, ys = pg[:, 0], pg[:, 1]
        x2, y2 = np.roll(xs, -1), np.roll(ys, -1)
        cr = (ys > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = xs + (y - ys) * (x2 - xs) / (y2 - ys)
        return bool(np.count_nonzero(cr & (x < xi)) % 2)

    pgs = [poly(o[1]) for o in outers]
    groups = [[o] for o in outers]
    for h in holes:
        hp = poly(h[1])
        pt = hp.mean(axis=0) if len(hp) else None
        pts = [hp[i] for i in range(len(hp))]
        for cand in range(len(outers) - 1, -1, -1):  # smallest outer loop first
            if all(inside(q, pgs[cand]) for q in pts[:3]) or inside(pt, pgs[cand]):
                groups[cand].append(h)
                break
        else:
            groups[0].append(h)  # a loop that runs across the seam: not decided by the plain test
    return groups



# ---------------------------------------------------------------- the boolean tree
def _drop_copies(parts, count):
    """Shapes to be joined, without the ones that are a copy of an earlier one (same solid to within a
    thousandth of its volume: a mirror copy laid back on its original, say). Joining a shape with its own
    copy adds nothing, but the two skins run a hair apart over their whole area, and no clean edge can be
    cut between surfaces that never really cross."""
    keep = []
    for p in parts:
        bb = np.array(p.bounding_box())
        v = p.volume()
        ext = max(float((bb[3:] - bb[:3]).max()), 1e-12)
        for q, bq, vq in keep:
            if (np.abs(bb - bq).max() < 0.02 * ext and abs(v - vq) < 1e-3 * max(v, vq)
                    and min(v, vq) - (p ^ q).volume() < 1e-3 * min(v, vq)):
                count[0] += 1
                break
        else:
            keep.append((p, bb, v))
    return [k[0] for k in keep]


def _find_mirror_clip_pairs(model, top, max_mirror_rel=1e-5, max_cross_angle_deg=15.0):
    """Detect exact axis-aligned mirror-symmetric open cubic tube pairs whose centerlines cross the symmetry plane."""
    pos = []

    def walk(e):
        if e is None:
            return
        if e[0] == "s":
            pos.append(e[1])
        elif e[0] == "u":
            for k in e[1]:
                walk(k)
        elif e[0] == "d":
            walk(e[1])

    walk(top)
    metas = {}
    for idx in sorted(set(pos)):
        tm = _extract_tube_or_dome(model.items[idx])
        if tm is not None and not tm["w_pole"] and not tm["e_pole"]:
            metas[idx] = tm
    ids = sorted(metas)
    used = set()
    clip_map = {}
    cos_min = math.cos(math.radians(max_cross_angle_deg))
    for i, ia in enumerate(ids):
        if ia in used:
            continue
        ta = metas[ia]
        cA = ta["c_uv"]
        size = ta["size"]
        for ib in ids[i + 1:]:
            if ib in used:
                continue
            tb = metas[ib]
            if cA.shape != tb["c_uv"].shape:
                continue
            if not (np.allclose(ta["ku"], tb["ku"]) and np.allclose(ta["kv_raw"], tb["kv_raw"])):
                continue
            cB = tb["c_uv"]
            matched = None
            for ax in range(3):
                c0 = 0.5 * float(cA[..., ax].mean() + cB[..., ax].mean())
                cBm = cB.copy()
                cBm[..., ax] = 2.0 * c0 - cBm[..., ax]
                if float(np.linalg.norm(cA - cBm, axis=-1).max()) > max_mirror_rel * size:
                    continue
                e0 = float(cA[0, :, ax].mean() - c0)
                e1 = float(cA[-1, :, ax].mean() - c0)
                if e0 * e1 >= 0.0 or min(abs(e0), abs(e1)) <= 1e-4 * size:
                    continue
                c_u, ku = ta["c_u"], ta["ku"]
                LA = float(ku[-1] - ku[0])
                ku0 = ku - ku[0]
                us = np.linspace(0.0, LA, 201)
                xs = np.array([_eval_clamped_u3(c_u, ku0, u)[:, ax].mean() - c0 for u in us])
                cr = np.flatnonzero(xs[:-1] * xs[1:] <= 0.0)
                if not len(cr):
                    continue
                k = int(cr[0])
                uc = float(us[k] + xs[k] / (xs[k] - xs[k + 1] + 1e-30) * (us[k + 1] - us[k]))
                tv = (_eval_clamped_u3(c_u, ku0, min(LA, uc + 1e-3)) - _eval_clamped_u3(c_u, ku0, max(0.0, uc - 1e-3))).mean(0)
                tn = float(np.linalg.norm(tv))
                if tn <= 1e-12 or abs(float(tv[ax])) / tn < cos_min:
                    continue
                sgn_a = 1.0 if float(cA[..., ax].mean() - c0) >= 0.0 else -1.0
                matched = (ax, c0, sgn_a)
                break
            if matched is not None:
                ax, c0, sgn_a = matched
                clip_map[ia] = (ax, c0, sgn_a, ib)
                clip_map[ib] = (ax, c0, -sgn_a, ia)
                used.add(ia)
                used.add(ib)
                break
    return clip_map


def _cut_top(model, n, top, per_span, refine, salt):
    """Evaluate one top-level expression of model.tree; each closed piece -> a record."""
    surfs = {}
    copies = [0]
    clip_map = _find_mirror_clip_pairs(model, top) if ENABLE_MIRROR_PLANE_CLIP else {}
    leaf_oid = {}

    def leaf(idx):
        try:
            sf = Surf(model.items[idx], per_span, turn=idx + 1 + 13 * salt)
            man = sf.manifold()
        except NotSolid:
            return None
        oid = man.original_id()
        surfs[oid] = sf
        if idx in clip_map:
            ax, c0, sgn, _ = clip_map[idx]
            nrm = [0.0, 0.0, 0.0]
            nrm[ax] = sgn
            man = man.trim_by_plane(tuple(nrm), sgn * c0)
            leaf_oid[idx] = oid
        return man

    def build(e):
        if e is None:
            return None
        if e[0] == "s":
            return leaf(e[1])
        if e[0] == "g":
            return leaf(e[2])
        if e[0] == "u":
            parts = [p for p in (build(k) for k in e[1]) if p is not None]
            if not parts:
                return None
            parts = _drop_copies(parts, copies)
            return parts[0] if len(parts) == 1 else _m.Manifold.batch_boolean(parts, _m.OpType.Add)
        a, b = build(e[1]), build(e[2])
        if a is None:
            return None
        return a if b is None else a - b

    out = []
    man = build(top)
    if man is None or man.is_empty():
        return out
    mirror_planes = None
    if clip_map:
        mirror_planes = {}
        for ia, (ax, c0, _, ib) in clip_map.items():
            if ia < ib and ia in leaf_oid and ib in leaf_oid:
                oa, ob = leaf_oid[ia], leaf_oid[ib]
                mirror_planes[(min(oa, ob), max(oa, ob))] = (ax, c0)
    man_bb = man.bounding_box()
    man_ext = max(man_bb[3] - man_bb[0], man_bb[4] - man_bb[1], man_bb[5] - man_bb[2], 1e-12)
    for piece in man.decompose():
        # a leftover with no thickness (where two shapes meet in the symmetry plane): nothing to model
        bb = piece.bounding_box()
        ext = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2], 1e-12)
        vol_lim = max(1e-9 * ext ** 3, 1e-9 * man_ext ** 3) if ENABLE_MAN_EXT_DUST_FILTER else (1e-9 * ext ** 3)
        if piece.volume() < vol_lim or min(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) < 1e-7 * ext:
            continue
        rec = {"top": n, "brep": None, "ok": False, "report": "", "stats": {}}
        try:
            me = piece.to_mesh64()
            P = np.asarray(me.vert_properties, float)
            T = np.asarray(me.tri_verts, np.int64)
            pid = _pids(len(P), me.merge_from_vert, me.merge_to_vert)
            ri = np.asarray(me.run_index, np.int64)
            ro = np.asarray(me.run_original_id, np.int64)
            tsid = np.zeros(len(T), np.int64)
            for r in range(len(ro)):
                tsid[ri[r] // 3: ri[r + 1] // 3] = ro[r]
            parts, st = build_brep(P, T, pid, tsid, surfs, refine, mirror_planes=mirror_planes)
            st["copies"] = copies[0]
            if clip_map:
                st["mirror_clip_pairs"] = len(clip_map) // 2
            rec["stats"] = st
            brep, ok, log = onbrep.make_brep(*parts)
            rec.update(brep=brep, ok=bool(ok and brep is not None), report=log)
            if rec["ok"]:
                st["render_mesh"] = rendermesh.attach_from_parts(brep, parts)
            if not rec["ok"]:
                rec["parts"] = parts
        except (CutError, KeyError, ValueError, IndexError) as ex:
            rec["report"] = "%s: %s" % (type(ex).__name__, ex)
        out.append(rec)
    return out


TRIES = 6
DEBUG = False
MAXPASS = 40
RCOND = 1e-9


def _unclamp_cubic_ends(ku_clamped):
    """Convert a mult-4 clamped cubic knot vector into a mult-3-at-boundary open knot vector accepted by solid._clamp."""
    ku = np.array(ku_clamped, float).copy()
    ku[0] = ku[1] - 1.0
    ku[-1] = ku[-2] + 1.0
    return ku


def _extract_tube_or_dome(item):
    """Classify a non-rational bicubic surface with one periodic axis and one open/1-pole axis."""
    if not item or item[0] != "nsurf":
        return None
    _, p, q, c, w, ku, kv = item
    if p != 3 or q != 3:
        return None
    c, w = np.array(c, float), np.array(w, float)
    ku, kv = np.array(ku, float), np.array(kv, float)
    if not np.allclose(w, 1.0):
        return None
    u_per = _is_closed(c, ku)
    v_per = _is_closed(c.transpose(1, 0, 2), kv)
    if u_per == v_per:
        return None
    if u_per:
        c = c.transpose(1, 0, 2).copy()
        ku, kv = kv.copy(), ku.copy()
    ku_c, c_u = _clamp(ku, c)
    ku_c = np.array(ku_c, float)
    c_u = np.array(c_u, float)
    kv_c, ct = _clamp(kv, c_u.transpose(1, 0, 2))
    c_uv = np.array(ct, float).transpose(1, 0, 2)
    kv_c = np.array(kv_c, float)
    size = max(float(np.ptp(c_uv.reshape(-1, 3), axis=0).max()), 1e-9)
    eps = 1e-5 * size
    w_pole = bool(np.ptp(c_uv[0], axis=0).max() < eps)
    e_pole = bool(np.ptp(c_uv[-1], axis=0).max() < eps)
    return {
        "c_u": c_u, "ku": ku_c, "kv_raw": kv, "c_uv": c_uv, "kv": kv_c,
        "w_pole": w_pole, "e_pole": e_pole, "size": size,
    }


def _eval_clamped_u3(c_arr, ku_c, u_val):
    B = _basis(len(c_arr), 3, ku_c, np.array([u_val], float))[0]
    return np.einsum("i,ijk->jk", B, c_arr)


def _slice_clamped_u3(c_arr, ku_c, u_a, u_b):
    u0, u1 = float(ku_c[3]), float(ku_c[len(c_arr)])
    u_a = max(u0, min(u1, float(u_a)))
    u_b = max(u0, min(u1, float(u_b)))
    U = ku_c.copy()
    C = c_arr.copy()
    for t in (u_a, u_b):
        mult = int(np.sum(np.abs(U - t) < 1e-11))
        for _ in range(4 - mult):
            U, C = _boehm_insert_any(U, C, 3, t)
    i0 = int(np.flatnonzero(np.abs(U - u_a) < 1e-11)[-1]) - 3
    i1 = int(np.flatnonzero(np.abs(U - u_b) < 1e-11)[0])
    return C[i0:i1], U[i0:i1 + 4] - u_a


def _get_tube_meta(item, meta_cache):
    if meta_cache is None:
        return _extract_tube_or_dome(item)
    key = id(item)
    if key not in meta_cache:
        meta_cache[key] = _extract_tube_or_dome(item)
    return meta_cache[key]


ENABLE_GALLERY_MERGE = True
ENABLE_PRONG_MERGE = True
ENABLE_APPROX_MIRROR_TUBE_FUSION = False
ENABLE_DEDUP_S_NODES = True
ENABLE_FLATTEN_U = False
ENABLE_MAN_EXT_DUST_FILTER = True


def _fuse_mirror_tubes(item_a, item_b, meta_cache=None, allow_approx_mirror=None):
    """Generically fuse two mirror-symmetric open cubic tubes (either closing at both ends into a doubly-periodic
    ring, or crossing/touching an axis-aligned symmetry plane into one C1-continuous open cubic tube)."""
    ta = _get_tube_meta(item_a, meta_cache)
    tb = _get_tube_meta(item_b, meta_cache)
    if ta is None or tb is None:
        return None
    if ta["w_pole"] or ta["e_pole"] or tb["w_pole"] or tb["e_pole"]:
        return None
    if ta["c_u"].shape != tb["c_u"].shape or not np.allclose(ta["kv_raw"], tb["kv_raw"]):
        return None
    cA, kuA, kv_raw = ta["c_u"], ta["ku"], ta["kv_raw"]
    cB, kuB = tb["c_u"], tb["ku"]
    size = ta["size"]

    # Case A: Both open ends coincide in 3D -> fuse into one doubly-periodic closed ring without end-caps
    d00 = float(np.linalg.norm(ta["c_uv"][0] - tb["c_uv"][0], axis=-1).max())
    d11 = float(np.linalg.norm(ta["c_uv"][-1] - tb["c_uv"][-1], axis=-1).max())
    if ENABLE_GALLERY_MERGE and max(d00, d11) < 1e-3 * size:
        LA = float(kuA[-1] - kuA[0])
        kuA_0 = kuA - kuA[0]
        kuB_rev = kuB[-1] - kuB[::-1]
        cA_cl, cB_cl = ta["c_uv"], tb["c_uv"]
        c_ring = np.concatenate([cA_cl, cB_cl[::-1][1:]], axis=0)
        c_ring[-1] = c_ring[0]
        ku_ring = np.concatenate([kuA_0[:-1], LA + kuB_rev[4:]])
        w = np.ones(c_ring.shape[:2], float)
        return ("nsurf", 3, 3, c_ring, w, list(map(float, ku_ring)), list(map(float, ta["kv"])))

    if allow_approx_mirror is None:
        allow_approx_mirror = ENABLE_APPROX_MIRROR_TUBE_FUSION
    if not allow_approx_mirror:
        return None

    # Case B: Mirror reflection across an axis-aligned plane x_ax = c0 where one end touches/overshoots c0
    best_ax = None
    for ax in range(3):
        c0 = 0.5 * float(cA[..., ax].mean() + cB[..., ax].mean())
        cB_m = cB.copy()
        cB_m[..., ax] = 2.0 * c0 - cB_m[..., ax]
        if float(np.linalg.norm(cA - cB_m, axis=-1).max()) < 1e-3 * size:
            best_ax = (ax, c0)
            break
    if best_ax is None:
        return None
    ax, c0 = best_ax
    x0 = float(ta["c_uv"][0, :, ax].mean() - c0)
    x1 = float(ta["c_uv"][-1, :, ax].mean() - c0)
    cA_w = cA.copy()
    if abs(x0) < abs(x1):
        cA_w = cA_w[::-1].copy()
        kuA_w = kuA[-1] - kuA[::-1]
        x0, x1 = x1, x0
    else:
        kuA_w = kuA - kuA[0]
    LA = float(kuA_w[-1])
    if abs(x0) < 0.1 * size:
        return None
    if x0 * x1 > 0 and abs(x1) > 0.05:
        return None

    us = np.linspace(0.0, LA, 401)
    xs = np.array([_eval_clamped_u3(cA_w, kuA_w, u)[:, ax].mean() - c0 for u in us])
    sgn = np.sign(x0)
    cross = np.flatnonzero(xs * sgn <= 0.0)
    if len(cross):
        idx = int(cross[0])
        if idx == 0:
            return None
        f = float(xs[idx - 1]) / float(xs[idx - 1] - xs[idx] + 1e-30)
        u_cut = float(us[idx - 1] + f * (us[idx] - us[idx - 1]))
    else:
        u_cut = LA

    c_half, ku_half = _slice_clamped_u3(cA_w, kuA_w, 0.0, u_cut)
    Lh = float(ku_half[-1])
    last_span = Lh - float(ku_half[-5])
    if last_span > 1e-6:
        ku_half, c_half = _boehm_insert_any(ku_half, c_half, 3, Lh - 0.15 * last_span)

    tan_vec = (c_half[-1] - c_half[-2]).mean(axis=0)
    tan_len = float(np.linalg.norm(tan_vec))
    if tan_len < 1e-9 or abs(tan_vec[ax]) / tan_len < 0.85:
        return None

    c_left = c_half[:-1].copy()
    c_right = c_left[::-1].copy()
    c_right[..., ax] = 2.0 * c0 - c_right[..., ax]
    c_fused = np.concatenate([c_left, c_right], axis=0)
    ku_fused = np.concatenate([ku_half[:-2], 2.0 * Lh - ku_half[4:-4][::-1], np.full(4, 2.0 * Lh)])
    ku_open = _unclamp_cubic_ends(ku_fused)
    w = np.ones(c_fused.shape[:2], float)
    return ("nsurf", 3, 3, c_fused, w, list(map(float, ku_open)), list(map(float, kv_raw)))


def _fuse_dome_and_shaft(item_cap, item_shaft, meta_cache=None):
    """Generically fuse a coaxial 1-pole periodic cubic dome cap onto the matching open end of a periodic cubic shaft."""
    if not ENABLE_PRONG_MERGE:
        return None
    tc = _get_tube_meta(item_cap, meta_cache)
    ts = _get_tube_meta(item_shaft, meta_cache)
    if tc is None or ts is None:
        return None
    if (tc["w_pole"] ^ tc["e_pole"]) and not (ts["w_pole"] or ts["e_pole"]):
        pass
    elif (ts["w_pole"] ^ ts["e_pole"]) and not (tc["w_pole"] or tc["e_pole"]):
        tc, ts = ts, tc
    else:
        return None

    cC_uv, kuC, kvC = tc["c_uv"].copy(), tc["ku"].copy(), tc["kv"].copy()
    if tc["e_pole"]:
        cC_uv = cC_uv[::-1].copy()
        kuC = kuC[-1] - kuC[::-1]
    else:
        kuC = kuC - kuC[0]
    Lc = float(kuC[-1])
    pole_pt = cC_uv[0, 0].copy()

    cS_u, kuS, kvS_raw = ts["c_u"].copy(), ts["ku"].copy(), ts["kv_raw"].copy()
    cS_uv = ts["c_uv"].copy()
    d0 = float(np.linalg.norm(cS_uv[0].mean(0) - cC_uv[-1].mean(0)))
    d1 = float(np.linalg.norm(cS_uv[-1].mean(0) - cC_uv[-1].mean(0)))
    if d0 < d1:
        cS_u = cS_u[::-1].copy()
        cS_uv = cS_uv[::-1].copy()
        kuS = kuS[-1] - kuS[::-1]
    else:
        kuS = kuS - kuS[0]
    Ls = float(kuS[-1])

    skirt_ring = cC_uv[-1]
    skirt_cent = skirt_ring.mean(0)
    axis_dir = pole_pt - skirt_cent
    cap_h = float(np.linalg.norm(axis_dir))
    if cap_h < 1e-6:
        return None
    axis_dir /= cap_h
    r_cap = float(np.linalg.norm((skirt_ring - skirt_cent) - np.outer((skirt_ring - skirt_cent) @ axis_dir, axis_dir), axis=1).mean())

    us_s = np.linspace(0.0, Ls, 201)
    sh_rings = np.array([_eval_clamped_u3(cS_uv, kuS, u) for u in us_s])
    sh_cents = sh_rings.mean(axis=1)
    sh_h = (sh_cents - skirt_cent) @ axis_dir
    sh_top_h = float(sh_h[-1])
    if not (-0.15 * cap_h <= sh_top_h <= 0.85 * cap_h):
        return None
    top_lat = float(np.linalg.norm((sh_cents[-1] - skirt_cent) - sh_top_h * axis_dir))
    if top_lat > 0.35 * r_cap:
        return None
    r_sh = float(np.linalg.norm((sh_rings[-1] - sh_cents[-1]) - np.outer((sh_rings[-1] - sh_cents[-1]) @ axis_dir, axis_dir), axis=1).mean())
    if abs(r_sh - r_cap) > 0.20 * max(r_cap, 1e-6):
        return None

    uc_s = np.linspace(0.0, Lc, 201)
    cap_rings = np.array([_eval_clamped_u3(cC_uv, kuC, u) for u in uc_s])
    cap_cents = cap_rings.mean(axis=1)
    cap_hs = (cap_cents - skirt_cent) @ axis_dir
    cap_rs = np.array([
        np.linalg.norm((cap_rings[i] - cap_cents[i]) - np.outer((cap_rings[i] - cap_cents[i]) @ axis_dir, axis_dir), axis=1).mean()
        for i in range(len(uc_s))
    ])
    r_max_c = float(cap_rs.max())
    dome_end_idx = int(np.flatnonzero(cap_rs >= 0.985 * r_max_c)[0])
    h_dome_shoulder = float(cap_hs[dome_end_idx])

    h_join = min(0.92 * h_dome_shoulder, max(sh_top_h, 0.02 * cap_h))
    ic = max(2, int(np.argmin(np.abs(cap_hs - h_join))))
    u_c_cut = float(uc_s[ic])
    h_join_actual = float(cap_hs[ic])

    blend_gap = 0.25 * r_cap
    is_idx = max(3, min(len(us_s) - 2, int(np.argmin(np.abs(sh_h - (h_join_actual - blend_gap))))))
    u_s_cut = float(us_s[is_idx])

    cS_keep, kuS_keep = _slice_clamped_u3(cS_u, kuS, 0.0, u_s_cut)
    cC_keep, kuC_keep = _slice_clamped_u3(cC_uv, kuC, 0.0, u_c_cut)

    tmp = np.array([1.0, 0.0, 0.0]) if abs(axis_dir[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis_dir, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis_dir, e1)

    nv_raw = len(cS_u[0])
    n_per = nv_raw - 3
    vs0, vs1 = float(kvS_raw[3]), float(kvS_raw[nv_raw])
    vs_samp = np.linspace(vs0, vs1, max(96, n_per * 8), endpoint=False)
    Bs_raw = _basis(nv_raw, 3, kvS_raw, vs_samp)
    Bs_per = Bs_raw[:, :n_per].copy()
    Bs_per[:, :3] += Bs_raw[:, n_per:]

    ring_s = Bs_per @ cS_keep[-1, :n_per, :]
    cs_cent = ring_s.mean(0)
    th_s = np.arctan2((ring_s - cs_cent) @ e2, (ring_s - cs_cent) @ e1)

    vc0, vc1 = float(kvC[3]), float(kvC[len(cC_keep[0])])
    vc_dense = np.linspace(vc0, vc1, 720, endpoint=False)
    Bc_dense = _basis(len(cC_keep[0]), 3, kvC, vc_dense)
    ring_c_join = Bc_dense @ cC_keep[-1]
    cc_cent = ring_c_join.mean(0)
    th_c = np.arctan2((ring_c_join - cc_cent) @ e2, (ring_c_join - cc_cent) @ e1)

    th_c_unw = np.unwrap(th_c)
    if th_c_unw[-1] < th_c_unw[0]:
        vc_ord = vc_dense[::-1]
        th_ord = np.unwrap(th_c[::-1])
    else:
        vc_ord = vc_dense
        th_ord = th_c_unw
    th_ext = np.concatenate([th_ord - 2 * np.pi, th_ord, th_ord + 2 * np.pi])
    vc_ext = np.concatenate([vc_ord, vc_ord, vc_ord])
    vc_matched = np.mod(np.interp(th_s, th_ext, vc_ext) - vc0, vc1 - vc0) + vc0
    Bc_match = _basis(len(cC_keep[0]), 3, kvC, vc_matched)

    pinv_Bs = np.linalg.pinv(Bs_per, rcond=1e-10)
    cap_rows_in_sh = []
    for ri in range(len(cC_keep) - 1, -1, -1):
        if ri == 0:
            c_per = np.repeat(pole_pt[None, :], n_per, axis=0)
        else:
            c_per = pinv_Bs @ (Bc_match @ cC_keep[ri])
        cap_rows_in_sh.append(np.concatenate([c_per, c_per[:3]], axis=0))
    cC_in_sh = np.array(cap_rows_in_sh, float)

    Lc_k = float(kuC_keep[-1])
    kuC_up = Lc_k - kuC_keep[::-1]
    Ls_k = float(kuS_keep[-1])
    c_fused = np.concatenate([cS_keep[:-1], cC_in_sh[1:]], axis=0)
    ku_fused = np.concatenate([kuS_keep[:-2], Ls_k + kuC_up[4:]])
    ku_open = _unclamp_cubic_ends(ku_fused)
    w = np.ones(c_fused.shape[:2], float)
    return ("nsurf", 3, 3, c_fused, w, list(map(float, ku_open)), list(map(float, kvS_raw)))


def _items_identical_3a(it_a, it_b):
    if not it_a or not it_b or it_a[0] != "nsurf" or it_b[0] != "nsurf":
        return False
    if it_a[1] != it_b[1] or it_a[2] != it_b[2]:
        return False
    ca, cb = np.asarray(it_a[3], float), np.asarray(it_b[3], float)
    if ca.shape != cb.shape:
        return False
    kua, kub = np.asarray(it_a[5], float), np.asarray(it_b[5], float)
    kva, kvb = np.asarray(it_a[6], float), np.asarray(it_b[6], float)
    if len(kua) != len(kub) or len(kva) != len(kvb):
        return False
    sz = max(float(np.ptp(ca.reshape(-1, 3), axis=0).max()), 1e-9)
    return (
        float(np.abs(ca - cb).max()) <= 1e-7 * sz
        and float(np.abs(np.asarray(it_a[4], float) - np.asarray(it_b[4], float)).max()) <= 1e-7
        and float(np.abs(kua - kub).max()) <= 1e-9
        and float(np.abs(kva - kvb).max()) <= 1e-9
    )


def _ctrl_bbox_3a(it):
    if not it or it[0] != "nsurf":
        return None
    pts = np.asarray(it[3], float).reshape(-1, 3)
    return np.concatenate([pts.min(0), pts.max(0)])


def _synthesize_3a_expr(m2, expr, surf_cache=None, meta_cache=None):
    """Rewrite a CSG expression on `m2` (appending synthesized items to `m2.items`) by fusing coaxial
    1-pole dome+shaft pairs and mirror-overlapping open cubic tubes."""
    if surf_cache is None:
        surf_cache = {}
    if meta_cache is None:
        meta_cache = {}
    bbox_cache = {}
    expr_man_cache = {}

    def get_bb(idx):
        if idx not in bbox_cache:
            bbox_cache[idx] = _ctrl_bbox_3a(m2.items[idx])
        return bbox_cache[idx]

    def bb_near(ia, ib, pad=0.06):
        ba, bb = get_bb(ia), get_bb(ib)
        if ba is None or bb is None:
            return False
        return bool(np.all((ba[:3] - pad <= bb[3:]) & (bb[:3] <= ba[3:] + pad)))

    def eval_fast(e):
        key = repr(e)
        if key not in expr_man_cache:
            man, _, _ = _eval_expr_manifold(m2, e, per_span=4, salt=0, surf_cache=surf_cache)
            expr_man_cache[key] = man
        return expr_man_cache[key]

    def flatten_u(kids):
        out = []
        for k in kids:
            if k is None:
                continue
            if k[0] == "u":
                out.extend(flatten_u(k[1]))
            else:
                out.append(k)
        return out

    def is_dup_leaf(ia, ib):
        if _items_identical_3a(m2.items[ia], m2.items[ib]):
            return True
        if not bb_near(ia, ib, pad=0.02):
            return False
        ma, mb = eval_fast(("s", ia)), eval_fast(("s", ib))
        if ma is None or mb is None:
            return False
        va, vb = ma.volume(), mb.volume()
        if va <= 1e-9 or vb <= 1e-9 or abs(va - vb) > 5e-3 * max(va, vb):
            return False
        bba, bbb = np.array(ma.bounding_box()), np.array(mb.bounding_box())
        ext = max(float((bba[3:] - bba[:3]).max()), 1e-12)
        if float(np.abs(bba - bbb).max()) >= 0.02 * ext:
            return False
        return (min(va, vb) - (ma ^ mb).volume()) < 5e-3 * min(va, vb)

    def dedup_s_nodes(nodes):
        out, seen = [], []
        for k in nodes:
            if k is not None and k[0] == "s":
                if any(is_dup_leaf(k[1], p) for p in seen):
                    continue
                seen.append(k[1])
            out.append(k)
        return out

    def unroll_diff(e):
        cuts = []
        cur = e
        while cur is not None and cur[0] == "d":
            if cur[2] is not None:
                cuts.append(cur[2])
            cur = cur[1]
        if cur is None:
            pos = []
        else:
            pos = flatten_u([cur]) if ENABLE_FLATTEN_U else [cur]
            if ENABLE_DEDUP_S_NODES:
                pos = dedup_s_nodes(pos)
        return pos, cuts

    def wrap_diff(pos_list, cuts):
        if not pos_list:
            return None
        base = pos_list[0] if len(pos_list) == 1 else ("u", list(pos_list))
        for c in cuts:
            base = ("d", base, c)
        return base

    def transform(e):
        if e is None or e[0] in ("s", "g"):
            return e
        if e[0] == "d":
            if e[1] is None:
                return e
            p_new = transform(e[1])
            return ("d", p_new, e[2]) if p_new is not None else None
        if e[0] != "u":
            return e

        raw_kids = [transform(k) for k in e[1]]
        kids = flatten_u(raw_kids) if ENABLE_FLATTEN_U else list(raw_kids)
        if ENABLE_DEDUP_S_NODES:
            kids = dedup_s_nodes(kids)
        if not kids:
            return None if ENABLE_FLATTEN_U else ("u", kids)
        if ENABLE_FLATTEN_U and len(kids) == 1:
            return kids[0]

        # 1. Direct ("s", idx) sibling fusions: coaxial dome+shaft, then mirror open tubes
        used = set()
        s_pos = [i for i, k in enumerate(kids) if k is not None and k[0] == "s"]
        replacements = {}
        for ii, ia in enumerate(s_pos):
            if ia in used:
                continue
            id_a = kids[ia][1]
            for ib in s_pos[ii + 1:]:
                if ib in used:
                    continue
                id_b = kids[ib][1]
                if not bb_near(id_a, id_b):
                    continue
                f_item = _fuse_dome_and_shaft(m2.items[id_a], m2.items[id_b], meta_cache)
                if f_item is None:
                    f_item = _fuse_mirror_tubes(m2.items[id_a], m2.items[id_b], meta_cache)
                if f_item is not None:
                    new_id = len(m2.items)
                    m2.items.append(f_item)
                    used.add(ia)
                    used.add(ib)
                    replacements[ia] = ("s", new_id)
                    break
        if used:
            next_kids = []
            for i, k in enumerate(kids):
                if i in replacements:
                    next_kids.append(replacements[i])
                elif i not in used:
                    next_kids.append(k)
            kids = next_kids

        # 2. Cross-branch mirror open-tube fusion across ("d", ...) children in the same union
        d_pos = [i for i, k in enumerate(kids) if k is not None and k[0] == "d"]
        if len(d_pos) >= 2:
            used_d = set()
            extra_kids = []
            for ii, ia in enumerate(d_pos):
                if ia in used_d:
                    continue
                pos_a, cuts_a = unroll_diff(kids[ia])
                s_in_a = [p for p in pos_a if p[0] == "s"]
                if not s_in_a:
                    continue
                for ib in d_pos[ii + 1:]:
                    if ib in used_d:
                        continue
                    pos_b, cuts_b = unroll_diff(kids[ib])
                    s_in_b = [p for p in pos_b if p[0] == "s"]
                    if not s_in_b:
                        continue
                    paired_a, paired_b, fused_nodes = set(), set(), []
                    for sa in s_in_a:
                        if sa[1] in paired_a:
                            continue
                        for sb in s_in_b:
                            if sb[1] in paired_b or not bb_near(sa[1], sb[1]):
                                continue
                            f_item = _fuse_mirror_tubes(m2.items[sa[1]], m2.items[sb[1]], meta_cache)
                            if f_item is not None:
                                new_id = len(m2.items)
                                m2.items.append(f_item)
                                paired_a.add(sa[1])
                                paired_b.add(sb[1])
                                fused_nodes.append((sa[1], sb[1], new_id))
                                break
                    if not fused_nodes:
                        continue
                    comb_cuts = cuts_a + cuts_b
                    accepted = []
                    for sa_i, sb_i, nid in fused_nodes:
                        mo = eval_fast(("u", [wrap_diff([("s", sa_i)], cuts_a), wrap_diff([("s", sb_i)], cuts_b)]))
                        mc = eval_fast(wrap_diff([("s", nid)], comb_cuts))
                        if mo is not None and mc is not None and mo.volume() > 1e-9:
                            dv_rel = abs(mc.volume() - mo.volume()) / mo.volume()
                            bb_diff = float(np.max(np.abs(np.array(mc.bounding_box()) - np.array(mo.bounding_box()))))
                            if dv_rel <= 3e-3 and bb_diff <= 0.05:
                                accepted.append((sa_i, sb_i, nid))
                    if accepted:
                        acc_a = {x[0] for x in accepted}
                        acc_b = {x[1] for x in accepted}
                        rem_a = [p for p in pos_a if not (p[0] == "s" and p[1] in acc_a)]
                        rem_b = [p for p in pos_b if not (p[0] == "s" and p[1] in acc_b)]
                        ea_new = wrap_diff(rem_a, cuts_a)
                        eb_new = wrap_diff(rem_b, cuts_b)
                        if ea_new is not None:
                            extra_kids.append(ea_new)
                        if eb_new is not None:
                            extra_kids.append(eb_new)
                        extra_kids.append(wrap_diff([("s", nid) for _, _, nid in accepted], comb_cuts))
                        used_d.add(ia)
                        used_d.add(ib)
                        break
            if used_d:
                kids = [k for i, k in enumerate(kids) if i not in used_d] + extra_kids

        return kids[0] if (ENABLE_FLATTEN_U and len(kids) == 1) else ("u", kids)

    return transform(expr)


def _synthesize_3a_model(model):
    """Return shallow-copied model with Stage 2 (3A) NURBS surface synthesis applied to `model.tree`."""
    m2 = copy.copy(model)
    m2.items = list(model.items)
    surf_cache, meta_cache = {}, {}
    m2.tree = [_synthesize_3a_expr(m2, top, surf_cache, meta_cache) for top in model.tree]
    return m2


def cut(model, per_span=PER_SPAN, progress=None, refine=True, tries=TRIES):
    """Evaluate model.tree. -> list of {"top", "brep", "ok", "report", "stats"} (one per closed piece).

    A top-level shape with a piece that fails is built again with every seam moved to other places
    (a seam that crosses a cut at a bad spot is the usual cause); the attempt with most good pieces wins."""
    if not AVAILABLE or not getattr(model, "tree", None):
        return []
    m_work = _synthesize_3a_model(model)
    out = []
    for n, top in enumerate(m_work.tree):
        if progress:
            progress(n, len(m_work.tree))
        best = None
        for salt in range(max(1, tries)):
            recs = _cut_top(m_work, n, top, per_span, refine, salt)
            bad = sum(1 for r in recs if not r["ok"])
            if best is None or bad < best[0]:
                best = (bad, recs)
            if not bad:
                break
        out.extend(best[1])
    return out


def _expr_metal_count(e):
    if e is None:
        return 0
    if e[0] == "s":
        return 1
    if e[0] == "g":
        return 0
    if e[0] == "u":
        return sum(_expr_metal_count(k) for k in e[1])
    if e[0] == "d":
        return _expr_metal_count(e[1])
    return 0


def _expr_cutter_count(e):
    if e is None or e[0] == "s":
        return 0
    if e[0] == "g":
        return 1
    if e[0] == "u":
        return sum(_expr_cutter_count(k) for k in e[1])
    if e[0] == "d":
        return _expr_cutter_count(e[1]) + _expr_metal_count(e[2]) + _expr_cutter_count(e[2])
    return 0


def _bbox_overlap(a, b):
    return all(a[i] <= b[i + 3] and b[i] <= a[i + 3] for i in range(3))


def _expr_all_single_metal_leaves(e):
    """True when `e` is a union (possibly nested) of items each carrying at most one metal solid."""
    if e is None:
        return False
    if e[0] == "s":
        return True
    if e[0] == "d":
        return _expr_metal_count(e[1]) <= 1
    if e[0] == "u":
        kids = [k for k in e[1] if k is not None]
        return bool(kids) and all(_expr_all_single_metal_leaves(k) for k in kids)
    return False


def _merge_parts(parts_list):
    """Combine multiple independent single-shell openNURBS `parts` tuples into one multi-shell tuple."""
    c2_all, c3_all, srf_all = [], [], []
    v_all, e_all, t_all, l_all, f_all = [], [], [], [], []
    for c2, c3, srf, verts, edges, trims, loops, faces in parts_list:
        c2o, c3o, so = len(c2_all), len(c3_all), len(srf_all)
        vo, eo, to, lo, fo = len(v_all), len(e_all), len(t_all), len(l_all), len(f_all)
        c2_all.extend(c2)
        c3_all.extend(c3)
        srf_all.extend(srf)
        for p, eis, tol in verts:
            v_all.append([p, [ei + eo for ei in eis], tol])
        for ci, dom, (va, vb), tis, tol in edges:
            e_all.append([ci + c3o, dom, (va + vo, vb + vo), [ti + to for ti in tis], tol])
        for ci, dom, ei, (va, vb), rev3, typ, iso, li in trims:
            t_all.append([ci + c2o, dom, ei + eo if ei >= 0 else -1, (va + vo, vb + vo), rev3, typ, iso, li + lo])
        for tis, ltyp, fi in loops:
            l_all.append(([ti + to for ti in tis], ltyp, fi + fo))
        for lis, si, rev in faces:
            f_all.append(([li + lo for li in lis], si + so, rev))
    return (c2_all, c3_all, srf_all, v_all, e_all, t_all, l_all, f_all)


def _eval_expr_manifold(model, expr, per_span=PER_SPAN, salt=0, surf_cache=None):
    """Evaluate a CSG expression tree to (manifold, surfs_dict, dup_count) using optional memo caches."""
    surfs = {}
    copies = [0]
    if surf_cache is None:
        surf_cache = {}

    def leaf(idx):
        key = (idx, per_span, salt)
        if key not in surf_cache:
            try:
                sf = Surf(model.items[idx], per_span, turn=idx + 1 + 13 * salt)
                man = sf.manifold()
            except NotSolid:
                surf_cache[key] = (None, None)
            else:
                surf_cache[key] = (sf, man)
        sf, man = surf_cache[key]
        if man is None:
            return None
        surfs[man.original_id()] = sf
        return man

    def build(e):
        if e is None:
            return None
        if e[0] == "s":
            return leaf(e[1])
        if e[0] == "g":
            return leaf(e[2])
        if e[0] == "u":
            parts = [p for p in (build(k) for k in e[1]) if p is not None]
            if not parts:
                return None
            parts = _drop_copies(parts, copies)
            return parts[0] if len(parts) == 1 else _m.Manifold.batch_boolean(parts, _m.OpType.Add)
        a, b = build(e[1]), build(e[2])
        if a is None:
            return None
        return a if b is None else a - b

    man = build(expr)
    return man, surfs, copies[0]


def _pair_overlapping_leaves(kids, eval_man_fn, min_frac=0.25, max_other_frac=0.10):
    """Pair standalone single-metal leaf siblings in a UNION when a smaller leaf is substantially overlapped
    (>= min_frac of its volume) by one unique larger sibling and negligibly (< max_other_frac) by all others."""
    leaf_idxs = [i for i, k in enumerate(kids) if k is not None and k[0] == "s"]
    if len(leaf_idxs) < 2:
        return list(kids)
    mans = {i: eval_man_fn(kids[i]) for i in range(len(kids))}
    vols = {i: (m.volume() if m is not None and not m.is_empty() else 0.0) for i, m in mans.items()}
    bbs = {i: (m.bounding_box() if m is not None and not m.is_empty() else None) for i, m in mans.items()}
    absorbed = {}
    for i in leaf_idxs:
        vi, mi, bi = vols[i], mans[i], bbs[i]
        if mi is None or vi <= 1e-9 or bi is None:
            continue
        hits = []
        for j in range(len(kids)):
            if j == i or mans[j] is None or bbs[j] is None or vols[j] <= vi:
                continue
            if not _bbox_overlap(bi, bbs[j]):
                continue
            ov = (mi ^ mans[j]).volume()
            frac = ov / vi
            if frac >= max_other_frac:
                hits.append((j, frac))
        if len(hits) == 1 and hits[0][1] >= min_frac and kids[hits[0][0]][0] == "s":
            absorbed[i] = hits[0][0]
    if not absorbed:
        return list(kids)
    grouped = collections.defaultdict(list)
    for src, dst in absorbed.items():
        grouped[dst].append(src)
    out = []
    for i, k in enumerate(kids):
        if i in absorbed:
            continue
        if i in grouped:
            out.append(("u", [kids[s] for s in grouped[i]] + [k]))
        else:
            out.append(k)
    return out


def decompose_components(model, per_span=PER_SPAN, eval_cache=None):
    """Generically decompose model.tree into logical component expressions.

    Rules (category-agnostic, zero hard-coded IDs or coordinates):
      - Unwrap single-child UNION wrappers.
      - Push ancestor SUB ('d') cutters distributively into UNION children using evaluated
        Manifold bounding-box overlap (not control-net phantom bboxes).
      - Stop descending at SUB ('d') boundaries (unless its body is a composite UNION of
        nested groups with > 6 metal items), at small UNION leaves (<= 3 metal items), and
        at disjoint multi-item single-metal leaf arrays (>= 4 items, shells == metal count).
      - Inside mixed UNION nodes, pair standalone single-metal leaves that overlap a unique
        larger sibling by >= 25% of their volume.

    Returns list of {"name", "path", "expr", "metal_count", "cutter_count", "anc_cutters", "is_array"}.
    """
    if not AVAILABLE or not getattr(model, "tree", None):
        return []
    surf_cache = {} if eval_cache is None else eval_cache

    def eval_man(e):
        m, _, _ = _eval_expr_manifold(model, e, per_span=per_span, salt=0, surf_cache=surf_cache)
        return m

    def eval_bb(e):
        m = eval_man(e)
        return m.bounding_box() if m is not None and not m.is_empty() else None

    def apply_anc(node, anc_list):
        if not anc_list:
            return node, 0
        nbb = eval_bb(node)
        if nbb is None:
            return node, 0
        active = []
        for c_expr, c_bb in anc_list:
            if c_bb is not None and _bbox_overlap(nbb, c_bb):
                active.append(c_expr)
        if not active:
            return node, 0
        cut_e = active[0] if len(active) == 1 else ("u", active)
        return ("d", node, cut_e), len(active)

    specs = []

    def walk(node, path, anc_list):
        if node is None:
            return
        op = node[0]
        mc = _expr_metal_count(node)
        if mc == 0:
            return
        if op == "u":
            kids = [k for k in node[1] if k is not None and _expr_metal_count(k) > 0]
            if not kids:
                return
            if len(kids) == 1:
                walk(kids[0], f"{path}/u0", anc_list)
                return
            if mc <= 3:
                full, n_anc = apply_anc(node, anc_list)
                specs.append((path, full, mc, _expr_cutter_count(full), n_anc, False))
                return
            if mc >= 4 and _expr_all_single_metal_leaves(node):
                m_arr = eval_man(node)
                if m_arr is not None and not m_arr.is_empty() and len(m_arr.decompose()) == mc:
                    full, n_anc = apply_anc(node, anc_list)
                    specs.append((path, full, mc, _expr_cutter_count(full), n_anc, True))
                    return
            # Mixed or composite UNION: pair heavily overlapping standalone leaves, then descend
            paired = _pair_overlapping_leaves(kids, eval_man)
            for idx, k in enumerate(paired):
                kpath = f"{path}/c{idx}"
                if k[0] == "u" and len(k[1]) == 2 and all(x[0] == "s" for x in k[1]):
                    # Newly paired (e.g., cap + shaft) or existing 2-leaf UNION stays together
                    full, n_anc = apply_anc(k, anc_list)
                    specs.append((kpath, full, _expr_metal_count(k), _expr_cutter_count(full), n_anc, False))
                else:
                    walk(k, kpath, anc_list)
            return
        if op == "d":
            body, cut = node[1], node[2]
            if (body[0] == "u" and mc > 6
                    and any(k is not None and k[0] in ("u", "d") for k in body[1])):
                new_cuts = list(cut[1]) if cut[0] == "u" else [cut]
                new_anc = list(anc_list) + [(c, eval_bb(c)) for c in new_cuts if c is not None]
                for idx, k in enumerate(body[1]):
                    if k is not None and _expr_metal_count(k) > 0:
                        walk(k, f"{path}/a/u{idx}", new_anc)
                return
            full, n_anc = apply_anc(node, anc_list)
            specs.append((path, full, mc, _expr_cutter_count(full), n_anc, False))
            return
        # Single leaf solid ("s")
        full, n_anc = apply_anc(node, anc_list)
        specs.append((path, full, mc, _expr_cutter_count(full), n_anc, False))

    for n, top in enumerate(model.tree):
        walk(top, f"t{n}", [])

    out = []
    for idx, (path, expr, mc, cc, n_anc, is_arr) in enumerate(specs, 1):
        out.append({
            "name": f"Component_{idx:02d}",
            "path": path,
            "expr": expr,
            "metal_count": mc,
            "cutter_count": cc,
            "anc_cutters": n_anc,
            "is_array": is_arr,
        })
    return out


def _build_piece_parts(piece, surfs, refine):
    me = piece.to_mesh64()
    P = np.asarray(me.vert_properties, float)
    T = np.asarray(me.tri_verts, np.int64)
    pid = _pids(len(P), me.merge_from_vert, me.merge_to_vert)
    ri = np.asarray(me.run_index, np.int64)
    ro = np.asarray(me.run_original_id, np.int64)
    tsid = np.zeros(len(T), np.int64)
    for r in range(len(ro)):
        tsid[ri[r] // 3:ri[r + 1] // 3] = ro[r]
    return build_brep(P, T, pid, tsid, surfs, refine)


def cut_components(model, per_span=PER_SPAN, progress=None, refine=True):
    """Build logical closed component Breps (with Stage A render meshes and Stage B tolerances)
    for the Metal_Components layer without unioning overlapping sub-assemblies together."""
    if not AVAILABLE or not getattr(model, "tree", None):
        return []
    eval_cache = {}
    specs = decompose_components(model, per_span=per_span, eval_cache=eval_cache)
    m_comp = copy.copy(model)
    m_comp.items = list(model.items)
    meta_cache = {}
    for sp in specs:
        sp["expr"] = _synthesize_3a_expr(m_comp, sp["expr"], eval_cache, meta_cache)
    attempts = [(per_span, 0)]
    for ps_try in (max(per_span * 2, 12), max(per_span * 3, 16)):
        if ps_try > per_span:
            attempts.append((ps_try, 0))
    for s_try in range(1, max(1, TRIES)):
        attempts.append((max(per_span * 2, 12), s_try))

    def _attempt(sp, ps_try, salt_try):
        rec = {
            "name": sp["name"],
            "path": sp["path"],
            "metal_count": sp["metal_count"],
            "cutter_count": sp["cutter_count"],
            "anc_cutters": sp["anc_cutters"],
            "is_array": sp["is_array"],
            "brep": None,
            "ok": False,
            "report": "",
            "stats": {},
            "volume": 0.0,
            "shells": 0,
        }
        man, surfs, dup_drop = _eval_expr_manifold(m_comp, sp["expr"], per_span=ps_try, salt=salt_try, surf_cache=eval_cache)
        if man is None or man.is_empty():
            rec["report"] = "empty solid"
            return [rec], False
        pieces = []
        for piece in man.decompose():
            bb = piece.bounding_box()
            ext = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2], 1e-12)
            if piece.volume() < 1e-9 * ext ** 3 or min(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) < 1e-7 * ext:
                continue
            pieces.append(piece)
        if not pieces:
            rec["report"] = "no non-degenerate shells"
            return [rec], False
        rec["volume"] = float(sum(p.volume() for p in pieces))
        rec["shells"] = len(pieces)
        if len(pieces) == 1:
            parts, st = _build_piece_parts(pieces[0], surfs, refine)
            st["copies"] = dup_drop
            st["per_span"] = ps_try
            brep, ok, log = onbrep.make_brep(*parts)
            missed = []
            if ok and brep is not None:
                rm = rendermesh.attach_from_parts(brep, parts)
                st["render_mesh"] = rm
                missed = rm.get("missed", [])
            rec.update(brep=brep, ok=bool(ok and brep is not None), report=log, stats=st)
            return [rec], bool(rec["ok"] and not missed)
        # Build each shell individually first so _prune_void_shells never drops small (<=4 face) array solids.
        parts_list = []
        tot_st = {"faces": 0, "edges": 0, "vertices": 0, "trims": 0, "copies": dup_drop,
                  "per_span": ps_try, "void_shells_pruned": 0, "mismatch_over_1um": 0, "gap": 0.0}
        for p in pieces:
            pp, pst = _build_piece_parts(p, surfs, refine)
            parts_list.append(pp)
            for k in ("faces", "edges", "vertices", "trims", "void_shells_pruned", "mismatch_over_1um"):
                tot_st[k] += pst.get(k, 0)
            tot_st["gap"] = max(tot_st["gap"], pst.get("gap", 0.0))
        merged = _merge_parts(parts_list)
        brep, ok, log = onbrep.make_brep(*merged, max_fix=max(400, len(merged[5])))
        if ok and brep is not None:
            rm = rendermesh.attach_from_parts(brep, merged)
            tot_st["render_mesh"] = rm
            rec.update(brep=brep, ok=True, report=log, stats=tot_st)
            return [rec], not rm.get("missed")
        # Fallback: emit separate valid closed Breps if combined multi-shell validation fails.
        sub_out = []
        all_clean = True
        for pi, (p, pp) in enumerate(zip(pieces, parts_list), 1):
            sub_brep, sub_ok, sub_log = onbrep.make_brep(*pp)
            sub_st = {"faces": len(pp[7]), "edges": len(pp[4]), "vertices": len(pp[3]),
                      "trims": len(pp[5]), "copies": dup_drop, "per_span": ps_try}
            missed = []
            if sub_ok and sub_brep is not None:
                rm = rendermesh.attach_from_parts(sub_brep, pp)
                sub_st["render_mesh"] = rm
                missed = rm.get("missed", [])
            ok_flag = bool(sub_ok and sub_brep is not None)
            all_clean = all_clean and ok_flag and not missed
            sub_out.append({
                **rec,
                "name": f"{sp['name']}_s{pi}",
                "brep": sub_brep,
                "ok": ok_flag,
                "report": sub_log or log,
                "stats": sub_st,
                "volume": float(p.volume()),
                "shells": 1,
            })
        return sub_out, all_clean

    out = []
    for si, sp in enumerate(specs):
        if progress:
            progress(si, len(specs))
        best_recs, best_ok = None, False
        for ps_try, salt_try in attempts:
            try:
                recs, clean = _attempt(sp, ps_try, salt_try)
            except (CutError, KeyError, ValueError, IndexError) as ex:
                recs = [{
                    "name": sp["name"], "path": sp["path"], "metal_count": sp["metal_count"],
                    "cutter_count": sp["cutter_count"], "anc_cutters": sp["anc_cutters"],
                    "is_array": sp["is_array"], "brep": None, "ok": False,
                    "report": "%s: %s" % (type(ex).__name__, ex), "stats": {}, "volume": 0.0, "shells": 0,
                }]
                clean = False
            if clean:
                best_recs, best_ok = recs, True
                break
            if best_recs is None or sum(r["ok"] for r in recs) > sum(r["ok"] for r in best_recs):
                best_recs = recs
        out.extend(best_recs)
    return out


def apply(model, per_span=PER_SPAN, progress=None, build_components=True):
    """Attach model.nurbs (Final_Solid) and optional model.components (Metal_Components) and note the outcome."""
    if getattr(model, "nurbs", None) is not None or not getattr(model, "tree", None):
        return
    if not AVAILABLE:
        model.notes.append("NURBS polysurfaces need the manifold3d package, version 3 or newer (pip install -U manifold3d)")
        return
    try:
        res = cut(model, per_span, progress)
    except Exception as ex:  # never lose the conversion because this step failed
        model.notes.append(f"the NURBS polysurfaces could not be built ({ex}); the mesh result is in the file")
        return
    for r in res:
        r.pop("parts", None)
    model.nurbs = res
    good = [r for r in res if r["ok"]]
    if not res:
        return
    faces = sum(r["stats"].get("faces", 0) for r in good)
    gap = max([r["stats"].get("gap", 0.0) for r in good] or [0.0])
    p50 = max([r["stats"].get("mismatch_p50", 0.0) for r in good] or [0.0])
    note = (f"Final_Solid: {len(good)} of {len(res)} pieces are closed NURBS polysurfaces ({faces} trimmed faces, "
            f"checked valid by openNURBS, median edge mismatch {p50:.2e} mm, max {max(gap, 1e-6):.2g} mm) on the layer 'Final_Solid'")
    copies = max([r["stats"].get("copies", 0) for r in res] or [0.0])
    if copies:
        note += f"; {copies} shapes that are copies lying on their original were joined as one"
    if len(good) < len(res):
        note += f"; {len(res) - len(good)} pieces could not be built as NURBS"
    model.notes.append(note)
    if build_components:
        try:
            comps = cut_components(model, per_span=per_span)
        except Exception as ex:
            model.notes.append(f"Metal_Components could not be built ({ex}); keeping untrimmed input surfaces")
            return
        good_c = [c for c in comps if c["ok"]]
        if good_c:
            model.components = comps
            c_faces = sum(c["stats"].get("faces", 0) for c in good_c)
            c_shells = sum(c.get("shells", 1) for c in good_c)
            model.notes.append(
                f"Metal_Components: {len(good_c)} of {len(comps)} editable component Breps "
                f"({c_shells} closed shells, {c_faces} trimmed faces) on hidden layer 'Metal_Components'"
            )
