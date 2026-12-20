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

import ctypes

import numpy as np
import rhino3dm

from . import onbrep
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


def _refine(surfs, node_pid, node_sid, node_uv, node_lock, prim, skip, X, gaps=None):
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


def build_brep(P, T, pid, tsid, surfs, refine=True, _pass=0):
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
    if _pass == 0:  # later rounds start from (u, v) that were already checked
        _mend_uv(P, T, tsid, surfs, UV)
    for s in sids:
        sf = surfs[int(s)]
        m = tsid == s
        uv = UV[m]
        for x in (0, 1):
            e = 1e-9 * sf.range[x]
            uv[:, :, x][np.abs(uv[:, :, x] - sf.lo[x]) < e] = sf.lo[x]
            uv[:, :, x][np.abs(uv[:, :, x] - sf.hi[x]) < e] = sf.hi[x]
        for x in (0, 1):
            if not sf.seam[x]:
                continue
            # a triangle with corners on both sides of the seam: the corners on the wrong side are
            # really on the seam itself, seen from this triangle's side
            vals = uv[:, :, x]
            strad = np.ptp(vals, axis=1) > 0.5 * sf.range[x]
            if strad.any():
                vs_ = vals[strad]
                dist = np.minimum(vs_ - sf.lo[x], sf.hi[x] - vs_)
                mid = sf.lo[x] + 0.5 * sf.range[x]
                hi_side = vs_[np.arange(len(vs_)), dist.argmax(axis=1)] > mid
                wrong = (vs_ > mid) != hi_side[:, None]
                vs_[wrong] = np.where(hi_side, sf.hi[x], sf.lo[x])[:, None].repeat(3, 1)[wrong]
                vals[strad] = vs_
                stats_straddle[0] += int(strad.sum())
        pole, free = POLE[m], FREE[m]
        for side, x, val in (("W", 0, sf.lo[0]), ("E", 0, sf.hi[0]), ("S", 1, sf.lo[1]), ("N", 1, sf.hi[1])):
            if sf.pole[side]:
                at = uv[:, :, x] == val
                pole |= at
                free[at] = 1 - x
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
        d, k, w = _refine(surfs, node_pid, node_sid, node_uv, node_lock, prim, pole_pids, Xp, gap_at)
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
        return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1)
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
            return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1)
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
                return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1)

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
    face_comp = []  # per face: the component of triangles it came from (for its render mesh)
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
                return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1)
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
                            return build_brep(P2, T, remap[pid], tsid, surfs, refine, _pass + 1)
                    if len(uv2) < 2:
                        pp = t["path"]
                        raise CutError("trim shrinks to a point: path %s len3d %s uv %s lo %s hi %s seam %s pole %s nodes %s"
                                       % (pp, [float(np.linalg.norm(Xp[pp[i]] - Xp[pp[i + 1]])) for i in range(len(pp) - 1)], uv.tolist(),
                                          sf.lo, sf.hi, sf.seam, sf.pole,
                                          [[(nd, int(node_sid[nd]), node_uv[nd].tolist(), node_lock[nd].tolist()) for s_ in prim.get(q_, {}).values() for nd in s_] for q_ in pp]))
                    iso = onbrep.NOT_ISO
                    for x, (w_, e_, mid) in ((0, (onbrep.W_ISO, onbrep.E_ISO, onbrep.X_ISO)),
                                             (1, (onbrep.S_ISO, onbrep.N_ISO, onbrep.Y_ISO))):
                        if np.ptp(uv2[:, x]) <= 1e-12 * sf.range[x]:
                            val = uv2[0, x]
                            uv2 = uv2.copy()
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
                    face_of[ti] = fi
                    ti_list.append(ti)
                loops.append((ti_list, onbrep.OUTER if n_l == 0 else onbrep.INNER, fi))
                li_list.append(li)
            if not li_list:
                continue  # a sliver: nothing was written for it
            faces.append((li_list, srf_ix[sid], comp_area[cmp_] < 0))
            face_comp.append(int(cmp_))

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
    stats.update(faces=len(faces), edges=len(edges), vertices=len(verts), trims=len(trims))
    # every face gets the triangles of its component as render mesh (a component cut into several faces
    # shares them: the same triangles twice draw the same picture)
    stats["render"] = [Xp[PT[comp == c]].reshape(-1, 3) for c in face_comp]
    parts = (c2, c3, srf, [tuple(v) for v in verts], [tuple(e) for e in edges], trims, loops, faces)
    return parts, stats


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



def _set_render_meshes(brep, tris):
    """Give every face the triangles it came from as its render mesh, so Rhino shades the file at once."""
    try:
        if not tris or len(tris) != len(brep.Faces):
            return
        for fc, xyz in zip(brep.Faces, tris):
            if xyz is None or not len(xyz):
                continue
            # weld the corners of the face's own triangles, so the shading is smooth across the face
            u, inv = np.unique(np.round(xyz, 7), axis=0, return_inverse=True)
            inv = inv.reshape(-1, 3)
            if not ((inv[:, 0] != inv[:, 1]) & (inv[:, 1] != inv[:, 2]) & (inv[:, 0] != inv[:, 2])).any():
                # a face smaller than the rounding: keep its corners as they are, so that it still has a
                # mesh (a viewer takes a Brep with a face without one as not meshed at all)
                u, inv = np.unique(xyz, axis=0, return_inverse=True)
            inv = inv.ravel()
            m = rhino3dm.Mesh()
            for x, y, z in u.tolist():
                m.Vertices.Add(x, y, z)
            for a, b, c in inv.reshape(-1, 3).tolist():
                if a != b and b != c and a != c:
                    m.Faces.AddFace(a, b, c)
            m.Normals.ComputeNormals()
            if fc.SetMesh(m, rhino3dm.MeshType.Render):
                # the face now owns the mesh; the Python wrapper must never free it too (double free
                # corrupts the heap), so it is leaked on purpose
                ctypes.pythonapi.Py_IncRef(ctypes.py_object(m))
    except Exception:
        pass  # only a display aid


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


def _cut_top(model, n, top, per_span, refine, salt):
    """Evaluate one top-level expression of model.tree; each closed piece -> a record."""
    surfs = {}
    copies = [0]

    def leaf(idx):
        try:
            sf = Surf(model.items[idx], per_span, turn=idx + 1 + 13 * salt)
            man = sf.manifold()
        except NotSolid:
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

    out = []
    man = build(top)
    if man is None or man.is_empty():
        return out
    for piece in man.decompose():
        # a leftover with no thickness (where two shapes meet in the symmetry plane): nothing to model
        bb = piece.bounding_box()
        ext = max(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2], 1e-12)
        if piece.volume() < 1e-9 * ext ** 3 or min(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) < 1e-7 * ext:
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
            parts, st = build_brep(P, T, pid, tsid, surfs, refine)
            st["copies"] = copies[0]
            rec["stats"] = st
            brep, ok, log = onbrep.make_brep(*parts)
            rec.update(brep=brep, ok=bool(ok and brep is not None), report=log)
            if rec["ok"]:
                _set_render_meshes(brep, st.pop("render", None))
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


def cut(model, per_span=PER_SPAN, progress=None, refine=True, tries=TRIES):
    """Evaluate model.tree. -> list of {"top", "brep", "ok", "report", "stats"} (one per closed piece).

    A top-level shape with a piece that fails is built again with every seam moved to other places
    (a seam that crosses a cut at a bad spot is the usual cause); the attempt with most good pieces wins."""
    if not AVAILABLE or not getattr(model, "tree", None):
        return []
    out = []
    for n, top in enumerate(model.tree):
        if progress:
            progress(n, len(model.tree))
        best = None
        for salt in range(max(1, tries)):
            recs = _cut_top(model, n, top, per_span, refine, salt)
            bad = sum(1 for r in recs if not r["ok"])
            if best is None or bad < best[0]:
                best = (bad, recs)
            if not bad:
                break
        out.extend(best[1])
    return out


def apply(model, per_span=PER_SPAN, progress=None):
    """Attach model.nurbs (the cut design as NURBS polysurfaces) and explain the outcome in model.notes."""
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
    note = (f"NURBS result: {len(good)} of {len(res)} pieces are closed NURBS polysurfaces ({faces} trimmed faces, "
            f"checked valid by openNURBS, edges within {max(gap, 1e-6):.1g} mm) on the layer 'NURBS result'")
    copies = max([r["stats"].get("copies", 0) for r in res] or [0])
    if copies:
        note += f"; {copies} shapes that are copies lying on their original were joined as one"
    if len(good) < len(res):
        note += f"; {len(res) - len(good)} pieces could not be built as NURBS and are only in the mesh on the layer 'Cut result'"
    model.notes.append(note)
