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

import collections
import copy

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
    if refine:
        parts = _refine_brep_curves(*parts, srf_objs, trim_raw_uv, edge_path, Xp, stats)
    c2, c3, srf, verts, edges, trims, loops, faces = parts
    stats.update(faces=len(faces), edges=len(edges), vertices=len(verts), trims=len(trims))
    parts = (c2, c3, srf, [tuple(v) for v in verts], [tuple(e) for e in edges], trims, loops, faces)
    return parts, stats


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


def _solve_ssi_grouped(sfs_list, s0_idx, s1_idx, uv0_init, uv1_init, X_chord, tau, max_drift, lo0, hi0, lo1, hi1):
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


def _refine_brep_curves(c2, c3, srf, verts, edges, trims, loops, faces, srf_objs, trim_raw_uv, edge_path, Xp, stats):
    """Solve true surface-surface intersections along all edges, fit degree-3 NURBS curves, and set per-edge tolerances."""
    TOL_MIN = 1e-6
    f_of_trim = {ti: fi for fi, (llis, _, _) in enumerate(faces) for li in llis for ti in loops[li][0]}
    vert_max_tol = [TOL_MIN] * len(verts)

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
        P0_s = sf0.eval(U0[:, 0], U0[:, 1])
        P1_s = sf1.eval(U1[:, 0], U1[:, 1])

        raw0, raw1 = trim_raw_uv[t0], trim_raw_uv[t1]
        rev0 = np.linalg.norm(U0[-1] - raw0[0]) + np.linalg.norm(U0[0] - raw0[-1]) < np.linalg.norm(U0[0] - raw0[0]) + np.linalg.norm(U0[-1] - raw0[-1])
        rev1 = np.linalg.norm(U1[-1] - raw1[0]) + np.linalg.norm(U1[0] - raw1[-1]) < np.linalg.norm(U1[0] - raw1[0]) + np.linalg.norm(U1[-1] - raw1[-1])
        U0_t0 = U0[::-1] if rev0 else U0
        P0_t0 = P0_s[::-1] if rev0 else P0_s
        U1_t1 = U1[::-1] if rev1 else U1
        P1_t1 = P1_s[::-1] if rev1 else P1_s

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
            parts, st = build_brep(P, T, pid, tsid, surfs, refine)
            st["copies"] = copies[0]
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
