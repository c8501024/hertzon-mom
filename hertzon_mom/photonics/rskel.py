"""Direct solver for the cells of a waveguide circuit: recursive skeletonisation (Martinsson and Rokhlin 2005, Ho and Ying 2016).

Light leaves a group of cells through few degrees of freedom. An interpolative decomposition finds unknowns (the skeleton)
that stand for all others of the group towards the rest; the others are eliminated. The skeletons of neighbouring groups form
the next group, up to a small dense matrix. The matrix is symmetric, so rows and columns share the skeleton. The factors
are accurate to TOL, in single precision, and serve as preconditioner for the exact matrix. Equal groups (straight guides) are factorised once.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
from scipy import linalg as sl
from threadpoolctl import threadpool_limits


@nb.njit(nogil=True, fastmath=True, cache=True)
def entries(ci, fi, cj, fj, ij, cut, root, layer, R, K, sx, sy, near, index, reach):
    """Block -r_i (R_i' K R_j + near) r_j + 1 of the matrix for the unknowns (cell, function)."""
    nf = K.shape[2]
    out = np.empty((len(ci), len(cj)), np.complex64)
    for p in range(len(ci)):
        a, f = ci[p], fi[p]
        ka = cut[a]
        for q in range(len(cj)):
            b, g = cj[q], fj[q]
            kb = cut[b]
            dm, dn = ij[a, 0] - ij[b, 0], ij[a, 1] - ij[b, 1]
            m, n = abs(dm), abs(dn)
            v = 0j
            if ka < 0 and kb < 0:
                v += K[m, n, f, g]
                if (dm < 0 and sx[f, g] < 0) != (dn < 0 and sy[f, g] < 0):
                    v = -v
            else:
                for s in range(nf):
                    u = R[ka, s, f]
                    if u == 0:
                        continue
                    for t in range(nf):
                        w = R[kb, t, g]
                        if w == 0:
                            continue
                        x = K[m, n, s, t] * (u * w)
                        if (dm < 0 and sx[s, t] < 0) != (dn < 0 and sy[s, t] < 0):
                            x = -x
                        v += x
                if m <= reach and n <= reach:
                    i = index[a, dm + reach, dn + reach]
                    if i >= 0:
                        v += near[i, f, g]
            v = -v * root[a, layer[f]] * root[b, layer[g]]
            if a == b and f == g:
                v += 1
            out[p, q] = v
    return out


FAR = 60                # distant cells that stand for all of them when a group is compressed


class Factor:
    """LU factors whose solution is safe in several threads at once (LAPACK's getrs shifts the shared pivots)."""

    def __init__(self, A):
        self.lu, piv = sl.lu_factor(A, overwrite_a=True, check_finite=False)
        self.order = np.arange(len(piv))
        for i, p in enumerate(piv):
            self.order[[i, p]] = self.order[[p, i]]

    def solve(self, b):
        y = sl.solve_triangular(self.lu, b[self.order], lower=True, unit_diagonal=True, check_finite=False)
        return sl.solve_triangular(self.lu, y, check_finite=False)


class Node:
    __slots__ = ("all", "skel", "S", "R", "T", "lu", "Xrs", "D", "key")


class Skeleton:
    """Factorisation of the matrix given by ENTRY(rows, cols) for unknowns in the cells IJ with NF functions each."""

    def __init__(self, entry, ij, nf, tags, tol=1e-4, leaf=8, workers=4, dense=1500):
        self.n, self.levels, self.workers = len(ij) * nf, [], workers
        self.nf, self.entry, self.tol, self.ij = nf, entry, tol, ij
        self.lookup = np.full(ij.max(0) + 1, -1, np.int64)
        self.lookup[tuple(ij.T)] = np.arange(len(ij))
        self.tags = tags
        size, active = leaf, {}
        for key, cells in _groups(ij // size):
            active[key] = (self._dofs(cells), None, cells)
        self.reused = 0
        with threadpool_limits(1, "blas"), ThreadPoolExecutor(workers) as pool:
            while len(active) > 1 and sum(len(v[0]) for v in active.values()) > dense:
                cache, first, keys = {}, {}, list(active)
                for key in keys:
                    name = self._name(key, size, active[key])
                    first.setdefault(name, key)
                    cache[key] = name
                todo = list(first.items())
                done = dict(zip([n for n, _ in todo],
                                pool.map(lambda t: self._eliminate(t[1], size, active[t[1]]), todo)))
                level, nxt = [], {}
                for key in keys:
                    made, (idx, _, cells) = done[cache[key]], active[key]
                    node = Node()
                    node.all = idx
                    node.S, node.R, node.T, node.lu, node.Xrs, node.D = made
                    node.skel = idx[node.S]
                    node.key = cache[key]
                    level.append(node)
                    nxt.setdefault((key[0] // 2, key[1] // 2), []).append((node, cells))
                self.reused += len(keys) - len(todo)
                self.levels.append(level)
                active = {}
                for key, parts in nxt.items():
                    active[key] = (np.concatenate([p.skel for p, _ in parts]), [p for p, _ in parts],
                                   np.concatenate([c for _, c in parts]))
                size *= 2
        self.top = np.concatenate([v[0] for v in active.values()])
        A = self.entry(self.top, self.top)
        at = 0
        for idx, parts, _ in active.values():
            if parts:
                for p in parts:
                    k = len(p.skel)
                    A[at:at + k, at:at + k] = p.D
                    at += k
            else:
                at += len(idx)
        self.lu = Factor(A)

    def _dofs(self, cells):
        return (np.asarray(cells)[:, None] * self.nf + np.arange(self.nf)).ravel()

    def _ring(self, key, size, width):
        """The filled cells within WIDTH of the group, without its own."""
        lo = np.array(key) * size
        a, b = np.maximum(lo - width, 0), np.minimum(lo + size + width, self.lookup.shape)
        part = self.lookup[a[0]:b[0], a[1]:b[1]].copy()
        own = np.maximum(lo - a, 0)
        part[own[0]:own[0] + size, own[1]:own[1] + size] = -1
        return part[part >= 0]

    def _name(self, key, size, item):
        """Equal names: equal cells in the group and next to it, at the same places."""
        idx, parts, cells = item
        lo = np.array(key) * size
        ring = self._ring(key, size, 4)
        both = np.concatenate([cells, ring])
        rel = self.ij[both] - lo
        o = np.lexsort(rel.T)
        own = tuple(p.key for p in parts) if parts else ()
        head = (rel[o].tobytes(), self.tags[both][o].tobytes())
        return hash((size, own, *head, idx.size if parts else 0))

    def _eliminate(self, key, size, item):
        idx, parts, _ = item
        if parts is None:
            D = self.entry(idx, idx)
        else:
            D = self.entry(idx, idx)
            at = 0
            for p in parts:
                k = len(p.skel)
                D[at:at + k, at:at + k] = p.D
                at += k
        near = self._ring(key, size, 3)
        rng = np.random.default_rng(1)
        far = np.setdiff1d(self._ring(key, size, 10 ** 6), near)
        if len(far) > FAR:                       # the nearer ones of the far cells more often
            r = np.hypot(*(self.ij[far] - (np.array(key) + 0.5) * size).T)
            p = 1 / r ** 2
            far = rng.choice(far, FAR, replace=False, p=p / p.sum())
        rows = self._dofs(np.concatenate([near, far]))
        B = self.entry(rows, idx)
        n = len(idx)
        ell = min(n, max(120, n // 4))
        while True:
            ell = n if ell + 20 > n else ell
            Y = rng.standard_normal((ell + 10, len(rows)), np.float32) @ B if ell + 10 < len(rows) else B
            _, Rq, piv = sl.qr(Y, mode="economic", pivoting=True, check_finite=False)
            diag = np.abs(Rq.diagonal())
            rank = int(np.sum(diag > self.tol * diag[0]))
            if rank < ell - 15 or ell >= n:
                break
            ell = min(n, 2 * ell)
        S, R = piv[:rank], piv[rank:]
        T = sl.solve_triangular(Rq[:rank, :rank], Rq[:rank, rank:], check_finite=False)
        Dsr, Dss = D[np.ix_(S, R)], D[np.ix_(S, S)]
        Xsr = Dsr - Dss @ T
        Xrr = D[np.ix_(R, R)] - T.T @ Dsr - Xsr.T @ T
        lu = Factor(Xrr) if len(R) else None
        if len(R):
            Dss = Dss - Xsr @ lu.solve(Xsr.T)
        return S, R, T, lu, Xsr.T, Dss

    def solve(self, b):
        """Approximate solution for a vector or the columns of a matrix. The groups of a level are independent."""
        x = np.array(b, np.complex64)

        def up(p):
            if len(p.R):
                s, r = p.skel, p.all[p.R]
                xs, xr = x[s], x[r]
                xr -= p.T.T @ xs
                x[r] = xr
                x[s] = xs - p.Xrs.T @ p.lu.solve(xr)

        def down(p):
            if len(p.R):
                s, r = p.skel, p.all[p.R]
                xs = x[s]
                xr = p.lu.solve(x[r] - p.Xrs @ xs)
                x[r] = xr
                x[s] = xs - p.T @ xr

        with threadpool_limits(1, "blas"), ThreadPoolExecutor(self.workers) as pool:
            for level in self.levels:
                list(pool.map(up, level))
            x[self.top] = self.lu.solve(x[self.top])
            for level in reversed(self.levels):
                list(pool.map(down, level))
        return x


def _groups(boxes):
    order = np.lexsort(boxes.T[::-1])
    b = boxes[order]
    cuts = np.flatnonzero((np.diff(b, axis=0) != 0).any(1)) + 1
    for part in np.split(order, cuts):
        yield tuple(int(v) for v in boxes[part[0]]), np.sort(part)
