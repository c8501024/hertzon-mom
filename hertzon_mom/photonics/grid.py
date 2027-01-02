"""The cells of a square grid that the cores fill, and the functions of the cells that a side wall cuts."""
from __future__ import annotations

import numpy as np
import shapely

from .kernel import Basis, poly

SUBS = (6, 10)          # a cut cell is described by 6 x 6 and by 10 x 10 small cells, and extrapolated (error ~ 1 / SUB^2)
REACH = 2               # cells up to this distance from a cut cell are integrated over the small cells


def coverage(shape, x0, y0, d, i, j):
    """Filled part and outward normal of the wall for the cells [x0 + i d, x0 + (i + 1) d] x ..."""
    shapely.prepare(shape)
    xa, ya = x0 + i * d, y0 + j * d
    cells = shapely.box(xa, ya, xa + d, ya + d)
    fill, normal = np.zeros(len(i)), np.zeros((len(i), 2))
    hit = shapely.intersects(shape, cells)
    fill[hit] = shapely.area(shapely.intersection(cells[hit], shape)) / d ** 2
    fill[fill > 1 - 1e-6], fill[fill < 1e-6] = 1, 0
    part = np.flatnonzero((fill > 0) & (fill < 1))
    xa, ya = xa[part], ya[part]

    def side(ax, ay, bx, by):
        lines = shapely.linestrings(np.stack([np.stack([ax, ay], -1), np.stack([bx, by], -1)], 1))
        return shapely.length(shapely.intersection(lines, shape))

    # the outward normals of a closed outline add up to zero: the wall inside the cell follows from the cell's sides
    n = np.stack([side(xa, ya, xa, ya + d) - side(xa + d, ya, xa + d, ya + d),
                  side(xa, ya, xa + d, ya) - side(xa, ya + d, xa + d, ya + d)], 1)
    size = np.hypot(*n.T)
    normal[part] = n / np.where(size > 1e-9 * d, size, 1)[:, None]
    return fill, normal


def extrapolation():
    """Weights of the values with SUBS small cells that cancel the error 1 / SUB^2."""
    a, b = SUBS
    return -a ** 2 / (b ** 2 - a ** 2), b ** 2 / (b ** 2 - a ** 2)


class Cells:
    """The filled cells: position ij, and for the cut ones (cut[c] >= 0) the map R from their functions to the full cell's.

    The functions of a cut cell are the polynomials of the full cell, restricted to the filled part and made orthonormal. Far
    away they act like their projection on the full cell, near by the interaction is integrated over small cells."""

    def __init__(self, shapes, x0, y0, d, nx, ny, funcs):
        i, j = (v.ravel() for v in np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"))
        fills = np.stack([coverage(s, x0, y0, d, i, j)[0] for s in shapes], 1)
        keep = (fills > 1e-4).any(1)
        self.ij = np.stack([i, j], 1)[keep].astype(np.int64)
        self.fill = fills[keep]
        self.funcs, self.d = funcs, d
        nf = len(funcs)
        cut = np.flatnonzero((self.fill < 1).any(1))
        self.cut = np.full(len(self.ij), -1, np.int64)
        self.cut[cut] = np.arange(len(cut))
        self.planes = sorted({(f.px, f.py) for f in funcs})
        self.R = np.zeros((len(cut) + 1, nf, nf))
        self.R[-1] = np.eye(nf)
        self.fine = []
        for sub, weight in zip(SUBS, extrapolation()):
            W, local, far = self._small(shapes, x0, y0, sub, self.ij[cut])
            self.fine.append((sub, weight, W, local))
            self._spread(weight * far)
        self.near = np.zeros((1, nf, nf), complex)
        self.index = np.full((len(self.ij), 2 * REACH + 1, 2 * REACH + 1), -1, np.int64)

    def _small(self, shapes, x0, y0, sub, cells):
        """The functions of the cut cells on SUB x SUB small cells: (values W, last one the full cell; correction on the
        wall [xx, xy, yy]; projection on the full cell), all [cut cell, layer, ...]."""
        s = (np.arange(sub) + 0.5) / sub - 0.5
        px, py = (v.ravel() for v in np.meshgrid(np.arange(sub), np.arange(sub), indexing="ij"))
        V = np.stack([poly(s, -0.5, 0.5, p)[px] * poly(s, -0.5, 0.5, q)[py] for p, q in self.planes], 1) / sub
        lam, U = np.linalg.eigh(V.T @ V)
        V = V @ (U / np.sqrt(lam)) @ U.T                # orthonormal on the small cells as well
        nc, np_, nl = len(cells), len(self.planes), len(shapes)
        W, local = np.zeros((nc + 1, nl, sub * sub, np_)), np.zeros((nc + 1, nl, 3, np_, np_))
        far = np.zeros((nc, nl, np_, np_))
        covered = np.zeros((nc, nl, sub * sub))
        W[-1] = V
        at = np.repeat(cells, sub * sub, 0) * sub + np.tile(np.stack([px, py], 1), (nc, 1))
        for l, shape in enumerate(shapes if nc else ()):
            f, n = coverage(shape, x0, y0, self.d / sub, at[:, 0], at[:, 1])
            f, n = f.reshape(nc, -1), n.reshape(nc, -1, 2)
            G = np.einsum("cs,sa,sb->cab", f, V, V)
            lam, U = np.linalg.eigh(G)
            inv = np.where(lam > 1e-4, 1 / np.sqrt(np.maximum(lam, 1e-4)), 0)
            T = np.einsum("cai,ci,cbi->cab", U, inv, U)
            b = np.einsum("sa,cab->csb", V, T)
            covered[:, l] = f
            W[:-1, l] = b * f[:, :, None]
            for t, (p, q) in enumerate(((0, 0), (0, 1), (1, 1))):
                local[:-1, l, t] = np.einsum("cs,csa,csb->cab", f * (1 - f) * n[..., p] * n[..., q], b, b)
            far[:, l] = G @ T
        if sub == SUBS[0]:
            self.covered = covered                       # filled part of the small cells, for pictures
        return W, local, far

    def _spread(self, far):
        for a, A in enumerate(self.funcs):
            for b, B in enumerate(self.funcs):
                if (A.comp, A.layer, A.order) == (B.comp, B.layer, B.order):
                    self.R[:-1, a, b] += far[:, A.layer, self.planes.index((A.px, A.py)), self.planes.index((B.px, B.py))]

    def correct(self, kernel, K):
        """The difference between the exact near interaction and that of the projections, for all pairs with a cut cell.

        K: table of the kernel, [m, n, a, b]. Sets near[index[c, dm + REACH, dn + REACH]], the block of c and c - (dm, dn)."""
        nf = len(self.funcs)
        if not (self.cut >= 0).any():
            return
        thin = sorted({(f.comp, f.layer, f.order) for f in self.funcs})
        where = {(int(a), int(b)): c for c, (a, b) in enumerate(self.ij)}
        rows, cols, lag, cells = [], [], [], []
        for c, (a, b) in enumerate(self.ij):
            for dm in range(-REACH, REACH + 1):
                for dn in range(-REACH, REACH + 1):
                    o = where.get((int(a) - dm, int(b) - dn))
                    if o is not None and (self.cut[c] >= 0 or self.cut[o] >= 0):
                        self.index[c, dm + REACH, dn + REACH] = len(rows)
                        rows.append(self.cut[c])
                        cols.append(self.cut[o])
                        lag.append((dm, dn))
                        cells.append((c, o))
        rows, cols, lag = np.array(rows), np.array(cols), np.array(lag)
        pos = np.array([thin.index((f.comp, f.layer, f.order)) for f in self.funcs])
        pl = np.array([self.planes.index((f.px, f.py)) for f in self.funcs])
        lay = np.array([t[1] for t in thin])
        out = np.zeros((len(rows), nf, nf), complex)
        for sub, weight, W, local in self.fine:
            small = kernel.small(self.d / sub, [Basis(*t) for t in thin])
            n = sub * (REACH + 1)
            F = np.ascontiguousarray(small.table(n, n).transpose(2, 3, 0, 1)) * weight
            _direct(rows, cols, lag, sub, W, F, small.sign, pos, pl, lay, out)
            own = (lag == 0).all(1)
            for a, A in enumerate(self.funcs):       # averaged field of the small cells on the wall
                for b, B in enumerate(self.funcs):
                    if A.comp < 2 and B.comp < 2 and (A.layer, A.order) == (B.layer, B.order):
                        out[own, a, b] -= weight * local[rows[own], A.layer, A.comp + B.comp, pl[a], pl[b]]
        back = (lag[:, 0] < 0) | ((lag[:, 0] == 0) & (lag[:, 1] < 0))           # reciprocity gives the other order
        to = np.array(cells)[back, 1]
        m, n = lag[back].T
        out[back] = out[self.index[to, REACH - m, REACH - n]].transpose(0, 2, 1)
        self._subtract(rows, cols, lag, kernel, K, out)
        self.near = out

    def slices(self, kernel, K, axis):
        """Near corrections between two equal slices of a straight guide, at the distances 0 .. REACH along AXIS."""
        nc, nf = len(self.ij), len(self.funcs)
        out = np.zeros((REACH + 1, nc, nf, nc, nf), complex)
        if (self.cut < 0).all():
            return out
        ij, cut = self.ij, self.cut
        step = np.zeros(2, np.int64)
        step[axis] = 1
        self.ij = np.concatenate([ij + m * step for m in range(REACH + 1)])
        self.cut = np.tile(cut, REACH + 1)
        index, self.index = self.index, np.full((len(self.ij), 2 * REACH + 1, 2 * REACH + 1), -1, np.int64)
        self.correct(kernel, K)
        for m in range(REACH + 1):
            for i in range(nc):
                for j in range(nc):
                    lag = ij[i] + m * step - ij[j]
                    if np.abs(lag).max() <= REACH:
                        t = self.index[m * nc + i, lag[0] + REACH, lag[1] + REACH]
                        if t >= 0:
                            out[m, i, :, j] = self.near[t]
        self.ij, self.cut, self.index = ij, cut, index
        return out

    def _subtract(self, rows, cols, lag, kernel, K, out):
        nf = len(self.funcs)
        for s in range(0, len(rows), 2000):
            p = slice(s, s + 2000)
            m, n = lag[p].T
            sg = np.where(m[:, None, None] < 0, kernel.sign[0], 1) * np.where(n[:, None, None] < 0, kernel.sign[1], 1)
            out[p] -= self.R[rows[p]].transpose(0, 2, 1) @ (K[np.abs(m), np.abs(n)] * sg) @ self.R[cols[p]]
        return nf


def _direct(rows, cols, lag, sub, W, F, sign, pos, pl, lay, out):
    """Adds the interaction integrated over the small cells for the pairs of cut cells ROWS, COLS. Pairs at the same
    distance share the matrix between the small cells. LAG holds each pair in both orders; one of them is computed."""
    m, n = lag.T
    half = np.flatnonzero((m > 0) | ((m == 0) & (n >= 0)))
    p = np.arange(sub)
    px, py = (v.ravel() for v in np.meshgrid(p, p, indexing="ij"))
    W = W.astype(np.float32)
    ns, np_ = W.shape[2:]
    done = np.zeros((len(rows),) + out.shape[1:], np.complex64)
    groups = {}
    for t in half:
        groups.setdefault(tuple(lag[t]), []).append(t)
    for (dm, dn), pairs in groups.items():
        pairs = np.array(pairs)
        x, y = dm * sub + px[:, None] - px, dn * sub + py[:, None] - py
        near = F[np.abs(x), np.abs(y)].astype(np.complex64)              # [small cell, small cell, a, b]
        for b in range(F.shape[3]):
            right = W[cols[pairs], lay[b]].transpose(1, 0, 2).reshape(ns, -1)
            for a in range(F.shape[2]):
                G = near[:, :, a, b]
                if sign[0, a, b] < 0:
                    G = np.where(x < 0, -G, G)
                if sign[1, a, b] < 0:
                    G = np.where(y < 0, -G, G)
                v = (G.real @ right + 1j * (G.imag @ right)).reshape(ns, len(pairs), np_).transpose(1, 0, 2)
                v = W[rows[pairs], lay[a]].transpose(0, 2, 1) @ v
                fa, fb = np.flatnonzero(pos == a), np.flatnonzero(pos == b)
                done[np.ix_(pairs, fa, fb)] = v[:, pl[fa]][:, :, pl[fb]]
    out[half] += done[half]
