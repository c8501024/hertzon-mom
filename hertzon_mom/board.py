"""Planar metal on a board of finite size: the solver behind boardmodel.BoardModel.

The Green's functions are those of infinite dielectric layers without a ground plane (2.5D). Metal lies on the faces of
the layers, so a ground is a sheet of finite size like any other. Outside the board, a ring of polarisation currents
cancels the layers, which leaves a board that ends at its edge. Unknowns exist on the metal and in the ring only.

- Kernels: Sommerfeld integrals tabulated over the distance; the charge itself and its next images are integrated
  exactly for close pairs (boardkernels).
- Long narrow triangles along the metal edges, where the charge varies fast across the edge and slowly along it, need
  exact integrals over the narrower triangle of a pair (boardfill).
- One pass over the pairs gives the matrix at four frequencies; f * matrix is a cubic in f in between. The matrix is
  symmetric: half of it is stored.
- One factorisation L L^T in single precision serves the whole band: it is the preconditioner of a reduced basis. Every
  step adds the solutions for the few vectors that make up most of the residuals at all frequencies and ports.
- The lowest band starts at zero. There f * matrix has a constant term from the charges, and one with the square of f from
  the magnetic field and what radiates. Currents in closed loops have the second one only, which drowns in the rounding
  errors of the first one below about 100 MHz: they are separated from the others and scaled with 1 / f (Board.split,
  Charges). The loss is a further term, since the depth of the current in the metal is no power of f (Board.terms).
- Ring (thickness of the board << wavelength): the field there is constant over the thickness, so the current, horizontal
  and vertical, is proportional to (eps_r - 1) of each layer (Board.profile). Where two sheets of metal end at the edge of
  the board, the stray field between them changes its direction over the thickness: a narrow skin of the ring there has
  further currents that differ from layer to layer (Board.profiles).
- Vias and ports from sheet to sheet are walls of vertical current that go on in the metal sheets, so that no charge is
  left at their ends. A port may also be a gap in the metal of one sheet with a voltage across it.
- Copper loss from the surface impedance, with the current that grows towards the real edge of the metal (Part.sharpen)
  and flows mostly on the side of a sheet that faces the current of the other ones (Board.face).
- Radiated power from the far field of all currents, those in the metal and the polarisation of the board.
"""
import copy
import functools
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numba as nb
import numpy as np
import scipy.linalg as sla
import shapely
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from threadpoolctl import ThreadpoolController

from . import boardfill as fill
from .boardfill import BLOCK
from .boardkernels import C0, EPS0, MU0, NF, POWERS, SAMPLES, Kernels, Layers
from .symsolve import SymFactor

ETA0 = MU0 * C0
GRID = 1e-9                                      # m, points closer than this are one
PATTERNS = 4                                     # frequencies of a band whose patterns give those in between
KEEP = 1e-8                                      # part of the solutions of a sweep that is left out for power and far field
PIECE = 3e7                                      # bytes of the matrices of some frequencies that one thread works on
ROUND = 2e-7                                     # of the size of the diagonal: errors of a matrix in single precision
NEAR, MID = 2.5, 1.2                             # pairs further apart than this times their size: see boardfill.work
gauss = functools.lru_cache(None)(np.polynomial.legendre.leggauss)
_a, _b, _u, _v = 0.470142064105115, 0.101286507323456, 0.132394152788506, 0.125939180544827  # degree 5
Q7 = np.array([[1 / 3] * 3, [1 - 2 * _a, _a, _a], [_a, 1 - 2 * _a, _a], [_a, _a, 1 - 2 * _a], [1 - 2 * _b, _b, _b],
               [_b, 1 - 2 * _b, _b], [_b, _b, 1 - 2 * _b]])
W7 = np.array([0.225, _u, _u, _u, _v, _v, _v])


# ---- threads and memory ---------------------------------------------------------------------------------------------
_POOL = ThreadPoolExecutor(os.cpu_count() or 1)
_SPARE = []


_controller = functools.lru_cache(None)(ThreadpoolController)


def blas(n):
    """Context in which BLAS uses n threads. OpenBLAS keeps its threads spinning for a while after every product, which
    takes the cores away from the threads of the fill: small products run in one thread, only the factorisation of a
    large matrix in all."""
    return _controller().limit(limits=n, user_api='blas')


def threads(f, *args):
    """Runs f(*args) in as many threads as numba may use; f hands out the pieces of the work itself (boardfill)."""
    for job in [_POOL.submit(f, *args) for _ in range(nb.get_num_threads())]:
        job.result()


def summed(f, shape, dtype, *args):
    """Sum of what the threads of f(*args, array) add to an array of their own."""
    out = [np.zeros(shape, dtype) for _ in range(nb.get_num_threads())]
    for job in [_POOL.submit(f, *args, x) for x in out]:
        job.result()
    for x in out[1:]:
        out[0] += x
    return out[0]


def counter():
    return np.zeros(1, np.int64)


def memory(n, clear=True):
    """n floats (zero), from a board that is gone if there is one: the first use of fresh memory costs more than the
    matrix fill of a small board."""
    k = next((k for k, a in enumerate(_SPARE) if n <= a.size <= 4 * n), None)
    if k is None:
        return np.zeros(n, np.float32)
    a = _SPARE.pop(k)
    if clear:
        threads(fill.clear, a, counter(), n)
    return a


def pieces(n, size):
    """Slices of n things, each of which takes size bytes: some for one thread at a time."""
    step = max(1, int(PIECE // max(size, 1)))
    return [slice(i, min(i + step, n)) for i in range(0, n, step)]


def release(*arrays):
    """Keeps the two latest arrays for the next board."""
    _SPARE[:] = [a for a in arrays if a.nbytes < 3e8] + _SPARE[:2 - min(len(arrays), 2)]


# ---- elements -------------------------------------------------------------------------------------------------------
def moments(r):
    """Second moments xx, xy, yy of points r (n, k, 2)."""
    return np.stack([(r[..., 0] ** 2).sum(1), (r[..., 0] * r[..., 1]).sum(1), (r[..., 1] ** 2).sum(1)], 1)


def halved(P, n):
    """7-point rule on the 2^n parts from halving the longest edge n times: long triangles get compact parts."""
    P = P[:, None]
    for _ in range(n):
        k = np.linalg.norm(P - np.roll(P, -1, 2), axis=3).argmax(2)
        a, b, c = (np.take_along_axis(P, ((k + s) % 3)[..., None, None], 2)[:, :, 0] for s in range(3))
        m = (a + b) / 2
        P = np.concatenate([np.stack([a, m, c], 2), np.stack([m, b, c], 2)], 1)
    return np.einsum('kv,npvd->npkd', Q7, P).reshape(len(P), -1, 2)


class Elements:
    """nt triangles or straight pieces with up to three of n functions each: centroid c, longest side d, height H over
    it, corners P, second moments S, function numbers f (n where there is none), charges g, and the points of a rule
    with 7 and one with 28 points, relative to the centroid."""

    def __init__(self, n, c, d, H, P, S, f, g, few, many, w7, w28):
        self.n, self.nt = n, len(c)
        self.own = n                             # the functions up to here are unknowns of their own, see Board.number
        self.first = self.pulse = 0              # number of the first function and of the first vertical pulse on the board
        self.c, self.d, self.S, self.P, self.g = c, d, S, P, g
        self.fn = np.asarray(f, np.int32)
        r7, r28 = np.zeros((len(c), 2, 8), np.float32), np.zeros((len(c), 2, 32))
        r7[:, :, :7] = (few - c[:, None]).transpose(0, 2, 1)
        r28[:, :, :28] = (many - c[:, None]).transpose(0, 2, 1)
        w = np.zeros(40, np.float32)
        w[:7], w[8:36] = w7, w28
        x = np.concatenate([c[:, None] - P, np.asarray(g)[:, :, None] / 2], 2)  # as in boardfill.work
        self.packed = [np.asarray(x, float).ravel() for x in (c, d, H, P)] + [
            S.astype(np.float32).ravel(), r7.ravel(), r28.astype(np.float32).ravel(), r28.ravel(), self.fn.ravel(),
            x.astype(np.float32).ravel(), w]

    @classmethod
    def pieces(cls, A, B, n=0, f=None, g=None):
        """Straight pieces from A to B."""
        m, l = len(A), np.linalg.norm(B - A, axis=1)
        x, w = gauss(7)
        y = np.concatenate([(x - 3 + 2 * k) / 4 for k in range(4)])
        mean = (A + B) / 2
        on = lambda x: mean[:, None] + x[None, :, None] / 2 * (B - A)[:, None]
        none = np.full((m, 3), n)
        return cls(n, mean, l, np.ones(m), np.repeat(mean[:, None], 3, 1), moments((B - A)[:, None] / np.sqrt(12)),
                   none if f is None else f, np.zeros((m, 3)) if g is None else g, on(x), on(y), w / 2,
                   np.tile(w / 8, 4))

    def currents(self, C):
        """Integral of the current (x, y) and half the charge on every triangle for coefficients C (rows: all functions
        and pulses of the board, one column per solution): three arrays (triangles, columns)."""
        x = np.concatenate([C[self.first:self.first + self.n], np.zeros((1, C.shape[1]))])[self.fn]
        x = x * self.g[:, :, None] / 2
        a = self.c[:, None] - self.P
        return (x * a[:, :, 0, None]).sum(1), (x * a[:, :, 1, None]).sum(1), x.sum(1)


class Star:
    """The metal around a via on one sheet: flat triangles from its centre to a polygon with as many corners, at any
    distance. They carry the usual functions of large triangles, and one more function per side of the via, whose current
    flows in from there and thins out with the distance. A web of small triangles in them serves for the integrals.

    centre: number of a vertex, web (lines around the via, corners): vertices, the first line is the side of the via, the
    last one the polygon. mid (lines - 1, corners): a vertex in the middle of every mesh of the web, where its four
    triangles meet. A current that spreads from a via gets 6 % too much energy from this with eight corners and lines 2.5
    times as far out as the last one, but 13 % with the same number of triangles in meshes cut along one diagonal.
    cut: number of the first cut (Part) of the via, None where it does not touch the sheet."""

    def __init__(self, centre, web, mid, cut=None):
        self.centre, self.web, self.mid, self.cut = centre, web, mid, cut
        self.next = np.roll(np.arange(web.shape[1]), -1)

    def meshes(self):
        """Corners of the meshes of the web, (lines - 1, corners) each, so that they and the middle make the triangles
        (corner, next one, middle)."""
        w, k = self.web, self.next
        return w[:-1], w[1:], w[1:, k], w[:-1, k]

    def triangles(self):
        a, w = self.meshes(), self.web[0]
        inside = np.stack([np.full(len(w), self.centre), w, w[self.next]], 1)
        return np.concatenate([inside] + [np.stack([x, y, self.mid], 2).reshape(-1, 3) for x, y in zip(a, a[1:] + a[:1])])

    def edges(self):
        """The edges inside the polygon but for the sides of the via, from and to, (., corners) each: the lines from the
        centre to the corners, the lines around the via, those from the corners of every mesh to its middle."""
        w, k = self.web, self.next
        out = np.concatenate([np.broadcast_to(self.centre, (1, len(k))), w])
        return [(out[:-1], out[1:]), (w[1:-1], w[1:-1, k]), *((x, self.mid) for x in self.meshes())]

    def shares(self, v, side, first, half):
        """Shares of unknowns and of the currents over the cuts in the functions of the web, two lists of (functions,
        numbers, shares), and a third one for currents that turn around the middle of the meshes, see Part.combine.

        side(a, b): function of the edge from the vertex a to b, and 1 where its current flows to the right. The unknowns
        are the functions of the sides of the polygon and, from number first on, the current over the lines from the centre
        to the corners, 1 A / m. half: number of the half functions (outside, inside of the via) of its sides."""
        w, c, k, i = self.web, v[self.centre], self.next, np.arange(len(self.next))
        T, out, turns = [], [], []
        put = lambda to, f, n, x: to.append([np.broadcast_to(y, f.shape).ravel() for y in (f, n, x)])
        length = lambda a, b: np.linalg.norm(v[b] - v[a], axis=-1)
        cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        area = lambda a, b, c: cross(v[b] - v[a], v[c] - v[a]) / 2
        within = area(self.centre, w, w[:, k])   # of every sector up to every line
        tip, long = v[w[-1]], length(self.centre, w[-1])
        edge, right = side(w[-1], w[-1, k])

        def large(a, b, f, sign):
            """The functions of the large triangles over the edges from a to b with the functions f."""
            d, m = v[b] - v[a], (v[a] + v[b]) / 2
            # current to the right for the function of a side of length l opposite to p
            flow = lambda p, l: sign * l / (2 * within[-1]) * cross(m - p, d) / length(a, b)
            put(T, f, edge, right * flow(c, length(w[-1], w[-1, k])))
            put(T, f, first + i, -flow(tip[k], long))
            put(T, f, first + k, flow(tip, long[k]))

        lines, rings, *spokes = [(a, b, *side(a, b)) for a, b in self.edges()]
        put(T, lines[2], first + i, -lines[3])
        for x in (rings, *spokes):
            large(*x)
        a, b = w[0], w[0, k]
        if self.cut is None:
            large(a, b, *side(a, b))
            return T, out, turns
        # 1 A leaves the metal over a side of the via: the charge density is the same all over the large triangle
        share, n = within / within[-1], self.cut + i
        a_, b_, f, s = rings
        put(out, f, n, (share[1:-1] - 1) * s / length(a_, b_))
        # what comes through the inner side of a mesh parts evenly, plus a current around its middle, see Part.combine
        p = self.meshes()
        t = [area(x, y, self.mid) / within[-1] for x, y in zip(p, p[1:] + p[:1])]
        even = (share[:-1] - 1 + t[3]) / 2
        for (a_, b_, f, s), flow in zip(spokes, (even, even + t[0], -even - t[2], -even)):
            put(out, f, n, flow * s / length(a_, b_))
            put(turns, f, np.arange(f.size).reshape(f.shape), s / length(a_, b_))
        for f, sign, y in zip(half(a, b), (-1, 1), (1 - share[0], share[0])):
            put(out, f, n, y / length(a, b))
            large(a, b, f, sign)
        return T, out, turns


class Part(Elements):
    """Triangles (vertices v, corners t) with their edge functions: per triangle up to three functions f with charge g
    (vector amplitude g / 2).

    open: boundary edges carry half functions, their line charge sits on the boundary (rim, elements of their own).
    cuts: segments (a, b, into) where vertical currents join the sheet: every mesh edge there gets a half function on
    each side (numbered last, current density 1 out of the triangle), half has their edges, segments and sides.
    rows: (region, width) of the narrow rows of triangles along the edges of the metal, see sharpen. stars: see Star.

    The unknowns of the part are the functions up to `own`, the functions of the large triangles in the stars that lie on the
    lines from the centre, and the currents across the cuts elsewhere. T: shares of the unknowns in all functions,
    out: the functions for a current of 1 A that leaves the metal across each of the cuts."""

    def __init__(self, v, t, open=False, cuts=(), rows=(), stars=()):
        c = v[t].mean(1)
        t = t[np.argsort(np.round(c[:, 0] / 3e-3) * 1e3 + c[:, 1])]  # neighbours close in memory
        self.v, self.t, self.cuts, self.rows, self.stars = v, t, cuts, rows, stars
        P, n = v[t], len(t)
        d = P[:, 1:] - P[:, :1]
        self.area = (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]) / 2
        cen = P.mean(1)
        s = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1)
        a, b = t[:, [1, 2, 0]], t[:, [2, 0, 1]]
        e = np.minimum(a, b) * len(v) + np.maximum(a, b)
        le = np.linalg.norm(v[a] - v[b], axis=2)
        key, first, inv, cnt = np.unique(e.ravel(), return_index=True, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        find = lambda a, b: np.searchsorted(key, np.minimum(a, b) * len(v) + np.maximum(a, b))
        A, B = v[a.ravel()[first]], v[b.ravel()[first]]
        cut = np.full(len(cnt), -1)
        for k, (x, y, _) in enumerate(cuts):
            u = np.subtract(y, x)
            L = np.linalg.norm(u)
            r = np.stack([A, B]) - x
            q = r @ u / L
            on = (abs(r[..., 0] * u[1] - r[..., 1] * u[0]) < 5 * GRID * L) & (q > -5 * GRID) & (q < L + 5 * GRID)
            cut[on.all(0)] = k
        inside = np.zeros(len(key), bool)
        for x in stars:
            for a_, b_ in x.edges():
                inside[find(a_, b_)] = True
        keep = (cut < 0) & (True if open else cnt == 2)
        k, more = np.flatnonzero(keep & ~inside), np.flatnonzero(keep & inside)
        own, nf = len(k), len(k) + len(more)
        num = np.full(len(cnt), nf)
        num[k[np.argsort(first[k])]] = np.arange(own)
        num[more] = own + np.arange(len(more))
        sign = np.where(first[inv] == np.arange(3 * n), 1.0, -1.0).reshape(n, 3)
        f = num[inv].reshape(n, 3)
        g = np.where(f < nf, sign * le, 0)
        total = nf
        h = np.flatnonzero(cut[inv] >= 0)
        if len(h):
            i, j = h // 3, h % 3
            into = np.array([c[2] for c in cuts])[cut[inv[h]]]
            inner = ((cen[i] - v[a[i, j]]) * into).sum(1) > 0
            self.half = dict(edge=inv[h], cut=cut[inv[h]], inner=inner, le=le[i, j], A=v[a[i, j]], B=v[b[i, j]])
            total += len(h)
            f[f == nf] = total
            f[i, j] = nf + np.arange(len(h))
            g[i, j] = le[i, j]
        self.weight = np.ones(n)
        super().__init__(total, cen, s, 2 * self.area / s, P, moments((P - cen[:, None]) / np.sqrt(12)), f, g,
                         np.einsum('kv,nvd->nkd', Q7, P), halved(P, 2), W7, np.tile(W7 / 4, 4))
        self.own = own
        if open:
            one = np.flatnonzero(keep & (cnt == 1))
            i, j = first[one] // 3, first[one] % 3
            f, g = np.full((len(one), 3), nf), np.zeros((len(one), 3))
            f[:, 0], g[:, 0] = num[one], -le[i, j]
            self.rim = Elements.pieces(v[a[i, j]], v[b[i, j]], nf, f, g)
        self.combine(find, num, (a.ravel() < b.ravel())[first], len(key), nf)

    def combine(self, find, num, up, edges, nf):
        """T and out. find: number of the edge between two vertices, num: its function, whose current flows to the right on
        the way from the lower to the higher vertex number (up) or to the left, edges: number of edges, nf: of the first
        half function."""
        T, out, turns, n = [(np.arange(self.own), np.arange(self.own), np.ones(self.own))], [], [], self.own
        half = np.full((2, edges), -1)           # numbers of the half functions outside and inside of the cuts
        done = np.zeros(len(self.cuts), bool)
        if len(self.cuts):
            h = self.half
            half[h['inner'].astype(int), h['edge']] = nf + np.arange(len(h['cut']))

        def side(a, b):
            e = find(a, b)
            return num[e], np.where(up[e] == (a < b), 1.0, -1.0)

        for x in self.stars:
            parts = x.shares(self.v, side, n, lambda a, b: half[:, find(a, b)])
            for to, more in zip((T, out), parts):
                to += more
            turns.append(parts[2])
            n += len(x.next)
            if x.cut is not None:
                done[x.cut:x.cut + len(x.next)] = True
        if len(self.cuts):
            o = np.lexsort((h['inner'], h['edge']))  # pairs of halves of one edge: outer, inner
            o = o[~done[h['cut'][o]]]
            two = np.flatnonzero(h['edge'][o][1:] == h['edge'][o][:-1])
            u = n + np.arange(len(two))
            T += [(nf + o[two], u, np.ones(len(u))), (nf + o[two + 1], u, -np.ones(len(u)))]
            n += len(u)
            k = np.flatnonzero(h['inner'] & ~done[h['cut']])
            out.append((nf + k, h['cut'][k], 1 / np.bincount(h['cut'][k], h['le'][k], len(self.cuts))[h['cut'][k]]))
        build = lambda x, m: sparse.csr_matrix((np.concatenate([y[2] for y in x]), (
            np.concatenate([y[0] for y in x]), np.concatenate([y[1] for y in x]))), (self.n, m))
        self.T, self.out = build(T, n), build(out, len(self.cuts)) if out else None
        turns = [build(x, x[0][1].max() + 1) for x in turns if x]
        if turns:                                # as much of them as makes the energy least
            C, G = sparse.hstack(turns).tocsr(), self.gram()
            self.out -= C @ (sparse.diags(1 / (C.T @ G @ C).diagonal()) @ (C.T @ G @ self.out))

    @functools.cached_property
    def spots(self):
        """Centres and areas of the places where the loss takes the field of the other sheets: the triangles, but in the
        stars the meshes of the web, four triangles each."""
        at = np.full(len(self.v), -1)
        mid = np.concatenate([x.mid.ravel() for x in self.stars] + [np.zeros(0, int)])
        at[mid] = np.arange(len(mid))
        k = at[self.t].max(1)
        k = np.where(k < 0, len(mid) + np.cumsum(k < 0) - 1, k)
        area = np.bincount(k, self.area)
        return np.stack([np.bincount(k, self.area * x) for x in self.c.T], 1) / area[:, None], area

    def cells(self):
        """The flat triangle that every triangle belongs to: in a star the inner one of its sector, or else itself."""
        cell, key = np.arange(self.nt), lambda t: np.sort(t, 1) @ [len(self.v) ** 2, len(self.v), 1]
        own = key(self.t)
        order = np.argsort(own)
        for x in self.stars:
            at = order[np.searchsorted(own, key(x.triangles()), sorter=order)]
            cell[at] = at[np.arange(len(at)) % len(x.next)]
        return cell

    def again(self):
        """The same triangles for further currents: a copy with functions of its own."""
        p = copy.copy(self)
        p.rim = copy.copy(self.rim)
        return p

    def lowest(self):
        """The first unknown in all triangles from the first one with an unknown on, for each of the unknowns. They are
        numbered along the triangles, so it is mostly not far from the unknown itself."""
        T, none = self.T.tocsr(), self.T.shape[1]
        count = np.diff(T.indptr)
        least = np.full(self.n + 1, none)
        least[:-1][count > 0] = np.minimum.reduceat(T.indices, T.indptr[:-1][count > 0])
        least = np.minimum.accumulate(least[self.fn].min(1)[::-1])[::-1]
        first = np.full(self.n + 1, self.nt)
        np.minimum.at(first, self.fn, np.arange(self.nt)[:, None])
        T = T.tocsc()
        return least[np.minimum.reduceat(first[T.indices], T.indptr[:-1])]

    def gram(self):
        """Integrals of f.f' over the metal, each triangle times its weight, as a sparse matrix."""
        r = self.P - self.c[:, None]
        s = (r ** 2).sum((1, 2)) / 12
        m = (np.einsum('nkd,nld->nkl', r, r) + s[:, None, None]) * self.weight[:, None, None]
        m *= self.g[:, :, None] * self.g[:, None] / (4 * self.area[:, None, None])
        a, b = np.broadcast_to(self.fn[:, :, None], m.shape), np.broadcast_to(self.fn[:, None], m.shape)
        o = (a < self.n) & (b < self.n)
        return sparse.csr_matrix((m[o], (a[o], b[o])), (self.n, self.n))

    def sharpen(self, thickness):
        """Weights of the loss for the rows along the edges. The current grows as 1 / sqrt(distance) up to the real
        edge: a sheet that ends thickness / 110 before the edge has the loss of a solid trace (within 4 % for 35 um of
        copper, 0.3 to 1 mm wide, against a calculation with the current resolved inside the copper), and a row of width
        s with constant current has that of a sheet that ends s / exp(4) before it."""
        self.weight = np.ones(self.nt)
        for region, s in self.rows:
            d = shapely.distance(region.boundary, shapely.points(self.c))
            at = (d < s) & shapely.contains_xy(region, *self.c.T)
            self.weight[at] = max(np.log(s * 110 / thickness) / 4, 0.1)


# ---- the board ------------------------------------------------------------------------------------------------------
class Wall:
    """Vertical current from the metal on interface lo up to that on interface hi: across the cuts number `at` of their
    parts, sign: direction of its positive current."""

    def __init__(self, lo, hi, at, sign=1):
        self.lo, self.hi, self.at, self.sign = lo, hi, at, sign


class Charges:
    """The part of currents x that leaves charges on the metal: the smallest currents with the same charges as x. The rest
    flows in closed loops. Unknowns without charges on the metal, the currents in the layers around the board, stay as they
    are: the static field drives them as well. D: charge of every unknown on every triangle (sparse)."""

    def __init__(self, D):
        self.D, self.free = D, np.diff(D.tocsc().indptr) == 0
        piece = connected_components(abs(D) @ abs(D).T)[1]
        self.on = np.ones(len(piece), bool)      # no charge in total on a piece of metal: one triangle follows from the rest
        self.on[np.unique(piece, return_index=True)[1]] = False
        self.back = D[self.on].T.tocsr()
        self.solve = splu((self.back.T @ self.back).tocsc()).solve

    def currents(self, q):
        """The smallest currents with the charges q."""
        q = q[self.on]
        return self.back @ (self.solve(q) if np.isrealobj(q) else self.solve(q.real) + 1j * self.solve(q.imag))

    def direct(self, q, v, S):
        """The direct currents with the charges q that the voltages v drive through the metal, S: matrix of its resistance
        (sparse). Without voltages they are those with the least loss."""
        k, x = np.flatnonzero(~self.free), np.zeros(v.shape)
        A = self.back[k].T
        a = abs(A).max()
        solve = splu(sparse.bmat([[S[k][:, k], A.T / a], [A / a, None]], 'csc')).solve
        x[k] = solve(np.concatenate([v[k], q[self.on] / a]))[:len(k)]
        return x

    def __call__(self, x):
        y = self.currents(self.D @ x)
        y[self.free] = x[self.free]
        return y


class Board:
    """One frequency band of a board. h, er: thickness and permittivity (complex) of its layers from the bottom up, sheets:
    {interface: Part with the metal there}, ring: Part around the board, fs: the four frequencies of the matrix, see nodes,
    or the highest frequency of a band that starts at zero.

    walls: vertical walls between the sheets with one current each (Wall), the first `vias` of them sides of vias, the
    others ports with 1 A. gaps: further ports, each a voltage of 1 V across a gap in the metal of one sheet, as (part, its
    triangles, direction, length). copper: conductivity and thickness of the metal, None: ideal. bare: region of the board
    that is not covered with metal everywhere, for the radiated power (between two sheets the horizontal field is small).
    far: images of a charge up to this distance are integrated exactly (Layout.far). skin: Part along the edge of the board
    where the currents may differ from layer to layer, and into how many parts every layer is divided for them (Layout.skin)."""

    def __init__(self, h, er, sheets, ring, fs, walls=(), vias=0, gaps=(), copper=None, bare=None, far=0.0, skin=None):
        self.top = None if np.ndim(fs) else float(fs)
        self.real = bool(self.top or far)        # a real basis, see sweep
        self.fs = fs = SAMPLES * fs if self.top else np.asarray(fs, float)
        parts = np.ones(len(np.atleast_1d(h)), int) if skin is None else np.asarray(skin[1])
        self.level = level = np.append(0, np.cumsum(parts))  # numbers of the interfaces after the division
        self.layers = layers = Layers(np.repeat(np.atleast_1d(h) / parts, parts), np.repeat(np.atleast_1d(er), parts))
        sheets = {int(level[i]): p for i, p in sheets.items()}
        walls = [Wall(int(level[w.lo]), int(level[w.hi]), w.at, w.sign) for w in walls]
        self.sheets = sheets = {i: sheets[i] for i in sorted(sheets, reverse=True)}
        self.metal, self.interfaces = list(sheets.values()), list(sheets)
        self.walls, self.vias, self.bare = list(walls), vias, bare
        self.lossy, ns = bool(copper), len(walls)
        profile = self.profile() if ring else None
        self.ring = ring if profile is not None else None
        self.rings = np.zeros((0, layers.N)) if self.ring is None else self.profiles(profile, skin is not None)
        self.around = [ring] if self.ring else []  # the parts with the currents of self.rings
        self.around += [skin[0].again() for _ in self.rings[1:]]
        self.spans = sorted({(w.lo, w.hi) for w in walls})
        v = np.concatenate([p.v for p in (*self.metal, ring) if p])
        self.K = Kernels(layers, fs, sheets, self.rings, self.spans, np.linalg.norm(np.ptp(v, 0)) * 1.02,
                         fine=25 if len(self.rings) > 1 else None, far=far)
        if self.top:
            self.K.expand()
        ring, at = self.ring, 0
        for p in (*self.metal, *self.around):
            p.first = at
            at += p.n
        for p in self.around:
            p.pulse = at
            at += p.nt
            p.rim.first = p.first
        self.wall = []
        for lo, hi in self.spans:                # the pieces of the walls: edges of the mesh of the upper sheet
            of = np.full(len(sheets[hi].cuts), -1)
            for i, w in enumerate(walls):
                if (w.lo, w.hi) == (lo, hi):
                    of[w.at[1]] = i
            half = sheets[hi].half
            own = of[half['cut']]
            k = np.flatnonzero(half['inner'] & (own >= 0))
            wall = Elements.pieces(half['A'][k], half['B'][k])
            wall.pulse, wall.wall, wall.w = at, own[k], wall.d / np.bincount(own[k], wall.d)[own[k]]
            self.wall.append(wall)
            at += wall.nt
        self.M = at
        self.number()
        total = self.T.shape[1]
        N, wide = self.N, total - self.N
        self.Y = memory(8 * self.size)
        self.fill()
        threads(fill.fold, self.Y, self.start, self.low, counter())
        for p, x in zip(self.around, self.rings):  # those of different profiles are orthogonal
            y = -1 / (2j * np.pi * EPS0) * (x ** 2 * layers.h / (1 - layers.er + (layers.er == 1))).sum()
            y = y * (POWERS == 0) if self.top else np.full(NF, y)
            k = self.T.indices[self.T.indptr[p.pulse]] + np.arange(p.nt)
            self.add(k, k, 1 / p.area, y)
            self.resist(p, y)
        self.conductor, self.loss, self.facing, self.solve = copper, None, [], None
        if copper:
            for p in self.metal:
                p.sharpen(copper[1])
            if self.top:
                self.loss = sum(self.resistance(p) for p in self.metal)
            else:
                for p in self.metal:
                    self.resist(p, -fs / 2 * self.impedance(fs)[0])
            if len(self.metal) > 1:
                self.face()
        # unknowns scaled to a diagonal of one: single precision is enough for the factorisation then
        k = np.arange(total)
        self.scale = abs(self.entries(k, k) @ self.weights(self.middle)[0]) ** -0.5
        self.ports = P = ns - vias + len(gaps)
        self.sign = np.concatenate([np.ones(ns - vias), -np.ones(len(gaps))])  # 1: driven with a current, -1: a voltage
        # one column per port: 1 A in a wall, or 1 V across a gap
        O, E = np.zeros((total, P)), np.zeros((total, P))
        O[N:, :wide] = np.diag(1 / self.scale[N:])
        for i, (p, tri, direction, length) in enumerate(gaps, wide):
            d = np.zeros(p.n + 1)
            np.add.at(d, p.fn[tri], p.g[tri] / 2 * ((p.c[tri][:, None] - p.P[tri]) @ np.asarray(direction, float)))
            E[:, i] = self.scale * (self.T[p.first:p.first + p.n].T @ d[:-1]) / length
        self.driven, self.begin = O, np.zeros((N, 0))
        if self.top:
            self.direct(E)
        K = self.terms(self.middle)[1].shape[1]
        self.R, self.D = np.zeros((K, P, N), complex), np.zeros((K, P, P), complex)
        if wide:
            y = sum(self.times(x, part) for part, x in enumerate(self.split(O)))
            self.R[:-1], self.D[:-1] = y[:N].transpose(2, 1, 0), np.einsum('np,nqk->kpq', O, y)
        self.R[-1], self.D[-1] = E[:N].T, E.T @ O + O.T @ E

    def direct(self, E):
        """Where a sweep of a band that starts at zero begins: with the direct currents in the metal, the only ones at its lower
        end. The currents of the ports that are walls go on in the metal there and leave charges on one triangle of every piece of
        metal at most: both ends of a line together leave none. begin: the currents that the voltages E of the others drive.
        Without a loss the smallest currents take the place of the direct ones."""
        N, O, s = self.N, self.driven, sparse.diags(self.scale)
        D = self.charges() @ s
        self.own, self.all = Charges(D[:, :N]), Charges(D)
        q = -D[:, N:] @ O[N:]
        if self.loss is None:
            O[:N] = self.own.currents(q)
            return
        S = (s @ self.loss @ s)[:N]
        S = S / S.diagonal().mean()
        x = self.own.direct(q, E[:N] / np.maximum(np.linalg.norm(E, axis=0), 1e-30) - S[:, N:] @ O[N:], S[:, :N])
        O[:N], x = np.where(self.sign > 0, x, 0), x[:, self.sign < 0]
        self.begin = self.split(fresh(x, self.begin))[1]

    def impedance(self, f):
        """Surface impedance on each side of the metal at the frequencies f, for the same current on both sides and for
        opposite ones."""
        gamma = np.sqrt(2j * np.pi * MU0 * f * self.conductor[0])
        t = np.tanh(gamma * self.conductor[1] / 2)
        return gamma / self.conductor[0] * np.array([1 / t, t])

    def charges(self):
        """Charge of every unknown and of the walls that are ports on every flat triangle of the metal (sparse)."""
        out = []
        for p in self.metal:
            i, k = np.nonzero(p.fn < p.n)
            cell = np.unique(p.cells(), return_inverse=True)[1]
            out.append(sparse.csr_matrix((p.g[i, k], (cell[i], p.fn[i, k])), (cell.max() + 1, p.n))
                       @ self.T[p.first:p.first + p.n])
        return sparse.vstack(out).tocsr()

    def profile(self):
        """Density of the current in the layers of the ring, 1 on average over the thickness of the board. None for a board
        of air."""
        x = self.layers.er - 1
        mean = (x * self.layers.h).sum() / self.layers.z[-1]
        return x / mean if abs(mean) > 1e-6 else None

    def profiles(self, first, more):
        """Densities of the currents in the layers around the board: the one of the ring and, with more, those of the skin,
        which make up any other distribution over the layers. They are orthogonal with the weight h / (eps_r - 1), so that
        the ring and the skin, whose triangles differ, meet in the matrix only through their fields."""
        out, x = [first], self.layers.er - 1
        weight = np.where(x == 0, 0, self.layers.h / np.where(x == 0, 1, x))
        for i in np.flatnonzero(x)[:-1] if more else ():
            v = np.where(np.arange(len(x)) == i, first, 0)
            for u in out:
                v = v - u * (u * v * weight).sum() / (u * u * weight).sum()
            out.append(v / abs(v).max())
        return np.array(out)

    def drop(self):
        """Gives the matrices back. What a sweep has found stays, a further one is not possible."""
        release(*(self.__dict__.pop(n) for n in ('Y', 'factor') if n in self.__dict__))
        self.solve, self.facing = None, []

    __del__ = drop

    def number(self):
        """Numbers the unknowns: those of every sheet (Part), the functions of the ring and the skin, then their vertical
        currents, the sides of the vias, one current each, at last the walls that are ports, whose current is given.

        T: how much of every unknown is in the functions and pulses of the parts. low: the first column that the fill needs in
        every row of the matrix, start: where the rows begin (boardfill), size: number of entries."""
        sign, n = np.array([w.sign for w in self.walls]), 0
        row, col, share, low = [], [], [], []

        def put(r, c, x):
            row.append(r), col.append(c), share.append(np.broadcast_to(x, len(r)))

        for i, p in self.sheets.items():
            T = p.T.tocoo()
            put(p.first + T.row, n + T.col, T.data)
            low.append(n + p.lowest())
            n += T.shape[1]
            for end, x in ((1, -1), (0, 1)):     # the walls that come from below, those that go up from here
                of = np.full(len(p.cuts), -1)
                for j, w in enumerate(self.walls):
                    if (w.lo, w.hi)[end] == i:
                        of[w.at[end]] = j
                if (of >= 0).any():
                    T = p.out.tocoo()
                    on = of[T.col] >= 0
                    j = of[T.col[on]]
                    put(p.first + T.row[on], -1 - j, x * sign[j] * T.data[on])  # walls: their numbers follow
        for p in self.around:
            put(p.first + np.arange(p.n), n + np.arange(p.n), 1.0)
            low.append(np.full(p.n, n))
            n += p.n
        for p in self.around:
            put(p.pulse + np.arange(p.nt), n + np.arange(p.nt), 1.0)
            low.append(n + np.arange(p.nt))
            n += p.nt
        for wall in self.wall:
            put(wall.pulse + np.arange(wall.nt), -1 - wall.wall, wall.w * sign[wall.wall])
        row, col, share = (np.concatenate(x) for x in (row, col, share))
        total = n + len(self.walls)
        self.N = n + self.vias
        self.T = sparse.csr_matrix((share, (row, np.where(col < 0, n - 1 - col, col))), (self.M, total))
        self.low = np.concatenate([*low, np.zeros(len(self.walls), int)]).astype(np.int64)
        end = np.cumsum(total - self.low)
        self.start, self.size = end - total, int(end[-1])

    def fill(self):
        """All blocks of the matrix (half of it, see fill.fold)."""
        around, R, own = list(enumerate(self.around)), self.layers.N + 1, list(self.sheets.items())
        even = self.layers.N == 1                # in one layer, horizontal and vertical currents of the ring do not couple
        pairs = []                               # p, q, kernels, symmetric, vertical currents (fill.work)
        for k, (i, p) in enumerate(own):
            for j, q in own[k:]:
                pairs.append((p, q, (('a', j, i), ('b', j, i)), i == j, 0))
            for r, q in around:
                pairs += [(p, q, (('a', i, R + r), ('b', i, R + r), ('z', i, r)), 0, 1), (p, q.rim, (None, ('b', i, R + r)), 0, 0)]
        for r, p in around:
            for s, q in around[r:]:
                b = 'b', R + r, R + s
                pairs += [(p, q, (('a', R + r, R + s), b, ('y', r, s)), r == s, 2), (p, q.rim, (None, b), 0, 0),
                          (p.rim, q.rim, (None, b), r == s, 0)]
                if r != s:
                    pairs.append((p.rim, q, (None, b), 0, 0))
            if not even:
                pairs += [(x, q, (None, None, ('z', R + r, s)), 0, 1) for s, q in around for x in (p, p.rim)]
        for s, wall in enumerate(self.wall, len(self.rings)):
            pairs += [(p, wall, (None, None, ('l', i, s)), 0, 1) for i, p in own]
            pairs += [(wall, q, (None, None, ('k', s, t)), s == t, 2) for t, q in enumerate(self.wall, len(self.rings))
                      if t >= s]
            for r, q in around:
                pairs.append((q, wall, (None, None, ('m', s, r)), 0, 2))
                if not even:
                    pairs += [(p, wall, (None, None, ('l', R + r, s)), 0, 1) for p in (q, q.rim)]
        parts = []
        for p, q, *_ in pairs:
            parts += [x for x in (p, q) if not any(x is y for y in parts)]
        kernels = list(dict.fromkeys(x[2] for x in pairs))
        number = {id(p): i for i, p in enumerate(parts)}
        start = np.cumsum([0] + [p.nt for p in parts])
        T, others, places, info = self.T, [], np.zeros(self.T.nnz, np.int32), []
        for s, p in zip(start, parts):           # the unknowns that only have shares in the functions and pulses of a part
            own, z = p.nt * (p in self.around), isinstance(p, Part) and p not in self.around
            on = [slice(T.indptr[p.first + p.own], T.indptr[p.first + p.n])] if p.n else []
            on += [slice(T.indptr[p.pulse + own], T.indptr[p.pulse + p.nt])] if not z and p.n == 0 else []
            x = np.unique(np.concatenate([T.indices[k] for k in on] + [np.zeros(0, int)]))
            for k in on:
                places[k] = np.searchsorted(x, T.indices[k])
            info.append([s, p.nt, p.n, p.own, p.first, p.pulse, own, sum(map(len, others)), len(x)])
            others.append(x)
        info = np.array(info)
        # all tables in one array
        data, heights, at, o, oh = [], [], {}, 0, 0
        for names, t in zip(kernels, _POOL.map(self.K.table, kernels)):
            at[names] = [len(t[4])] + list(o + np.cumsum([0] + [x.size for x in t[:3]])) + [oh]
            data += [x.ravel() for x in t[:4]]
            heights.append(t[4])
            o += sum(x.size for x in t[:4])
            oh += len(t[4])
        blocks = np.array([[number[id(p)], number[id(q)], sym, z, *at[names]] for p, q, names, sym, z in pairs])
        s = [np.arange(0, p[0].nt, fill.CHUNK) for p in pairs]
        chunks = np.concatenate([np.stack([np.full(len(s), k), s, np.minimum(s + fill.CHUNK, p[0].nt)], 1)
                                 for k, (s, p) in enumerate(zip(s, pairs))])
        wide = max(p.n + 1 + p.nt for p in parts)
        threads(fill.work, self.Y, self.start, self.low, T.indptr, T.indices, T.data.astype(np.float32), places,
                np.concatenate(others).astype(np.int64), np.zeros(T.shape[1], np.int32), counter(), chunks, info, blocks,
                *(np.concatenate(x) for x in zip(*(p.packed for p in parts))), np.concatenate(data),
                np.concatenate(heights), 1 / self.K.du, NEAR, MID, wide)

    def entries(self, a, b):
        """Entries (a, b) of the matrix, a <= b: the four frequencies as a further axis."""
        x = self.Y[:8 * self.size].reshape(-1, 8)[self.start[a] + b]
        return x[..., :NF] + 1j * x[..., NF:]

    def add(self, a, b, x, y):
        """Adds x times y, one per frequency, to the entries (a, b) of the matrix, a <= b, each of them once."""
        z = x[:, None] * y
        self.Y[:8 * self.size].reshape(-1, 8)[self.start[a] + b] += np.concatenate([z.real, z.imag], 1)

    def resistance(self, p):
        """Matrix of the part p for a surface impedance of 1 ohm (sparse)."""
        T = self.T[p.first:p.first + p.n]
        return T.T @ p.gram() @ T

    def resist(self, p, y):
        """Adds the surface impedance y (one per frequency) of the part p to the matrix."""
        S = sparse.triu(self.resistance(p)).tocoo()
        self.add(S.row, S.col, S.data, y)

    def face(self):
        """Loss of currents that face each other. A sheet carries its current on its two sides: half of it on each side
        when it is alone, all of it on the inner side in a wide line above its ground. What a side carries more than half is
        the magnetic field of the currents in the other sheets, which adds to the loss of each sheet as much as a current of
        twice this size, half on each side, has."""
        z = self.layers.z
        for i, p in self.sheets.items():
            others = [(abs(z[i] - z[j]), np.sign(i - j), q, self.T[q.first:q.first + q.n])
                      for j, q in self.sheets.items() if j != i]
            on = np.unique(np.concatenate([T.indices for *_, T in others]))
            c, area = p.spots
            A, at = np.zeros(((len(c) + 1) // 2 * 4, len(on)), np.float32), np.zeros(self.T.shape[1], np.int64)
            at[on] = np.arange(len(on))
            for h, sign, q, T in others:
                threads(fill.facing, c, np.sqrt(area) * sign, q.P, q.fn, q.g, h, q.n, T.indptr, at[T.indices], T.data,
                        counter(), A)
            self.facing.append((A, on))

    def faced(self, x):
        """The unknowns and the currents of the walls that are ports, x (one column per solution), times the matrices A^T A of
        face."""
        out = np.zeros(x.shape, complex)
        for k in range(0, x.shape[1], BLOCK):
            c = x[:, k:k + BLOCK]
            m = c.shape[1]
            v = np.zeros((len(x), 2, BLOCK), np.float32)
            v[:, 0, :m], v[:, 1, :m] = c.real, c.imag
            for A, on in self.facing:
                y = summed(fill.squared, (len(on), 2, BLOCK), np.float32, A, counter(), v[on])
                out[on, k:k + BLOCK] += (y[:, 0] + 1j * y[:, 1])[:, :m]
        return out

    # ---- sweep ----
    @property
    def middle(self):
        """The frequency of the preconditioner."""
        return self.top or (self.fs.min() + self.fs.max()) / 2

    def weights(self, f):
        """Factors of the four matrices at the frequencies f, (len(f), 4): interpolation between the frequencies fs, or in a
        band that starts at zero the POWERS."""
        f = np.atleast_1d(f)
        if self.top:
            return (f[:, None] / self.top) ** POWERS
        return np.array([np.prod([(f - b) / (a - b) for b in self.fs if b != a], 0) for a in self.fs]).T

    def terms(self, f):
        """Factors at the frequencies f, one row each: of the terms of the matrix (in a band that starts at zero the loss is one
        or two of them), of those of the right sides (one more, for the ports across a gap), and of the parts of split."""
        f = np.atleast_1d(f)
        w, one = self.weights(f), np.ones(len(f))
        if self.top and self.loss is not None:
            w = np.concatenate([w, (-f / 2 * self.impedance(f)).T[:, :1 + bool(self.facing)]], 1)
        return w, np.column_stack([w, f]), np.stack([one, self.top / f] if self.top else [one], 1)

    def split(self, x):
        """The currents x (scaled) in parts that go with different powers of the frequency. In a band that starts at zero, those
        in closed loops have no static field: their matrix elements begin with the square of the frequency, far below the
        rounding errors of the others. So their unknowns are the currents times f / top, and the matrix keeps its size down to
        any frequency."""
        if not self.top:
            return [x]
        y = (self.own if len(x) == self.N else self.all)(x)
        return [y, x - y]

    def times(self, x, part=0):
        """Matrix times the vectors x (columns) of scaled unknowns, or of the unknowns and the walls that are ports: (rows,
        vectors, terms). part: which one of split they are."""
        n, m = x.shape
        s, z, y = self.scale[:n, None], np.zeros((len(self.scale), m), complex), np.zeros((n, m, NF), complex)
        z[:n] = s * x
        at, i = np.flatnonzero(x.any(1)), np.arange(n)[:, None]
        if len(at) <= m:                         # few unknowns: their columns of the matrix
            y = np.einsum('npf,pm->nmf', self.entries(np.minimum(i, at), np.maximum(i, at)), z[at])
        for k in range(0, m if len(at) > m else 0, BLOCK):
            c, u = z[:n, k:k + BLOCK], np.zeros((n, 2, BLOCK))
            i = c.shape[1]
            u[:, 0, :i], u[:, 1, :i] = c.real, c.imag
            out = summed(fill.product, (n, BLOCK, 8), float, self.Y, self.start, counter(), n, u)[:, :i]
            y[:, k:k + i] = out[..., :NF] + 1j * out[..., NF:]
        y *= s[:, None]
        facing = [s * self.faced(z)[:n]] if self.facing else []
        if self.top:
            y[..., 0] = 0 if part else self.split(y[..., 0])[0]
            loss = [s * (self.loss[:n] @ z)] if self.loss is not None else []
            y = np.concatenate([y, *(x[..., None] for x in loss + facing)], 2)
        elif facing:
            y += facing[0][..., None] * (-self.fs / 2 * self.impedance(self.fs)[1])
        return y

    def factorize(self, lowest=None, pivot=False):
        """Factorisation at the middle frequency in single precision, as preconditioner: L L^T, which takes half of the
        matrix, or with pivot, in case that fails, an LU. lowest: lowest frequency of the sweep, for a band that starts at
        zero. centre: factors of the terms of the matrix in it."""
        N, w = self.N, self.terms(self.middle)[0][0]
        if self.loss is not None:                # against the inductance of the closed loops it grows towards low frequencies
            f = np.sqrt(max(lowest or self.top, 1e-3 * self.top) * self.top)
            w[NF:] = 0
            w[NF] = -self.top ** 2 / f / 2 * self.impedance(f)[0]
        if self.solve is None:
            self.factor = memory(2 * N * N, False)
        Z, s = self.factor[:2 * N * N].view(np.complex64).reshape(N, N), self.scale[:N].astype(np.float32)

        def matrix():
            threads(fill.middle, self.Y, self.start, counter(), w[:NF].real.astype(np.float32), s, Z)
            if self.loss is not None:
                S = sparse.triu(self.loss[:N, :N]).tocoo()
                Z[S.row, S.col] += w[NF] * S.data * s[S.row] * s[S.col]

        matrix()
        # several threads cost a small matrix more afterwards, while they spin, than they save here
        with blas(nb.get_num_threads() if N > 1500 else 1):
            if not pivot:
                L = SymFactor(Z, overwrite=True)
                self.solve = L.solve
                pivot = not L.ok
                if pivot:
                    matrix()
            if pivot:
                for i in range(N):
                    Z[i:, i] = Z[i, i:]
                lu = sla.lu_factor(Z.T, overwrite_a=True, check_finite=False)
                self.solve = lambda b: sla.lu_solve(lu, b.astype(np.complex64), check_finite=False).astype(complex)
        self.centre, self.pivoted = w, pivot

    def scattering(self, y, w, f, z0):
        """S-parameters from the products y (..., P, P) of the right sides with the solutions."""
        g = -(np.tensordot(w, self.D, 1) + y) / np.reshape(f, np.shape(f) + (1, 1))
        # row by row: voltage over the drives (1 A, 1 V), or minus the current where the port is driven with a voltage
        c = np.where(self.sign > 0, z0 ** -0.5, z0 ** 0.5)
        g, one = g * c[:, None] * c, np.eye(self.ports)
        return np.linalg.solve(one + g * self.sign, g - np.diag(self.sign))

    def sweep(self, f, z0=50.0, tol=2e-4, most=None):
        """S-parameters (len(f), P, P) over f, referred to z0 (one or one per port). Every step adds up to BLOCK solutions
        of the preconditioner to the reduced basis, for the vectors that make up most of the residuals at all frequencies
        and ports, until the estimated error of S is below tol, or with `most` solutions (80, with many ports 10 for each).

        At low frequencies and on thin layers the loss is a tiny part of the matrix, and with complex vectors V the reduced
        matrix V^T Z V mixes it with the rest. The basis is real there, from the real and the imaginary parts of the solutions:
        such a matrix is passive like the board."""
        P, N, f, real = self.ports, self.N, np.asarray(f, float), self.real
        most = (most or max(80, 10 * P)) * (1 + real)
        z0 = np.broadcast_to(np.asarray(z0, float), P)
        if self.solve is None:
            self.factorize(f.min())
        g = f if len(f) <= 60 else np.linspace(f.min(), f.max(), 41)
        if self.top and len(f) > 60:
            g = np.concatenate([g[::2], np.geomspace(f.min(), f.max(), 20)])
        w, b, h = self.terms(g)
        F, K = len(g), w.shape[1]
        first = P * (K + 1)
        V, power = np.empty((N, most), float if real else complex, 'F'), np.zeros(most, int)
        D = np.empty((N, first + K * most), complex, 'F')  # right sides, then the matrix times the basis
        D[:, :first] = self.R.transpose(2, 1, 0).reshape(N, -1)
        A, Q = np.zeros((K, most, most), complex), np.zeros((K + 1, P, most), complex)
        load = np.einsum('fa,qp->fqpa', b, np.eye(P)).reshape(F, P, -1)  # which columns of D make the right side
        static = np.append(np.arange(first) % (K + 1), np.arange(K * most) % K) == 0  # the first term, see split
        n, last = 0, None

        def add(q, part):
            """The orthonormal vectors q, of this part of split, join the basis. Returns the matrix times them."""
            nonlocal n
            at, y = slice(n, n + q.shape[1]), self.times(q, part)
            n, new = at.stop, slice(first + K * at.start, first + K * at.stop)
            V[:, at], D[:, new], power[at], Q[:, :, at] = q, y.reshape(N, -1), part, self.R @ q
            A[:, :n, at] = (V[:, :n].T @ D[:, new]).reshape(n, -1, K).transpose(2, 0, 1)
            A[:, at, :n] = A[:, :n, at].transpose(0, 2, 1)
            return y

        if self.begin.size:
            add(self.begin, 1)
        begun = n
        while n < most:
            X, y = self.solutions(w, b, h[:, power[:n]], A[:, :n, :n], Q[..., :n])
            # the residuals of all frequencies and ports are the columns of D[:, :k] @ c, see Residuals
            c = np.concatenate([load, np.einsum('fqn,fa->fqna', X, w).reshape(F, P, -1)], 2)
            k = c.shape[2]
            c = c.reshape(-1, k).T
            loops = [self.own, c * np.repeat(h[:, 1], P) * ~static[:k, None]] if self.top else []
            residuals = Residuals(D[:, :k], c, *loops)
            r, s, v = residuals.main()
            m = min(BLOCK, most - n, (s > 1e-6 * s[0]).sum())
            r, v = r[:, :m], s[:m, None] * v[:m]  # r is orthonormal, the residuals are nearly r @ v
            x = self.solve(r)
            if n:                                # second-order estimate of the error left
                left = residuals.along(x).reshape(F, P, m) @ v.reshape(m, F, P).transpose(1, 0, 2)
                now = self.scattering(y, b, g, z0)
                error = guess = abs(self.scattering(y - left, b, g, z0) - now).max((1, 2))
                if self.top and last:            # too low where the preconditioner has another loss: as in the last step
                    error = guess * np.maximum(1, abs(now - last[0]).max((1, 2)) / np.maximum(last[1], 1e-30))
                if error.max() < tol:
                    break
                last = now, guess
            had, back, size = n, 0, np.linalg.norm(x, axis=0)
            x, r = x / size, r / size
            for part, x in enumerate(self.split(x)):
                # the parts are orthogonal to each other. What a vector has of the other one is a rounding error that would grow
                old = V[:, :n][:, power[:n] == part] if self.top else V[:, :n]
                q = fresh(np.hstack([x.real, x.imag]) if real else x, old)[:, :most - n]
                q = self.split(q)[part] if self.top else q
                back = back + add(q, part) @ self.centre @ (q.conj().T @ x)
            if n == had:
                break
            if had == begun and not self.pivoted and not np.linalg.norm(back - r) < 0.3 * np.linalg.norm(r):
                self.factorize(f.min(), True)
                n = begun
        self.f, self.steps, self.z0, (w, b, h) = f, n, z0, self.terms(f)
        x, y = self.solutions(w, b, h[:, power[:n]], A[:, :n, :n], Q[..., :n])  # (frequencies, ports, basis)
        self.s = self.scattering(y, b, f, z0)
        # elements of the matrix are off by ROUND of the diagonal ones, which are 1 here: too much for the currents in
        # closed loops at a low frequency, whose elements are smaller by the square of the frequency
        k, at = np.argsort(g), np.argsort(f)[::-1][np.unique(np.linspace(0, len(f) - 1, 13).astype(int))]
        x_ = np.einsum('fpn,fpq->fqn', x[at], self.drives()[at])
        p = abs(x_ @ V[:, :n].T) ** 2
        if self.top:                             # not here, where the closed loops come without a static part
            i = np.arange(N)
            size, own = abs(self.entries(i, i)) * self.scale[:N, None] ** 2, power[:n] == 0
            p = abs(x_[..., own] @ V[:, :n][:, own].T) ** 2 * size[:, 0] + p * (w[at, None, 1:NF].real @ size[:, 1:].T)
        p = ROUND * np.sqrt((p ** 2).sum(2)).max(1) / (4 * f[at])
        self.left = np.interp(f, g[k], error[k])  # by the iteration, alone and with that of the matrix
        self.error = np.maximum(self.left, np.interp(-f, -f[at], np.maximum.accumulate(p)))
        # the solutions need fewer vectors than the way to them
        u, s, v = np.linalg.svd(x.reshape(-1, n), full_matrices=False)
        k = max((s > (0 if self.top else KEEP) * s[0]).sum(), 1)
        self.x, self.V = (u[:, :k] * s[:k]).reshape(*x.shape[:2], k), self.scale[:N, None] * (V[:, :n] @ v[:k].T)
        return self.s

    def solutions(self, w, b, h, A, Q):
        """reduced for any number of frequencies, a few at a time in every thread: each one has a matrix of its own."""
        few = pieces(len(w), 16 * A.shape[1] ** 2)
        if len(few) < 2:
            return self.reduced(w, b, h, A, Q)
        with blas(1):
            return [np.concatenate(x) for x in zip(*_POOL.map(lambda k: self.reduced(w[k], b[k], h[k], A, Q), few))]

    @staticmethod
    def reduced(w, b, h, A, Q):
        """Solutions in the reduced basis (f, port, n) and their products with the right sides (f, port, port). w, b, h: see
        terms, h with one column per vector."""
        h = h[:, None]
        q = np.tensordot(b, Q, 1) * h
        x = np.linalg.solve(np.tensordot(w, A, 1) * h * h.transpose(0, 2, 1), -q.transpose(0, 2, 1)).transpose(0, 2, 1)
        return x * h, np.einsum('fpn,fqn->fpq', q, x)

    def drives(self):
        """Currents (A) or voltages (V) of the ports (f, port, driven port) for 1 W offered to the driven port, the other
        ports matched, at the frequencies of the last sweep."""
        c = np.where(self.sign > 0, self.z0 ** -0.5, self.z0 ** 0.5) * 2 ** 0.5
        return c[:, None] * (np.eye(self.ports) - self.sign[:, None] * self.s)

    def basis(self):
        """Unknowns and the currents of the walls that are ports for every vector of the reduced basis and for the ports
        alone (last axis). T times this: coefficients of all functions."""
        n = self.V.shape[1]
        out = np.zeros((self.T.shape[1], n + self.ports), complex)
        out[:self.N, :n] = self.V
        out[:, n:] = self.scale[:, None] * self.driven
        return out

    def shares(self, k=slice(None)):
        """The solutions at the frequencies k of the sweep as sums of basis: (f, driven port, last axis of basis), for
        1 W offered to the driven port."""
        u = self.drives()[k].transpose(0, 2, 1)
        return np.concatenate([np.einsum('fqp,fpn->fqn', u, self.x[k]), u], 2)

    def solution(self, k=slice(None)):
        """Coefficients of all functions (f, driven port, functions) for 1 W offered to the driven port."""
        return self.shares(k) @ (self.T @ self.basis()).T

    def sources(self, k, ports):
        """What radiates at the frequencies k of the sweep for 1 W offered to each of the ports, for far_fields: the
        sources of the vectors of the basis, whose patterns are smooth in frequency. A few nodes serve many
        frequencies: weights (f, node), shares (f, port, vector). mix (node, fs) and mixed (f, fs): for the currents in bare.

        Far below the resonances the currents of the vectors nearly cancel, what is left radiates with the square of the
        frequency and drowns in the errors between the nodes. So in a wide band the patterns are divided by the frequency,
        and one node is close to zero: these errors then fall with the square of the frequency as well."""
        f = self.f[k]
        nodes, at = np.unique(f, return_inverse=True)
        weights = np.eye(len(nodes))[at]
        if len(nodes) > PATTERNS:
            lo, hi = nodes[0], nodes[-1]
            wide = int(hi > 1.8 * lo)
            n = PATTERNS - wide
            nodes = (lo + hi) / 2 + (hi - lo) / 2 * np.cos(np.pi * (np.arange(n) + 0.5) / n)
            nodes = np.append(nodes, [lo / 100] * wide)
            weights = np.array([np.prod([(f - b) / (a - b) for b in nodes if b != a], 0) for a in nodes]).T
            if wide:
                weights = weights * f[:, None] / nodes
        return dict(self.radiating, f=f, nodes=nodes, weights=weights, shares=self.shares(k)[:, ports],
                    mix=self.weights(nodes), mixed=self.weights(f))

    # ---- power and far field ----
    @functools.cached_property
    def radiating(self):
        """What radiates for every vector of the basis (last axis), for pattern."""
        C, layers = self.T @ self.basis(), self.layers
        own = [(i, p, p.currents(C)) for i, p in self.sheets.items()]
        up = [(p, layers.N + 1 + r, p.currents(C)) for r, q in enumerate(self.around) for p in (q, q.rim)]
        out = dict(h=layers.h, er=layers.er)
        for i, p, (x, y, q) in own:
            out['sheet%d' % i] = p.c, p.S, x, y, q
        n, vertical = np.arange(layers.N), []
        for r, (p, x) in enumerate(zip(self.around, self.rings)):
            vertical.append((p, x))
            if layers.N > 1:
                out['ring%s' % (r or '')] = (p.c, p.S, *up[2 * r][2], x)
        vertical += [(p, 1.0 * ((lo <= n) & (n < hi))) for p, (lo, hi) in zip(self.wall, self.spans)]
        for k, (p, weight) in enumerate(vertical):
            out['up%d' % k] = p.c, C[p.pulse:p.pulse + p.nt], weight
        if self.ring and self.bare is not None and not self.bare.is_empty:
            with blas(1):
                out['bare'] = self.polarisation([(p, i, x) for i, p, x in own] + up,
                                                [(p, C[p.pulse:p.pulse + p.nt]) for p, _ in vertical] if layers.N > 1 else [])
        return out

    def polarisation(self, horizontal, vertical, step=2e-3):
        """Horizontal polarisation currents of the board in the region bare, integrated over its thickness and over cells of
        about this step: centres of the cells and currents (cells, 2, columns, frequencies fs). From the field of the lumped
        currents and charges: horizontal ones (part, number of the current in boardkernels, currents) and vertical ones (ring,
        skin and walls: part, currents)."""
        x0, y0, x1, y1 = self.bare.bounds
        nx, ny = (max(2, round(l / step)) for l in (x1 - x0, y1 - y0))
        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
        i, j = (x.ravel() for x in np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'))
        c = np.stack([x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy], 1)
        on = shapely.contains_xy(self.bare, c[:, 0], c[:, 1])
        i, j, c = i[on], j[on], c[on]
        k, inv = np.unique([(i + p) * (ny + 1) + j + q for p in (0, 1) for q in (0, 1)], return_inverse=True)
        node = np.stack([x0 + k // (ny + 1) * dx, y0 + k % (ny + 1) * dy], 1)
        A, phi, R = 0, 0, self.layers.N + 1
        for p, n, (x, y, q) in horizontal:
            phi = phi + self.K.between(node, p.c, (('b', *sorted((n, R))), 2 * q), pool=_POOL)[0]
            if isinstance(p, Part):              # the rim has charge only
                A = A + np.stack(self.K.between(c, p.c, (('a', *sorted((n, R))), x), (('a', *sorted((n, R))), y), pool=_POOL), 1)
        for v, (p, x) in enumerate(vertical):
            phi = phi + self.K.between(node, p.c, (('z' if v < len(self.around) else 'l', R, v), x), pool=_POOL)[0]
        q = phi[inv.reshape(4, -1)]
        grad = np.stack([(q[2] + q[3] - q[0] - q[1]) / 2 / dx, (q[1] + q[3] - q[0] - q[2]) / 2 / dy], 1)
        mean = ((self.layers.er - 1) * self.layers.h).sum() / self.layers.z[-1]
        return c, 2j * np.pi * EPS0 * mean * (A - grad) * dx * dy

    def radiated(self):
        """Power radiated (f, driven port) for 1 W offered to the driven port at the frequencies of the last sweep."""
        x, w = gauss(8)
        theta, phi = (x + 1) * np.pi / 4, np.arange(16) * np.pi / 8
        T, F = (x.ravel() for x in np.meshgrid(theta, phi, indexing='ij'))
        w = np.tile(np.repeat(w * np.pi / 4 * np.sin(theta), len(phi)) * np.pi / 8 / (2 * ETA0), 2)
        src, out, lock = self.sources(np.arange(len(self.f)), np.arange(self.ports)), np.zeros((len(self.f), self.ports)), Lock()

        def put(k, q, E):
            some = np.einsum('fcdq,d->fq', abs(E) ** 2, w[q])
            with lock:
                out[k] += some
        together(src, patterns(src, np.concatenate([T, np.pi - T]), np.tile(F, 2))[0], put)
        return out

    def copper(self):
        """Power lost in the metal (f, driven port), as in radiated."""
        if not self.lossy:
            return np.zeros((len(self.f), self.ports))
        B, X, z = self.basis(), self.shares(), self.impedance(self.f).real[..., None] / 4
        both, opposite = sum(self.resistance(p) for p in self.metal) @ B, self.faced(B)
        power = lambda y: np.einsum('fqm,mn,fqn->fq', X.conj(), B.conj().T @ y, X, optimize=True).real
        return z[0] * power(both) + z[1] * power(opposite)

    def balance(self):
        """Where the power goes that a matched source offers to a port, the other ports matched, at the frequencies of
        the last sweep: radiated (the total efficiency), copper, substrate, reflected and other ports, each (f, port).
        Errors of the currents matter more here than for S: take tol=1e-6 in the sweep, 2e-4 costs up to 2 % of the
        power."""
        s = abs(self.s) ** 2
        back = np.diagonal(s, axis1=1, axis2=2)
        rad, cu, other = self.radiated(), self.copper(), s.sum(1) - back
        return dict(radiated=rad, copper=cu, substrate=1 - s.sum(1) - rad - cu, reflected=back, ports=other)


class Residuals:
    """The residuals D @ c of all frequencies and ports, one column each. In a band that starts at zero (Board.split) the
    equations of closed loops have factors `loops` of their own instead of c; charges takes them out of a vector."""

    def __init__(self, D, c, charges=None, loops=None):
        self.D, self.c, self.charges, self.loops = D, c, charges, loops

    def times(self, u):
        y = self.D @ (self.c @ u)
        if self.charges:
            z = self.D @ (self.loops @ u)
            y = z + self.charges(y - z)
        return y

    def along(self, x):
        """The products of every column with the vectors x."""
        if not self.charges:
            return self.c.T @ (self.D.T @ x)
        y = self.charges(x)
        return self.c.T @ (self.D.T @ y) + self.loops.T @ (self.D.T @ (x - y))

    def main(self):
        """The largest parts of their singular value decomposition, from random combinations of the columns."""
        n = self.c.shape[1]
        u = np.eye(n) if n <= 2 * BLOCK else np.random.default_rng(0).normal(size=(n, 2 * BLOCK))
        for _ in range(2):
            y = np.linalg.qr(self.times(u))[0]
            u = self.along(y.conj()).conj()
        u, s, v = np.linalg.svd(u.conj().T, full_matrices=False)
        return y @ u, s, v


def fresh(x, V, least=1e-7):
    """Orthonormal vectors for what the columns of x have beyond those of V, but for parts shorter than least."""
    for _ in range(2):
        x, s = np.linalg.svd(x - V @ (V.conj().T @ x), full_matrices=False)[:2]
        x, least = x[:, s > least], 0.1
    return x


def nodes(lo, hi):
    """The frequencies of a Board for the band from lo to hi: interpolation between them is best over the whole band."""
    return (lo + hi) / 2 - (hi - lo) / 2 * np.cos(np.pi * (np.arange(NF) + 0.5) / NF)


def wave(x):
    """exp(1j * x), faster than numpy's."""
    y = np.empty(x.shape, complex)
    y.real, y.imag = np.cos(x), np.sin(x)
    return y


def far_fields(blocks, theta, phi):
    """E_theta and E_phi times r exp(j k0 r) in the directions theta, phi (rad, 0 to pi and 0 to 2 pi), each
    (frequencies, directions, ports), of the blocks of Board.sources, one after the other. Blocks that hertzon-mom 0.2
    has made are fine as well."""
    theta, phi, blocks = np.asarray(theta, float), np.asarray(phi, float), [current(b) for b in blocks]
    u, n = np.sin(theta)[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1), 0
    out = np.empty((2, sum(len(b['f']) for b in blocks), len(theta), blocks[0]['shares'].shape[1]), complex)
    for src in blocks:
        E, mid = patterns(src, theta, phi)
        own, n = out[:, n:n + len(src['f'])], n + len(src['f'])

        def put(k, q, e):
            own[:, k, q] = (e * wave(2 * np.pi / C0 * src['f'][k, None] * (u[q] @ mid))[:, None, :, None]).transpose(1, 0, 2, 3)
        together(src, E, put)
    return tuple(out)


def patterns(src, theta, phi):
    """The fields (node, E_theta and E_phi, direction, vector) of a block of sources at its nodes, with the phases relative to a point (x, y)
    in the middle of them, where they change least with the frequency, and this point."""
    parts = {n: x for n, x in src.items() if n.startswith(('sheet', 'up', 'ring', 'bare'))}
    c = np.concatenate([p[0] for p in parts.values()])
    mid = (c.min(0) + c.max(0)) / 2
    size = np.linalg.norm(np.ptp(np.concatenate([p[0] for n, p in parts.items() if n[:2] != 'up']), 0))
    parts = {n: (p[0] - mid, *p[1:]) for n, p in parts.items()} | dict(h=src['h'], er=src['er'])
    step = max(1, 10 ** 6 // len(c))
    at, jobs = [slice(i, i + step) for i in range(0, len(theta), step)], []
    for f, m in zip(src['nodes'], src['mix']):
        if 'bare' in parts:
            parts = {**parts, 'bare': (parts['bare'][0], src['bare'][1] @ m)}
        jobs += [(parts, f, theta[i], phi[i], 0.5 / size) for i in at]
    with blas(1):
        E = [np.array(e) for e in _POOL.map(lambda job: pattern(*job), jobs)]
    return np.stack([np.concatenate(E[i:i + len(at)], 1) for i in range(0, len(E), len(at))]), mid


def together(src, E, then):
    """Calls then(k, q, fields) for pieces k of the frequencies and q of the directions of a block of sources, with the fields
    (frequency, E_theta and E_phi, direction, port) to which the patterns E of the vectors add up."""
    few, size = pieces(len(src['f']), 16 * E[0].size), 32 * E.shape[3]
    if size * E.shape[2] <= PIECE:
        jobs = [(slice(None), [k]) for k in few]
    else:                                        # many directions: every thread takes some, for all frequencies
        jobs = [(q, pieces(len(src['f']), PIECE / 4)) for q in pieces(E.shape[2], 4 * size)]

    def some(job):
        q, ks = job
        e = E[:, :, q].reshape(len(E), -1)
        for k in ks:
            x = (src['weights'][k] @ e).reshape(-1, e.shape[1] // E.shape[3], E.shape[3]) @ src['shares'][k].transpose(0, 2, 1)
            then(k, q, x.reshape(len(x), 2, -1, x.shape[2]))
    with blas(1):
        list(_POOL.map(some, jobs))


def current(src):
    """A block of sources of hertzon-mom 0.2, for one layer with metal on its two faces, in the form of this version."""
    if np.ndim(src['h']):
        return src
    names = dict(top='sheet1', bottom='sheet0')
    out = {names.get(n, n): x for n, x in src.items() if n not in ('up', 'bare')}
    out |= dict(h=np.array([src['h']]), er=np.array([src['er']]))
    if 'up' in src:
        out['up0'] = (*src['up'], np.ones(1))
    if 'bare' in src:
        out['bare'] = src['bare'][0], src['bare'][1] * src['h']
    return out


def pattern(src, f, theta, phi, soft):
    """E_theta and E_phi at one frequency, each (directions, columns), of sources: h and er (complex) of the layers,
    'sheet<i>' (metal on the interface i: centroids, second moments, integrals of the current x and y, half the charge),
    'ring', 'ring<r>' (the same for the horizontal currents in the layers around the board, and their density in every layer), 'up<k>'
    (vertical currents: places, currents, density in every layer) and 'bare' (horizontal polarisation currents: places,
    currents x and y).

    The currents radiate in free space, those in the metal and the polarisation currents of the board, which make up its
    dielectric. The vertical ones of these come from the voltage between the faces of the layers. In infinite layers this
    voltage vanishes towards the horizon, within a few degrees, because the wave along them never ends. On a board of
    finite size it does not: it is taken at a complex wavenumber, soft (1 / m, half the inverse size of the board) off the
    real axis. Against 3D FEM of patches on four boards the field is then right within 2 % of its peak in all directions."""
    w, layers = 2 * np.pi * f, Layers(src['h'], src['er'])
    k0, N, z = w / C0, layers.N, layers.z
    s, c = np.clip(np.sin(theta), 1e-6, 1 - 1e-9)[:, None], np.cos(theta)[:, None]
    ux, uy = np.cos(phi)[:, None], np.sin(phi)[:, None]
    # above and below the board, two directions have the same sums over the currents
    _, one, same = np.unique(np.round(np.concatenate([s * ux, s * uy], 1), 12), axis=0, return_index=True,
                             return_inverse=True)
    same, up, s, ux, uy = same.reshape(-1), s, s[one], ux[one], uy[one]
    k = k0 * s
    K = np.concatenate([k * ux, k * uy], 1)
    phase = wave(k0 * c * (z[:-1] + z[1:]) / 2) * np.sinc(k0 * c * layers.h / (2 * np.pi))  # mean over every layer
    Ju, Jv = 0, 0                                # sums of the currents along and across the direction and upwards
    ups = [n for n in src if n.startswith('up')]
    kr, inv = np.unique(np.round(s[:, 0], 13), return_inverse=True)
    inv = inv.reshape(-1)
    around = [n for n in src if n.startswith('ring')]
    _, _, volt, more = layers.fields(kr * k0 + 1j * soft, [w], np.array([src[n][5] for n in around]).reshape(-1, N),
                                     np.concatenate([np.eye(N), *(src[n][2][None] for n in ups)]))
    V = 0                                        # voltage over every layer (directions, layers, columns)
    for name in src:
        if name.startswith(('sheet', 'ring')):
            p, S, x, y, q = src[name][:5]
            e = wave(K @ p.T)
            r = e * (1 - 0.5 * (K ** 2 @ S[:, [0, 2]].T + 2 * K[:, :1] * K[:, 1:] * S[:, 1]))
            x, y = r @ x + 1j * (e * (K @ S[:, :2].T)) @ q, r @ y + 1j * (e * (K @ S[:, 1:].T)) @ q
            u, i = ux * x + uy * y, N + 1 + around.index(name) if name in around else int(name[5:])
            V = V - 1j * k[:, None] * volt[0, inv, :N, i][:, :, None] * u[:, None]
            if name not in around:                   # the ring only cancels the layers, see bare
                e = wave(k0 * c * z[i])
                Ju, Jv = Ju + e * u[same], Jv + e * (ux * y - uy * x)[same]
    Jz = 0
    for n, name in enumerate(ups, N):
        p, x, weight = src[name]
        x = wave(K @ p.T) @ x
        V = V + more[0, inv, :N, n][:, :, None] * x[:, None]
        Jz = Jz + (phase @ (weight * layers.h))[:, None] * x[same]
    Jz = Jz + 1j * w * EPS0 * np.einsum('di,din->dn', phase * (layers.er - 1), V[same])
    if 'bare' in src:
        p, x = src['bare']
        e, mean = wave(K @ p.T), phase @ layers.h[:, None] / z[-1]
        x, y = e @ x[:, 0], e @ x[:, 1]
        Ju, Jv = Ju + mean * (ux * x + uy * y)[same], Jv + mean * (ux * y - uy * x)[same]
    a = -1j * k0 * ETA0 / (4 * np.pi)
    return a * (c * Ju - up * Jz), a * Jv
