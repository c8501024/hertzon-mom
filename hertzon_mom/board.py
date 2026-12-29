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

import numba as nb
import numpy as np
import scipy.linalg as sla
import shapely
from scipy import sparse
from threadpoolctl import ThreadpoolController

from . import boardfill as fill
from .boardfill import BLOCK
from .boardkernels import C0, EPS0, MU0, NF, Kernels, Layers
from .symsolve import SymFactor

ETA0 = MU0 * C0
GRID = 1e-9                                      # m, points closer than this are one
PATTERNS = 4                                     # frequencies of a band whose patterns give those in between
NEAR, MID = 2.5, 1.2                             # pairs further apart than this times their longest side: see boardfill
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
        self.packed = [np.asarray(x, float).ravel() for x in (c, d, H, P, S)] + [
            r7.ravel(), r28.astype(np.float32).ravel(), r28.ravel(), self.fn.ravel(), np.asarray(g, float).ravel(), w]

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
    """The metal around a via on one sheet: flat triangles from its centre to a polygon with as many corners, at any distance.
    They carry the usual functions of large triangles, and one more function per side of the via, whose current flows
    in from there and thins out with the distance. A web of small triangles in them serves for the integrals.

    centre: number of a vertex, web (lines around the via, corners): vertices, the first line is the side of the via, the
    last one the polygon. cut: number of its first cut (Part), None where the via does not touch the sheet."""

    def __init__(self, centre, web, cut=None):
        self.centre, self.web, self.cut = centre, web, cut

    def triangles(self):
        c, w = np.broadcast_to(self.centre, self.web.shape[1]), self.web
        k, out = np.roll(np.arange(w.shape[1]), -1), []
        out.append(np.stack([c, w[0], w[0, k]], 1))
        for j, (p, s) in enumerate(zip(w[:-1], w[1:])):
            q, r = p[k], s[k]
            one = (np.arange(len(k)) + j) % 2 == 0  # the diagonals alternate
            out += [np.where(one, [p, r, q], [p, s, q]).T, np.where(one, [p, s, r], [q, s, r]).T]
        return np.concatenate(out)

    def edges(self):
        """Edges inside the sectors, without the sides of the via: from, to, sector, line around the via that they begin at, and
        the third corner of the triangle on their left side where they are diagonals (else -1). To their right
        lies the outside or the next triangle."""
        w = self.web
        n = w.shape[1]
        i, k, out = np.arange(n), np.roll(np.arange(n), -1), []
        for j in range(1, len(w) - 1):
            out.append((w[j], w[j, k], i, np.full(n, j), np.full(n, -1)))
        for j in range(len(w) - 1):
            one = (i + j) % 2 == 0
            out.append((np.where(one, w[j], w[j + 1]), np.where(one, w[j + 1, k], w[j, k]), i, np.full(n, j),
                        np.where(one, w[j, k], w[j])))
        return [np.concatenate(x) for x in zip(*out)]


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
            i, j, *_ = x.edges()
            w = np.concatenate([np.broadcast_to(x.centre, (1, x.web.shape[1])), x.web])
            inside[find(np.concatenate([i, w[:-1].ravel(), x.web[0]]),
                        np.concatenate([j, w[1:].ravel(), np.roll(x.web[0], -1)]))] = True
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
        v, own = self.v, self.own
        T, out, n = [(np.arange(own), np.arange(own), np.ones(own))], [], own
        half = np.full((2, edges), -1)           # numbers of the half functions outside and inside of the cuts
        done = np.zeros(len(self.cuts), bool)
        if len(self.cuts):
            h = self.half
            half[h['inner'].astype(int), h['edge']] = nf + np.arange(len(h['cut']))

        def side(a, b):
            """Function of the edge from a to b, and 1 where its current flows to the right."""
            e = find(a, b)
            return num[e], np.where(up[e] == (a < b), 1.0, -1.0)

        for x in self.stars:
            w, c = x.web, v[x.centre]
            i = np.arange(w.shape[1])
            k = np.roll(i, -1)
            tip = v[w[-1]]
            cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            within = cross(v[w] - c, v[w[:, k]] - c) / 2  # area of every sector up to every line
            area, long = within[-1], np.linalg.norm(tip - c, axis=1)
            edge, right = side(w[-1], w[-1, k])      # the functions on the polygon

            def coarse(a, b, i):
                """Current to the right over the edges from a to b in the sectors i, for the functions of the large triangles:
                unknowns and densities."""
                d = v[b] - v[a]
                o = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
                m = (v[a] + v[b]) / 2
                side = np.linalg.norm(tip[k[i]] - tip[i], axis=1)
                flow = lambda p, l: l / (2 * area[i]) * ((m - p) * o).sum(1)
                return ((edge[i], right[i] * flow(c, side)), (n + i, -flow(tip[k[i]], long[i])),
                        (n + k[i], flow(tip[i], long[k[i]])))

            rim = np.concatenate([np.broadcast_to(x.centre, (1, len(i))), w])
            f, s = side(rim[:-1].ravel(), rim[1:].ravel())
            T.append((f, n + np.tile(i, len(w)), -s))
            a, b, at, line, corner = x.edges()
            f, s = side(a, b)
            T += [(f, u, y * s) for u, y in coarse(a, b, at)]
            a0, b0, side0 = w[0], w[0, k], np.linalg.norm(v[w[0, k]] - v[w[0]], axis=1)
            if x.cut is None:
                f, s = side(a0, b0)
                T += [(f, u, y * s) for u, y in coarse(a0, b0, i)]
            else:                                # charge density the same all over the large triangle
                share = within[:, at] / area[at]
                flow = share[line, np.arange(len(at))] - 1
                flow = flow + np.where(corner < 0, 0, cross(v[b] - v[a], v[corner] - v[a]) / 2 / area[at])
                out.append((f, x.cut + at, flow * s / np.linalg.norm(v[b] - v[a], axis=1)))
                for z, y in ((0, 1 - within[0] / area), (1, within[0] / area)):
                    f = half[z, find(a0, b0)]
                    out.append((f, x.cut + i, y / side0))
                    T += [(f, u, y * (2 * z - 1)) for u, y in coarse(a0, b0, i)]
                done[x.cut + i] = True
            n += len(i)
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


class Board:
    """One frequency band of a board. h, er: thickness and permittivity (complex) of its layers from the bottom up, sheets:
    {interface: Part with the metal there}, ring: Part around the board, fs: the four frequencies of the matrix, see nodes.

    walls: vertical walls between the sheets with one current each (Wall), the first `vias` of them sides of vias, the
    others ports with 1 A. gaps: further ports, each a voltage of 1 V across a gap in the metal of one sheet, as (part, its
    triangles, direction, length). copper: conductivity and thickness of the metal, None: ideal. bare: region of the board
    that is not covered with metal everywhere, for the radiated power (between two sheets the horizontal field is small).
    far: images of a charge up to this distance are integrated exactly (Layout.far). skin: Part along the edge of the board
    where the currents may differ from layer to layer, and into how many parts every layer is divided for them (Layout.skin)."""

    def __init__(self, h, er, sheets, ring, fs, walls=(), vias=0, gaps=(), copper=None, bare=None, far=0.0, skin=None):
        self.fs = fs = np.asarray(fs, float)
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
        N, wide = self.N, self.T.shape[1] - self.N
        self.Y = memory(8 * self.size)
        self.fill()
        threads(fill.fold, self.Y, self.start, self.low, counter())
        for p, x in zip(self.around, self.rings):  # those of different profiles are orthogonal
            y = -1 / (2j * np.pi * EPS0) * (x ** 2 * layers.h / (1 - layers.er + (layers.er == 1))).sum()
            k = self.T.indices[self.T.indptr[p.pulse]] + np.arange(p.nt)
            self.add(k, k, 1 / p.area, np.full(NF, y))
            self.resist(p, np.full(NF, y))
        if copper:
            gamma = np.sqrt(2j * np.pi * MU0 * fs * copper[0])
            self.zs = gamma / copper[0] / np.tanh(gamma * copper[1] / 2)  # on each side of the metal
            for p in self.metal:
                p.sharpen(copper[1])
                self.resist(p, -fs * self.zs / 2)
        # unknowns scaled to a diagonal of one: single precision is enough for the factorisation then
        k = np.arange(N)
        self.scale = abs(self.entries(k, k) @ self.weights(self.middle)[0]) ** -0.5
        self.ports = P = ns - vias + len(gaps)
        self.sign = np.concatenate([np.ones(ns - vias), -np.ones(len(gaps))])  # 1: driven with a current, -1: a voltage
        self.R, self.D = np.zeros((NF, P, N), complex), np.zeros((NF, P, P), complex)
        port = N + np.arange(wide)
        self.R[:, :wide] = self.entries(k[:, None], port).T
        self.D[:, :wide, :wide] = self.entries(np.minimum(port[:, None], port), np.maximum(port[:, None], port)).T
        self.facing = []
        if copper and len(self.metal) > 1:
            self.face()
        for i, (p, tri, direction, length) in enumerate(gaps, wide):
            d = np.zeros(p.n + 1)
            np.add.at(d, p.fn[tri], p.g[tri] / 2 * ((p.c[tri][:, None] - p.P[tri]) @ np.asarray(direction, float)))
            self.R[:, i] += fs[:, None] * (self.T[p.first:p.first + p.n].T @ d[:-1])[:N] / length
        self.solve = None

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
        info = np.array([[s, p.nt, p.n, p.own, p.first, p.pulse, p.nt * (p in self.around)] for s, p in zip(start, parts)])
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
        wide = max(p.n + 1 + p.nt for p in parts) + 64
        T = self.T
        threads(fill.work, self.Y, self.start, self.low, T.indptr, T.indices, T.data.astype(np.float32),
                np.zeros(T.shape[1], np.int32), counter(), chunks, info, blocks,
                *(np.concatenate(x) for x in zip(*(p.packed for p in parts))), np.concatenate(data),
                np.concatenate(heights), 1 / self.K.du, NEAR, MID, 33 * wide + 8 * wide, wide)

    def entries(self, a, b):
        """Entries (a, b) of the matrix, a <= b: the four frequencies as a further axis."""
        x = self.Y[:8 * self.size].reshape(-1, 8)[self.start[a] + b]
        return x[..., :NF] + 1j * x[..., NF:]

    def add(self, a, b, x, y):
        """Adds x times y, one per frequency, to the entries (a, b) of the matrix, a <= b, each of them once."""
        z = x[:, None] * y
        self.Y[:8 * self.size].reshape(-1, 8)[self.start[a] + b] += np.concatenate([z.real, z.imag], 1)

    def resist(self, p, y):
        """Adds the surface impedance y (one per frequency) of the part p to the matrix."""
        T = self.T[p.first:p.first + p.n]
        S = sparse.triu(T.T @ p.gram() @ T).tocoo()
        self.add(S.row, S.col, S.data, y)

    def face(self):
        """Loss of currents that face each other. A sheet carries its current on its two sides: half of it on each side
        when it is alone, all of it on the inner side in a wide line above its ground. What a side carries more than half is
        the magnetic field of the currents in the other sheets, which adds to the loss of each sheet as much as a current of
        twice this size, half on each side, has."""
        z, wide = self.layers.z, self.T.shape[1] - self.N
        for i, p in self.sheets.items():
            others = [(j, q) for j, q in self.sheets.items() if j != i]
            A, at = np.zeros(((p.nt + 1) // 2 * 4, sum(q.n for _, q in others)), np.float32), 0
            for j, q in others:
                threads(fill.facing, p.c, np.sqrt(p.area) * np.sign(i - j), q.P, q.fn, q.g, abs(z[i] - z[j]), q.n, at,
                        counter(), A)
                at += q.n
            self.facing.append((A, np.concatenate([np.arange(q.first, q.first + q.n) for _, q in others])))
        T = self.T[:, self.N:]
        H, y = self.faced(T.toarray()), -self.fs * self.zs / 2
        self.R[:, :wide] += y[:, None, None] * (self.T[:, :self.N].T @ H).T
        self.D[:, :wide, :wide] += y[:, None, None] * (T.T @ H)

    def faced(self, C):
        """Coefficients C of all functions (one column per solution) times the matrices A^T A of face."""
        out = np.zeros(C.shape, complex)
        for k in range(0, C.shape[1], BLOCK):
            c = C[:, k:k + BLOCK]
            x = np.zeros((self.M, 2, BLOCK), np.float32)
            x[:, 0, :c.shape[1]], x[:, 1, :c.shape[1]] = c.real, c.imag
            for A, rows in self.facing:
                y = summed(fill.squared, (len(rows), 2, BLOCK), np.float32, A, counter(), x[rows])
                out[rows, k:k + BLOCK] += (y[:, 0] + 1j * y[:, 1])[:, :c.shape[1]]
        return out

    def coefficients(self, x, drive):
        """Coefficients of all functions (last axis) from those of the unknowns x and the drives of the ports."""
        x = np.concatenate([x, drive[..., :self.T.shape[1] - self.N]], -1)
        return (self.T @ x.reshape(-1, x.shape[-1]).T).T.reshape(*x.shape[:-1], self.M)

    # ---- sweep ----
    @property
    def middle(self):
        return (self.fs.min() + self.fs.max()) / 2

    def weights(self, f):
        """Factors of the four frequencies in the interpolation to f, (len(f), 4)."""
        f = np.atleast_1d(f)
        return np.array([np.prod([(f - b) / (a - b) for b in self.fs if b != a], 0) for a in self.fs]).T

    def times(self, x):
        """Matrix times the vectors x (scaled unknowns, up to BLOCK columns) at the four frequencies: (N, vectors, 4)."""
        N, m = x.shape
        u = np.zeros((N, 2, BLOCK))
        x = self.scale[:, None] * x
        u[:, 0, :m], u[:, 1, :m] = x.real, x.imag
        y = summed(fill.product, (N, BLOCK, 8), float, self.Y, self.start, counter(), N, u)[:, :m]
        y = y[..., :NF] + 1j * y[..., NF:]
        if self.facing:
            T = self.T[:, :N]
            y += (T.T @ self.faced(T @ x))[:, :, None] * (-self.fs * self.zs / 2)
        return self.scale[:, None, None] * y

    def factorize(self, pivot=False):
        """Factorisation at the middle frequency in single precision, as preconditioner: L L^T, which takes half of the
        matrix, or with pivot, in case that fails, an LU."""
        N, w = self.N, self.weights(self.middle)[0].astype(np.float32)
        if self.solve is None:
            self.factor = memory(2 * N * N, False)
        Z = self.factor[:2 * N * N].view(np.complex64).reshape(N, N)
        threads(fill.middle, self.Y, self.start, counter(), w, self.scale.astype(np.float32), Z)
        # several threads cost a small matrix more afterwards, while they spin, than they save here
        with blas(nb.get_num_threads() if N > 1500 else 1):
            if not pivot:
                L = SymFactor(Z, overwrite=True)
                self.solve = L.solve
                pivot = not L.ok
                if pivot:
                    threads(fill.middle, self.Y, self.start, counter(), w, self.scale.astype(np.float32), Z)
            if pivot:
                for i in range(N):
                    Z[i:, i] = Z[i, i:]
                lu = sla.lu_factor(Z.T, overwrite_a=True, check_finite=False)
                self.solve = lambda b: sla.lu_solve(lu, b.astype(np.complex64), check_finite=False).astype(complex)
        self.pivoted = pivot

    def scattering(self, y, w, f, z0):
        """S-parameters from the products y (..., P, P) of the right sides with the solutions."""
        g = -(np.tensordot(w, self.D, 1) + y) / np.reshape(f, np.shape(f) + (1, 1))
        # row by row: voltage over the drives (1 A, 1 V), or minus the current where the port is driven with a voltage
        c = np.where(self.sign > 0, z0 ** -0.5, z0 ** 0.5)
        g, one = g * c[:, None] * c, np.eye(self.ports)
        return np.linalg.solve(one + g * self.sign, g - np.diag(self.sign))

    def sweep(self, f, z0=50.0, tol=2e-4, most=80):
        """S-parameters (len(f), P, P) over f, referred to z0 (one or one per port). Every step adds up to BLOCK solutions
        of the preconditioner to the reduced basis, for the vectors that make up most of the residuals at all frequencies
        and ports, until the estimated error of S is below tol."""
        P, N, f = self.ports, self.N, np.asarray(f, float)
        z0 = np.broadcast_to(np.asarray(z0, float), P)
        R = self.R * self.scale
        if self.solve is None:
            self.factorize()
        g = f if len(f) <= 60 else np.linspace(f.min(), f.max(), 41)
        F, W, centre = len(g), self.weights(g), self.weights(self.middle)[0]
        V = np.empty((N, most), complex, 'F')
        D = np.empty((N, NF * (P + most)), complex, 'F')  # right sides, then the matrix times the basis
        D[:, :NF * P] = R.reshape(-1, N).T
        E = np.zeros((NF * (P + most),) * 2, complex)
        E[:NF * P, :NF * P] = D[:, :NF * P].conj().T @ D[:, :NF * P]
        A, Q = np.zeros((NF, most, most), complex), np.zeros((NF, P, most), complex)
        X, y, n, error = np.zeros((F, P, 0), complex), np.zeros((F, P, P), complex), 0, np.inf
        load = np.einsum('fa,qp->fqap', W, np.eye(P)).reshape(F, P, -1)  # which columns of D make the right side
        while True:
            # the residuals of all frequencies and ports are the columns of D[:, :k] @ c
            c = np.concatenate([load, np.einsum('fqn,fa->fqna', X, W).reshape(F, P, -1)], 2)
            k = c.shape[2]
            c = c.reshape(-1, k).T
            e, u = np.linalg.eigh(E[:k, :k])
            _, s, v = np.linalg.svd((np.sqrt(np.maximum(e, 0)) * u).conj().T @ c, full_matrices=False)
            m = min(BLOCK, most - n, (s > 1e-6 * s[0]).sum())
            v = v[:m]
            r = D[:, :k] @ (c @ v.conj().T / s[:m])  # orthonormal, the residuals are nearly r @ (s * v)
            x = self.solve(r)
            if n:                                # second-order estimate of the error left
                left = (c.T @ (D[:, :k].T @ x)).reshape(F, P, m) @ (s[:m, None] * v).reshape(m, F, P).transpose(1, 0, 2)
                error = abs(self.scattering(y - left, W, g, z0) - self.scattering(y, W, g, z0)).max()
                if error < tol or n == most:
                    break
            q, T = np.linalg.qr(x)
            for _ in range(2 if n else 0):
                q = np.linalg.qr(q - V[:, :n] @ (V[:, :n].conj().T @ q))[0]
            new, k = slice(k, k + NF * m), k + NF * m
            Zq = self.times(q)
            if not n and not self.pivoted and not np.linalg.norm(Zq @ centre @ T - r) < 0.3 * m ** 0.5:
                self.factorize(pivot=True)
                continue
            V[:, n:n + m], D[:, new] = q, Zq.reshape(N, -1)
            n += m
            E[:k, new] = D[:, :k].conj().T @ D[:, new]
            E[new, :k] = E[:k, new].conj().T
            Q[:, :, n - m:n] = R @ q
            A[:, :n, n - m:n] = (V[:, :n].T @ D[:, new]).reshape(n, m, NF).transpose(2, 0, 1)
            A[:, n - m:n, :n] = A[:, :n, n - m:n].transpose(0, 2, 1)
            X, y = self.reduced(W, A[:, :n, :n], Q[..., :n])
        self.f, self.steps, self.error, self.V, self.z0 = f, n, error, self.scale[:, None] * V[:, :n], z0
        self.x, y = self.reduced(self.weights(f), A[:, :n, :n], Q[..., :n])  # (frequencies, ports, basis)
        self.s = self.scattering(y, self.weights(f), f, z0)
        return self.s

    @staticmethod
    def reduced(w, A, Q):
        """Solutions in the reduced basis (f, port, n) and their products with the right sides (f, port, port)."""
        q = np.tensordot(w, Q, 1)
        x = np.linalg.solve(np.tensordot(w, A, 1), -q.transpose(0, 2, 1)).transpose(0, 2, 1)
        return x, np.einsum('fpn,fqn->fpq', q, x)

    def drives(self):
        """Currents (A) or voltages (V) of the ports (f, port, driven port) for 1 W offered to the driven port, the other
        ports matched, at the frequencies of the last sweep."""
        c = np.where(self.sign > 0, self.z0 ** -0.5, self.z0 ** 0.5) * 2 ** 0.5
        return c[:, None] * (np.eye(self.ports) - self.sign[:, None] * self.s)

    def basis(self):
        """Coefficients of all functions for every vector of the reduced basis and for the ports alone (last axis)."""
        n, P = self.V.shape[1], self.ports
        return np.concatenate([self.coefficients(self.V.T, np.zeros((n, P))),
                               self.coefficients(np.zeros((P, self.N)), np.eye(P))]).T

    def shares(self, k=slice(None)):
        """The solutions at the frequencies k of the sweep as sums of basis: (f, driven port, last axis of basis), for
        1 W offered to the driven port."""
        u = self.drives()[k].transpose(0, 2, 1)
        return np.concatenate([np.einsum('fqp,fpn->fqn', u, self.x[k]), u], 2)

    def solution(self, k=slice(None)):
        """Coefficients of all functions (f, driven port, functions) for 1 W offered to the driven port."""
        return self.shares(k) @ self.basis().T

    def sources(self, k, ports):
        """What radiates at the frequencies k of the sweep for 1 W offered to each of the ports, for far_fields: the
        sources of the vectors of the basis, whose patterns are smooth in frequency. A few nodes serve many
        frequencies: weights (f, node), shares (f, port, vector). mix (node, fs): for the currents in bare."""
        f = self.f[k]
        nodes, at = np.unique(f, return_inverse=True)
        weights = np.eye(len(nodes))[at]
        if len(nodes) > PATTERNS:
            nodes = f.mean() + np.ptp(f) / 2 * np.cos(np.pi * (np.arange(PATTERNS) + 0.5) / PATTERNS)
            weights = np.array([np.prod([(f - b) / (a - b) for b in nodes if b != a], 0) for a in nodes]).T
        return dict(self.radiating, f=f, nodes=nodes, weights=weights, shares=self.shares(k)[:, ports],
                    mix=self.weights(nodes))

    # ---- power and far field ----
    @functools.cached_property
    def radiating(self):
        """What radiates for every vector of the basis (last axis), for pattern."""
        C, layers = self.basis(), self.layers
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
        E = np.concatenate(far_fields([self.sources(np.arange(len(self.f)), np.arange(self.ports))],
                                      np.concatenate([T, np.pi - T]), np.tile(F, 2)), 1)
        w = np.repeat(w * np.pi / 4 * np.sin(theta), len(phi)) * np.pi / 8 / (2 * ETA0)
        return np.einsum('fdq,d->fq', abs(E) ** 2, np.tile(w, 4))

    def copper(self):
        """Power lost in the metal (f, driven port), as in radiated."""
        if not self.lossy:
            return np.zeros((len(self.f), self.ports))
        C, X = self.basis(), self.shares()
        G = C.conj().T @ self.faced(C) if self.facing else 0
        for p in self.metal:
            c = C[p.first:p.first + p.n]
            G = G + c.conj().T @ (p.gram() @ c)
        P = np.einsum('fqm,mn,fqn->fq', X.conj(), G, X, optimize=True).real
        return (self.weights(self.f) @ self.zs.real)[:, None] / 4 * P

    def balance(self):
        """Where the power goes that a matched source offers to a port, the other ports matched, at the frequencies of
        the last sweep: radiated (the total efficiency), copper, substrate, reflected and other ports, each (f, port).
        Errors of the currents matter more here than for S: take tol=1e-6 in the sweep, 2e-4 costs up to 2 % of the
        power."""
        s = abs(self.s) ** 2
        back = np.diagonal(s, axis1=1, axis2=2)
        rad, cu, other = self.radiated(), self.copper(), s.sum(1) - back
        return dict(radiated=rad, copper=cu, substrate=1 - s.sum(1) - rad - cu, reflected=back, ports=other)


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
    theta, phi = np.asarray(theta, float), np.asarray(phi, float)
    u, out = np.sin(theta)[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1), []
    for src in map(current, blocks):
        parts = {n: x for n, x in src.items() if n.startswith(('sheet', 'up', 'ring', 'bare'))}
        c = np.concatenate([p[0] for p in parts.values()])
        mid = (c.min(0) + c.max(0)) / 2          # phases relative to the middle change least with the frequency
        size = np.linalg.norm(np.ptp(np.concatenate([p[0] for n, p in parts.items() if n[:2] != 'up']), 0))
        parts = {n: (p[0] - mid, *p[1:]) for n, p in parts.items()} | dict(h=src['h'], er=src['er'])
        step = max(1, 10 ** 6 // len(c))
        jobs = []
        for f, m in zip(src['nodes'], src['mix']):
            if 'bare' in parts:
                parts = {**parts, 'bare': (parts['bare'][0], src['bare'][1] @ m)}
            jobs += [(parts, f, theta[i:i + step], phi[i:i + step], 0.5 / size) for i in range(0, len(u), step)]
        with blas(1):
            E = list(_POOL.map(lambda job: np.array(pattern(*job)), jobs))
        E = np.concatenate(E, 1).reshape(2, len(src['nodes']), len(u), -1)
        out.append(np.einsum('fm,cmdn,fpn->cfdp', src['weights'], E, src['shares'], optimize=True)
                   * wave(2 * np.pi / C0 * src['f'][:, None] * (u @ mid))[:, :, None])
    return tuple(np.concatenate(out, 1))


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
    ux, uy, k = np.cos(phi)[:, None], np.sin(phi)[:, None], k0 * s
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
                Ju, Jv = Ju + e * u, Jv + e * (ux * y - uy * x)
    Jz = 0
    for n, name in enumerate(ups, N):
        p, x, weight = src[name]
        x = wave(K @ p.T) @ x
        V = V + more[0, inv, :N, n][:, :, None] * x[:, None]
        Jz = Jz + (phase @ (weight * layers.h))[:, None] * x
    Jz = Jz + 1j * w * EPS0 * np.einsum('di,din->dn', phase * (layers.er - 1), V)
    if 'bare' in src:
        p, x = src['bare']
        e, mean = wave(K @ p.T), phase @ layers.h[:, None] / z[-1]
        x, y = e @ x[:, 0], e @ x[:, 1]
        Ju, Jv = Ju + mean * (ux * x + uy * y), Jv + mean * (ux * y - uy * x)
    a = -1j * k0 * ETA0 / (4 * np.pi)
    return a * (c * Ju - s * Jz), a * Jv
