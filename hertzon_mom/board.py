"""Planar metal on a board of finite size: the solver behind boardmodel.BoardModel.

The Green's functions are those of an infinite dielectric slab without a ground plane (2.5D). Metal lies on its two
faces, so the ground is a sheet of finite size like any other. Outside the board, a ring of polarisation currents
cancels the slab, which leaves a board that ends at its edge. Unknowns exist on the metal and in the ring only.

- Kernels: Sommerfeld integrals tabulated over the distance; the charge itself and its next images are integrated
  exactly for close pairs (tables).
- Long narrow triangles along the metal edges, where the charge varies fast across the edge and slowly along it, need
  exact integrals over the narrower triangle of a pair (boardfill).
- One pass over the pairs gives the matrix at three frequencies; f * matrix is quadratic in f in between.
- One factorisation in single precision serves the whole band: it is the preconditioner of a reduced basis whose next
  vector is always solved for at the frequency and port with the largest residual.
- Ring (thickness h << wavelength): horizontal current constant over the thickness, vertical one constant as well.
- Vias and ports from face to face are walls of vertical current that go on in the metal sheets, so that no charge is
  left at their ends. A port may also be a gap in the metal of one face with a voltage across it.
- Copper loss from the surface impedance, with the current that grows towards the real edge of the metal (Part.sharpen)
  and flows mostly on the side of a sheet that faces the current of the other one (Board.face).
- Radiated power from the far field of all currents, those in the metal and the polarisation of the board.
"""
import functools
import os
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import scipy.linalg as sla
import shapely
from scipy import sparse
from scipy.interpolate import CubicSpline
from scipy.special import j0, jv
from threadpoolctl import ThreadpoolController

from . import boardfill as fill

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / MU0 / C0 ** 2
ETA0 = MU0 * C0
NF = 3                                           # frequencies per pass
GRID = 1e-9                                      # m, points closer than this are one
PATTERNS = 4                                     # frequencies of a band whose patterns give those in between
NEAR, MID = 2.5, 1.2                             # pairs further apart than this times their longest side: see boardfill
gauss = functools.lru_cache(None)(np.polynomial.legendre.leggauss)
END = 1 + np.linalg.solve(np.arange(8.0)[None] ** np.arange(8)[:, None], [-0.5, 1 / 12, 0, -1 / 120, 0, 1 / 252, 0,
                                                                         -1 / 240])
"""Weights at the start of an equidistant sum that make it the integral."""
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
        self.first = self.pulse = 0              # matrix row of the first function and of the first vertical pulse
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
        """Integral of the current (x, y) and half the charge on every triangle for coefficients C (rows as in the
        matrix, one column per solution): three arrays (triangles, columns)."""
        x = np.concatenate([C[self.first:self.first + self.n], np.zeros((1, C.shape[1]))])[self.fn]
        x = x * self.g[:, :, None] / 2
        a = self.c[:, None] - self.P
        return (x * a[:, :, 0, None]).sum(1), (x * a[:, :, 1, None]).sum(1), x.sum(1)


class Part(Elements):
    """Triangles (vertices v, corners t) with their edge functions: per triangle up to three functions f with charge g
    (vector amplitude g / 2).

    open: boundary edges carry half functions, their line charge sits on the boundary (rim, elements of their own).
    cuts: segments (a, b, into) where vertical currents join the sheet: every mesh edge there gets a half function on
    each side (numbered last, current density 1 out of the triangle), half has their edges, segments and sides.
    rows: (region, width) of the narrow rows of triangles along the edges of the metal, see sharpen."""

    def __init__(self, v, t, open=False, cuts=(), rows=()):
        c = v[t].mean(1)
        t = t[np.argsort(np.round(c[:, 0] / 3e-3) * 1e3 + c[:, 1])]  # neighbours close in memory
        self.v, self.t, self.cuts, self.rows = v, t, cuts, rows
        P, n = v[t], len(t)
        d = P[:, 1:] - P[:, :1]
        self.area = (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]) / 2
        cen = P.mean(1)
        s = np.linalg.norm(P - np.roll(P, 1, 1), axis=2).max(1)
        a, b = t[:, [1, 2, 0]], t[:, [2, 0, 1]]
        e = np.minimum(a, b) * len(v) + np.maximum(a, b)
        le = np.linalg.norm(v[a] - v[b], axis=2)
        _, first, inv, cnt = np.unique(e.ravel(), return_index=True, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        A, B = v[a.ravel()[first]], v[b.ravel()[first]]
        cut = np.full(len(cnt), -1)
        for k, (x, y, _) in enumerate(cuts):
            u = np.subtract(y, x)
            L = np.linalg.norm(u)
            r = np.stack([A, B]) - x
            q = r @ u / L
            on = (abs(r[..., 0] * u[1] - r[..., 1] * u[0]) < 5 * GRID * L) & (q > -5 * GRID) & (q < L + 5 * GRID)
            cut[on.all(0)] = k
        keep = (cut < 0) & (True if open else cnt == 2)
        k = np.flatnonzero(keep)
        nf = len(k)
        num = np.full(len(cnt), nf)
        num[k[np.argsort(first[k])]] = np.arange(nf)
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
        if open:
            one = np.flatnonzero(keep & (cnt == 1))
            i, j = first[one] // 3, first[one] % 3
            f, g = np.full((len(one), 3), nf), np.zeros((len(one), 3))
            f[:, 0], g[:, 0] = num[one], -le[i, j]
            self.rim = Elements.pieces(v[a[i, j]], v[b[i, j]], nf, f, g)

    def gram(self):
        """Integrals of f.f' over the metal, each triangle times its weight: function numbers and values of the pairs."""
        r = self.P - self.c[:, None]
        s = (r ** 2).sum((1, 2)) / 12
        m = (np.einsum('nkd,nld->nkl', r, r) + s[:, None, None]) * self.weight[:, None, None]
        m *= self.g[:, :, None] * self.g[:, None] / (4 * self.area[:, None, None])
        a, b = np.broadcast_to(self.fn[:, :, None], m.shape), np.broadcast_to(self.fn[:, None], m.shape)
        o = (a < self.n) & (b < self.n)
        return a[o], b[o], m[o]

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


# ---- kernels --------------------------------------------------------------------------------------------------------
KERNELS = ['att', 'btt', 'atb', 'btb', 'am0', 'bm0', 'a00', 'b00', 'zm', 'zz', 'l1', 'lv', 'l2']
AT = {n: i for i, n in enumerate(KERNELS)}
SMOOTH = [AT[n] for n in ('atb', 'btb', 'am0', 'bm0', 'a00', 'b00', 'l1', 'lv', 'l2')]  # without a c / rho part


def spectra(kr, w, er, h):
    """Spectra of KERNELS over kr (last axis) at the angular frequencies w. a, b: horizontal field over horizontal
    current, the part f.f' and the part div f div f'; tt same sheet, tb opposite sheets, m0 sheet over the current of the
    slab (constant over the thickness), 00 that current over itself; zm: vertical field integrated over the slab over
    the divergence of a sheet current on top, zz over a constant vertical current; l1, lv, l2: a vertical current that
    goes on in the sheets, so that no charge is left at its ends, over the divergence on top, over a vertical current and
    over itself. From the fields even and odd in z."""
    w = np.asarray(w)[:, None]
    e1, k0, k2 = er * EPS0, w / C0, kr * kr
    a, jw = h / 2, 1j * w
    jm, ze = jw * MU0, jw * e1
    g0, g2 = np.sqrt(k2 - k0 ** 2), k2 - k0 ** 2 * er
    g = np.sqrt(g2)
    t = np.tanh(g * a)
    p = g0 / EPS0
    do, de = g * t / e1 + p, g / t / e1 + p
    tg = t / g
    A = p / de
    te = g0 * (A - 1) / (jw * EPS0)
    m0 = -2 * A / ze
    t00 = (2 / (e1 * de) - h) / ze
    A = p / do
    to = g0 * (A - 1) / (jw * EPS0)
    zm = A * tg / ze
    zz = (h * k0 ** 2 * er - 2 * k2 * A * tg) / g2 / ze
    E = -jm / g2
    he = -jm / (g0 + g * t)
    h0 = 2 * he * tg
    h00 = E * h - 2 * g0 * E / (g0 + g * t) * tg
    ho = -jm / (g0 + g / t)
    att, atb, ett, etb = (he + ho) / 2, (he - ho) / 2, (te + to) / 2, (te - to) / 2
    btt, btb = (ett - att) / k2, (etb - atb) / k2
    l1, lv = btt - btb + zm, 2 * zm + zz
    return np.stack([att, btt, atb, btb, h0 / 2, (m0 - h0) / 2 / k2, h00, (t00 - h00) / k2, zm, zz, l1, lv,
                     2 * l1 + lv], 1)


def tables(fs, er, h, rmax, fine=25, nc=80, step=0.01, reach=150.0, big=400.0, dr=0.05, rmin=1 / 300):
    """KERNELS at the frequencies fs over equidistant rho in [0, rmax] (fine per slab thickness), without their c / rho
    part, and c. Sommerfeld integrals: a path around the branch points and poles, whose part is a smooth function of rho,
    then the real axis in geometric steps of k and rho, so that J0(k * rho) and the smooth end of the tail (at
    reach / rho) are rows of numbers."""
    w = 2 * np.pi * np.asarray(fs)
    k1 = abs(w / C0 * np.sqrt(er)).max()
    k0 = w.min() / C0
    far = 3e6 / h
    c = spectra(np.array([far + 0j]), w, er, h)[..., 0] * far
    c[:, SMOOTH] = 0
    ke = 1.3 * k1
    b = 1 / rmax
    nc = max(nc, int(5 * ke / b), int(8 / np.sqrt(k0 * rmax)))
    x, wg = gauss(nc)
    t = (x + 1) * np.pi / 2
    kc = ke / 2 * (1 - np.cos(t)) + 1j * b * np.sin(t)
    wc = (ke / 2 * np.sin(t) + 1j * b * np.cos(t)) * wg * np.pi / 2
    step = min(step, 1.5 / (6 * k1 * rmax))
    m = max(1, round(min(dr, 0.5 / ((k1 - k0) * rmax)) / step))
    ni = int(np.ceil(np.log(max(big / h, 6 * k1) / ke) / step))
    nr = int(np.ceil(np.log(rmax / (h * rmin)) / (m * step))) + 1
    kt = ke * np.exp(step * np.arange(ni))
    k = np.concatenate([kc, kt + 0j])
    S = (spectra(k, w, er, h) * k + c[..., None] * np.expm1(-2 * k * h)).reshape(-1, len(k))
    rho = rmax * np.exp(-m * step * np.arange(nr))
    n = int(0.6 * ke * rmax + 20)                # the part of the path at Chebyshev points of rho
    y = np.arange(n) + 0.5
    lower = S[:, :nc] * wc @ jv(0, kc[:, None] * (np.cos(np.pi * y / n) + 1) / 2 * rmax)
    j = np.arange(n)[:, None]
    B = 2 / n * np.cos(np.pi / n * y * j)
    B[0] /= 2
    lower = lower @ B.T @ np.cos(j * np.arccos(np.clip(2 * rho / rmax - 1, -1, 1)))
    i = np.arange(ni)[:, None]
    end = np.clip(np.round(np.log(np.clip(reach / rho, 6 * k1, big / h) / ke) / step), 0, ni).astype(int)
    u = np.clip(np.arange(-ni, ni + 1) * step / np.log(4) + 1, 1e-9, 1 - 1e-9)
    window = 1 / (1 + np.exp(np.clip(1 / (1 - u) - 1 / u, -600, 600)))
    J = j0(ke * rmax * np.exp(step * np.arange(-m * (nr - 1), ni)))
    Q = S[:, nc:] * (kt * step)
    Q[:, :8] *= END
    T = lower + Q @ (J[i - m * np.arange(nr) + m * (nr - 1)] * window[i - end + ni])
    q = 0.5 * (k0 + k1)
    r = np.linspace(0, rmax, max(int(rmax / h * fine), 400))
    T = CubicSpline(np.log(rho[::-1]), (T * np.exp(1j * q * rho))[:, ::-1], axis=1)(np.log(np.maximum(r, rho[-1])))
    T = (T * np.exp(-1j * q * r)).reshape(len(fs), -1, len(r))
    return (T - c[..., None] / np.sqrt(r ** 2 + 4 * h * h)) / (2 * np.pi), c / (2 * np.pi)


class Kernels:
    """The kernels of a board times the frequency, as tables for boardfill.

    Parts c / sqrt(rho^2 + z^2), the charge itself and its next images in the faces of the slab, are integrated exactly
    for close pairs; a second table without them serves these. images: number of images for metal in one plane."""

    def __init__(self, fs, er, h, rmax, images=1):
        T, c = tables(fs, er, h, rmax)
        self.du = du = rmax / (T.shape[2] - 1)
        self.T, self.c = T, c = T * fs[:, None, None], c * fs[:, None]
        y = np.concatenate([T.real, T.imag]).transpose(1, 2, 0)
        y1, y2 = np.zeros_like(y), np.zeros_like(y)
        y1[:, 1:-1] = (y[:, 2:] - y[:, :-2]) / (2 * du)
        y1[:, 0] = (y[:, 1] - y[:, 0]) / du
        y2[:, 1:-1] = (y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]) / du ** 2
        self.y = y, y1, y2
        e = (er - 1) / (er + 1)                  # image of a charge in the face of the slab
        a, b, d = c[:, AT['att']], c[:, AT['btt']] * (1 + e), c[:, AT['btt']] * e * (1 + e)
        self.images = dict(att=[(0, a)], atb=[(h, a)],
                           btt=[(0, c[:, AT['btt']])] + [(2 * n * h, d * e ** (2 * n - 2)) for n in range(1, images + 1)],
                           btb=[(2 * n * h + h, b * e ** (2 * n)) for n in range(images + 1)],
                           zm=[(0, c[:, AT['zm']]), (h, b), (2 * h, -d)],
                           zz=[(0, c[:, AT['zz']]), (h, -2 * b), (2 * h, 2 * d)])

    def table(self, names, reach):
        """Table of the kernels (names with a sign, or None) at all distances, the factors c of their c / rho parts, the
        table without the images for distances up to reach, factors and heights of the images."""
        y, k, du = self.y, (len(names) + 1) // 2, self.du
        n = min(int(reach / du) + 2, y[0].shape[1])
        full = np.zeros((y[0].shape[1], k, 3, 2, 8), np.float32)
        terms, r = [], np.arange(n) * du
        for i, x in enumerate(names):
            if x:
                s, x = (-1, x[1:]) if x[0] == '-' else (1, x)
                for m in range(3):
                    full[:, i // 2, m, i % 2, :2 * NF] = y[m][AT[x]] if s > 0 else -y[m][AT[x]]
                terms += [(z, i, np.concatenate([s * v.real, s * v.imag])) for z, v in self.images.get(x, [])]
        rest = full[:n].copy()
        heights = sorted({z for z, _, _ in terms})
        cs = np.zeros((len(heights), k, 2, 8), np.float32)
        for z, i, v in terms:
            cs[heights.index(z), i // 2, i % 2, :2 * NF] = v
            if z:
                R = 1 / (r * r + z * z)
                s = np.sqrt(R)
                rest[:, i // 2, :, i % 2, :2 * NF] -= np.stack([s, -r * R * s, (2 * r * r - z * z) * R * R * s],
                                                               1)[:, :, None] * v
        one = cs[0] if heights and heights[0] == 0 else np.zeros((k, 2, 8), np.float32)
        return full, one, rest, cs, np.array(heights, float)

    def between(self, p, q, *sums):
        """Sums over the points q: for every (kernel, x) in sums the kernel times x (q, ...), at the points p and the
        frequencies (p, ..., NF)."""
        def part(p):
            u = np.sqrt((p[:, :1] - q[:, 0]) ** 2 + (p[:, 1:] - q[:, 1]) ** 2) / self.du
            i = np.minimum(u.astype(np.int32), self.T.shape[2] - 2)
            u -= i
            return [np.stack([(t[i] * (1 - u) + t[i + 1] * u) @ x for t in self.T[:, AT[name]]], -1) for name, x in sums]
        step = max(16, 10 ** 5 // len(q))
        return [np.concatenate(x) for x in zip(*_POOL.map(part, [p[k:k + step] for k in range(0, len(p), step)]))]


# ---- the board ------------------------------------------------------------------------------------------------------
class Board:
    """One frequency band of a board. top, bottom: Parts with the metal on the two faces (bottom may be None), ring:
    Part around the board, er (complex) and h of the slab, fs: three frequencies, between which the matrix is
    interpolated.

    The cuts of top and bottom, the same ones, are vertical walls between the two sheets with one current each: sides of
    vias, and from number ``walls`` on the ports, 1 A up from the ground to top. gaps: further ports, each a voltage of
    1 V across a gap in the metal of one face, as (part, its triangles, direction, length).
    copper: conductivity and thickness of the metal, None: ideal. bare: region of the board where not both
    faces have metal, for the radiated power (between two sheets the horizontal field is small). images: how many images
    of a charge in the faces of the slab are integrated exactly between metal, per sheet (Layout.images)."""

    def __init__(self, top, bottom, ring, er, h, fs, walls=0, gaps=(), copper=None, bare=None, images=1):
        v = np.concatenate([p.v for p in (top, bottom, ring) if p])
        self.fs = fs = np.asarray(fs, float)
        self.er, self.h, self.ring, self.sheets, self.bare, self.walls = er, h, ring, (top, bottom), bare, walls
        self.metal = [p for p in self.sheets if p]
        self.lossy, self.facing, ns = bool(copper), [], len(top.cuts)
        self.K = K = Kernels(fs, er, h, np.linalg.norm(np.ptp(v, 0)) * 1.02, images)
        at = 0
        for p in (*self.metal, ring):
            if p:
                p.first = at
                at += p.n
        if ring:
            ring.pulse = at
            at += ring.nt
            ring.rim.first = ring.first
        self.N, self.wall = at, None
        if ns:
            k = top.half['inner']
            A, B, own = (top.half[n][k] for n in ('A', 'B', 'cut'))
            wall = self.wall = Elements.pieces(A, B)
            wall.pulse, wall.own, wall.w = at, own, wall.d / np.bincount(own, wall.d)[own]
            at += wall.nt
        self.M = at
        self.Y = memory(6 * at * at + 8)
        self.fill()
        self.G = G = self.Y[:6 * at * at].reshape(at, at, 6)
        if ring:
            y = -1 / (2j * np.pi * EPS0 * (1 - er)) * h / 2
            k = ring.pulse + np.arange(ring.nt)
            z = y / ring.area
            G[k, k, :NF] += z.real[:, None]
            G[k, k, NF:] += z.imag[:, None]
            self.resist(ring, np.full(NF, y))
        if copper:
            gamma = np.sqrt(2j * np.pi * MU0 * fs * copper[0])
            self.zs = gamma / copper[0] / np.tanh(gamma * copper[1] / 2)  # on each side of the metal
            for p in self.metal:
                p.sharpen(copper[1])
                self.resist(p, -fs * self.zs / 4)
        N = self.N
        self.low = memory(2 * N * N, False)
        self.mid = self.low[:2 * N * N].view(np.complex64).reshape(N, N)
        # unknowns scaled to a diagonal of one: single precision is enough for the factorisation then
        k = np.arange(N)
        self.scale = (2 * np.hypot(G[k, k, 1], G[k, k, NF + 1])) ** -0.5
        threads(fill.mirror, self.Y, self.M, counter(), self.mid, N, self.scale)
        self.ports = P = ns - walls + len(gaps)
        self.sign = np.concatenate([np.ones(ns - walls), -np.ones(len(gaps))])  # 1: driven with a current, -1: a voltage
        self.R, self.D = np.zeros((NF, P, N), complex), np.zeros((NF, P, P), complex)
        self.T = sparse.identity(N, format='csr')  # coefficients of the functions from the unknowns and the walls of ports
        if ns:
            self.join()
        if copper and bottom:
            self.face()
        for i, (p, tri, direction, length) in enumerate(gaps):
            d = np.zeros(p.n + 1)
            np.add.at(d, p.fn[tri], p.g[tri] / 2 * ((p.c[tri][:, None] - p.P[tri]) @ np.asarray(direction, float)))
            self.R[:, ns - walls + i, p.first:p.first + p.n] += fs[:, None] * d[:-1] / length
        self.lu = None

    def drop(self):
        """Gives the matrices back. What a sweep has found stays, a further one is not possible."""
        release(*(self.__dict__.pop(n) for n in ('Y', 'low') if n in self.__dict__))
        self.G = self.mid = self.lu = None

    __del__ = drop

    def fill(self):
        """All blocks of the matrix (half of it, see fill.mirror)."""
        top, bottom, ring, wall = *self.sheets, self.ring, self.wall
        pairs = [(top, top, ('att', 'btt'), 1, 0)]  # p, q, kernels, symmetric, vertical currents (fill.work)
        if bottom:
            pairs += [(top, bottom, ('atb', 'btb'), 0, 0), (bottom, bottom, ('att', 'btt'), 1, 0)]
        for p, s in ((top, ''), (bottom, '-')):
            if p and ring:
                pairs += [(p, ring, ('am0', 'bm0', s + 'zm'), 0, 1), (p, ring.rim, (None, 'bm0'), 0, 0)]
        if ring:
            pairs += [(ring, ring, ('a00', 'b00', 'zz'), 1, 2), (ring, ring.rim, (None, 'b00'), 0, 0),
                      (ring.rim, ring.rim, (None, 'b00'), 1, 0)]
        if wall:
            pairs += [(top, wall, (None, None, 'l1'), 0, 1), (bottom, wall, (None, None, '-l1'), 0, 1),
                      (wall, wall, (None, None, 'l2'), 1, 2)]
            if ring:
                pairs.append((ring, wall, (None, None, 'lv'), 0, 2))
        parts, reach = [], {}
        for p, q, names, _, _ in pairs:
            parts += [x for x in (p, q) if not any(x is y for y in parts)]
            reach[names] = max(reach.get(names, 0), (MID + 1.5) * max(p.d.max(), q.d.max()))
        number = {id(p): i for i, p in enumerate(parts)}
        start = np.cumsum([0] + [p.nt for p in parts])
        info = np.array([[s, p.nt, p.n, p.first, p.pulse] for s, p in zip(start, parts)])
        # all tables in one array
        data, heights, at, o, oh = [], [], {}, 0, 0
        for names, t in zip(reach, _POOL.map(self.K.table, reach, reach.values())):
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
        threads(fill.work, self.Y, self.M, np.zeros(self.M, np.int32), counter(), chunks, info, blocks,
                *(np.concatenate(x) for x in zip(*(p.packed for p in parts))), np.concatenate(data),
                np.concatenate(heights), 1 / self.K.du, NEAR, MID, 33 * wide + 8 * wide, wide)

    def resist(self, p, y):
        """Adds the surface impedance y (one per frequency, half of it before Y + Y^T) of the part p to the matrix."""
        a, b, m = p.gram()
        q = m[:, None] * y
        np.add.at(self.G, (a + p.first, b + p.first), np.concatenate([q.real, q.imag], 1))

    def join(self):
        """The half functions beside the walls and the pulses on the walls, combined to unknowns: currents across the
        cuts within a sheet and one current per wall. Matrix rows that are left over stay empty."""
        (top, bottom), G, N, wall = self.sheets, self.G, self.N, self.wall
        ns, both = len(top.cuts), lambda x: x[..., :NF] + 1j * x[..., NF:]
        rows, col, val, row = [], [], [], []
        n = 0
        for p, s in ((top, -1), (bottom, 1)):
            h = p.half
            at = p.first + p.n - len(h['cut']) + np.arange(len(h['cut']))
            o = np.lexsort((h['inner'], h['edge']))  # pairs of halves of one edge: outer, inner
            two = np.flatnonzero(h['edge'][o][1:] == h['edge'][o][:-1])
            i, j = o[two], o[two + 1]
            rows += [at[i], at[j]]
            col += [n + np.arange(len(two))] * 2
            val += [np.ones(len(two)), -np.ones(len(two))]
            row.append(at[i])
            n += len(two)
            k = np.flatnonzero(h['inner'])
            L = np.bincount(h['cut'][k], h['le'][k], ns)
            rows.append(at[k])
            col.append(-1 - h['cut'][k])         # walls: their numbers follow
            val.append(s / L[h['cut'][k]])
            if p is top:
                _, k0 = np.unique(h['cut'][k], return_index=True)
                walls = at[k[k0]]
        rows.append(N + np.arange(wall.nt))
        col.append(-1 - wall.own)
        val.append(wall.w)
        rows, col, val = (np.concatenate(x) for x in (rows, col, val))
        col = np.where(col < 0, n - 1 - col, col)
        nu, row = n + ns, np.concatenate(row + [walls[:self.walls]])
        H, r = np.unique(rows, return_inverse=True)
        B = sparse.csr_matrix((val, (col, r)), (nu, len(H)))
        X = (B @ G[H].reshape(len(H), -1)).reshape(nu, self.M, 2 * NF)
        S = (B @ X[:, H].transpose(1, 0, 2).reshape(len(H), -1)).reshape(nu, nu, 2 * NF)
        h = H[H < N]
        X[:, h] = 0
        G[h] = 0
        G[:, h] = 0
        G[h, h, 1] = 1
        m = len(row)
        G[:, row] = X[:m].transpose(1, 0, 2)
        G[row] = X[:m]
        G[row[:, None], row] = S[:m, :m]
        self.scale[h] = np.hypot(G[h, h, 1], G[h, h, NF + 1]) ** -0.5
        self.mid[h] = (G[h, :N, 1] + 1j * G[h, :N, NF + 1]) * self.scale * self.scale[h, None]
        self.mid[:, h] = self.mid[h].T
        for p in range(nu - m):
            self.R[:, p] = both(X[m + p, :N]).T
            self.R[:, p, row] = both(S[:m, m + p]).T
            self.D[:, p, :nu - m] = both(S[m + p, m:]).T
        own = np.setdiff1d(np.arange(N), H)
        self.T = sparse.csr_matrix((np.append(np.ones(len(own)), val), (np.append(own, rows), np.append(
            own, np.append(row, N + np.arange(nu - m))[col]))), (self.M, N + nu - m))

    def face(self):
        """Loss of currents that face each other. A sheet carries its current on its two sides: half of it on each side
        when it is alone, all of it on the inner side in a wide line above its ground. What a side carries more than half is
        the magnetic field of the currents in the other sheet, which adds to the loss of each sheet as much as a current of
        twice this size, half on each side, has."""
        self.facing, wide = [], self.T.shape[1] - self.N
        for p, q in (self.metal, self.metal[::-1]):
            A = np.zeros((2 * p.nt, q.n), np.float32)
            threads(fill.facing, p.c, q.P, q.fn, q.g, self.h, counter(), A)
            A *= np.repeat(np.sqrt(p.area), 2)[:, None]
            T = self.T[q.first:q.first + q.n]
            self.facing.append((A, T))
            H = A @ T[:, self.N:].toarray()
            y = -self.fs * self.zs / 2
            self.R[:, :wide] += y[:, None, None] * (T[:, :self.N].T @ (A.T @ H)).T
            self.D[:, :wide, :wide] += y[:, None, None] * (H.T @ H)

    def coefficients(self, x, drive):
        """Coefficients of all functions (last axis) from those of the unknowns x and the drives of the ports."""
        x = np.concatenate([x, drive[..., :self.T.shape[1] - self.N]], -1)
        return (self.T @ x.reshape(-1, x.shape[-1]).T).T.reshape(*x.shape[:-1], self.M)

    # ---- sweep ----
    def weights(self, f):
        """Factors of the three frequencies in the interpolation to f, (len(f), 3)."""
        return np.array([np.prod([(f - b) / (a - b) for b in self.fs if b != a], 0) for a in self.fs]).T

    def times(self, x):
        """Matrix times x at the three frequencies, scaled unknowns."""
        x, y = self.scale * x, np.empty((self.N, NF), complex)
        threads(fill.product, self.Y, self.M, counter(), self.N, x, y)
        for A, T in self.facing:
            T = T[:, :self.N]
            H = A @ (T @ x)
            y += (T.T @ (A.T @ H))[:, None] * (-self.fs * self.zs / 2)
        return self.scale[:, None] * y

    def scattering(self, y, w, f, z0):
        """S-parameters from the products y (..., P, P) of the right sides with the solutions."""
        g = -(np.tensordot(w, self.D, 1) + y) / np.reshape(f, np.shape(f) + (1, 1))
        # row by row: voltage over the drives (1 A, 1 V), or minus the current where the port is driven with a voltage
        c = np.where(self.sign > 0, z0 ** -0.5, z0 ** 0.5)
        g, one = g * c[:, None] * c, np.eye(self.ports)
        return np.linalg.solve(one + g * self.sign, g - np.diag(self.sign))

    def sweep(self, f, z0=50.0, tol=2e-4, most=60):
        """S-parameters (len(f), P, P) over f, referred to z0 (one or one per port). One factorisation (middle frequency,
        single precision) preconditions; every step adds the corrected residual at the worst frequency and port to the
        reduced basis until the estimated error of S is below tol."""
        P, N, f = self.ports, self.N, np.asarray(f, float)
        z0 = np.broadcast_to(np.asarray(z0, float), P)
        R = self.R * self.scale
        if self.lu is None:
            # several threads cost a small matrix more afterwards, while they spin, than they save here
            with blas(nb.get_num_threads() if N > 1500 else 1):
                self.lu = sla.lu_factor(self.mid.T, overwrite_a=True, check_finite=False)
        g = f if len(f) <= 60 else np.linspace(f.min(), f.max(), 41)
        W = self.weights(g)
        V = np.empty((N, most), complex, 'F')
        D = np.empty((N, NF * (P + most)), complex, 'F')  # right sides, then the matrix times the basis
        D[:, :NF * P] = R.reshape(-1, N).T
        E = np.zeros((NF * (P + most),) * 2, complex)
        E[:NF * P, :NF * P] = D[:, :NF * P].conj().T @ D[:, :NF * P]
        A, Q = np.zeros((NF, most, most), complex), np.zeros((NF, P, most), complex)
        X = np.zeros((len(g), P, 0), complex)
        n, error, y = 0, np.inf, np.zeros((len(g), P, P), complex)
        load = np.einsum('fa,qp->fqap', W, np.eye(P)).reshape(len(g), P, -1)  # which columns of D make the right side
        while True:
            c = np.concatenate([load, np.einsum('fqn,fa->fqna', X, W).reshape(len(g), P, -1)], 2)
            k = c.shape[2]
            j, q = np.unravel_index(np.einsum('fqa,ab,fqb->fq', c.conj(), E[:k, :k], c, optimize=True).real.argmax(),
                                    (len(g), P))
            r = D[:, :k] @ c[j].T                # residuals of all ports there
            x = sla.lu_solve(self.lu, r[:, q].astype(np.complex64), check_finite=False).astype(complex)
            if n >= P:                           # second-order estimate of the error left there
                better = y[j].copy()
                better[:, q] -= r.T @ x
                better[q] = better[:, q]
                error = abs(self.scattering(better, W[j], g[j], z0) - self.scattering(y[j], W[j], g[j], z0)).max()
                if error < tol or n == most:
                    break
            for _ in range(2):
                x -= V[:, :n] @ (V[:, :n].conj().T @ x)
            V[:, n] = x / np.linalg.norm(x)
            D[:, k:k + NF] = self.times(V[:, n])
            n += 1
            E[:k + NF, k:k + NF] = D[:, :k + NF].conj().T @ D[:, k:k + NF]
            E[k:k + NF, :k + NF] = E[:k + NF, k:k + NF].conj().T
            Q[:, :, n - 1] = R @ V[:, n - 1]
            A[:, :n, n - 1] = (V[:, :n].T @ D[:, k:k + NF]).T
            A[:, n - 1, :n] = A[:, :n, n - 1]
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
        C = self.basis()
        ring, own = self.ring, [(p, p.currents(C)) for p in self.metal]
        out = dict(h=self.h, er=self.er)
        for name, (p, (x, y, q)) in zip(('top', 'bottom'), own):
            out[name] = p.c, p.S, x, y, q
        up = [p for p in (self.wall, ring) if p]
        if up:
            out['up'] = np.concatenate([p.c for p in up]), np.concatenate([C[p.pulse:p.pulse + p.nt] for p in up])
        if self.bare is not None and not self.bare.is_empty:
            with blas(1):
                out['bare'] = self.polarisation(own + [(p, p.currents(C)) for p in ((ring, ring.rim) if ring else ())])
        return out

    def polarisation(self, parts, step=2e-3):
        """Horizontal polarisation currents of the board in the region bare, integrated over cells of about this step:
        centres of the cells and currents (cells, 2, columns, frequencies fs). From the field of the lumped currents and
        charges."""
        x0, y0, x1, y1 = self.bare.bounds
        nx, ny = (max(2, round(l / step)) for l in (x1 - x0, y1 - y0))
        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
        i, j = (x.ravel() for x in np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'))
        c = np.stack([x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy], 1)
        on = shapely.contains_xy(self.bare, c[:, 0], c[:, 1])
        i, j, c = i[on], j[on], c[on]
        k, inv = np.unique([(i + p) * (ny + 1) + j + q for p in (0, 1) for q in (0, 1)], return_inverse=True)
        node = np.stack([x0 + k // (ny + 1) * dx, y0 + k % (ny + 1) * dy], 1)
        A = phi = 0
        for p, (x, y, q) in parts:
            slab = p not in self.metal
            phi = phi + self.K.between(node, p.c, ('b00' if slab else 'bm0', 2 * q))[0]
            if isinstance(p, Part):              # the rim has charge only
                kernel = 'a00' if slab else 'am0'
                A = A + np.stack(self.K.between(c, p.c, (kernel, x), (kernel, y)), 1)
        q = phi[inv.reshape(4, -1)]
        grad = np.stack([(q[2] + q[3] - q[0] - q[1]) / 2 / dx, (q[1] + q[3] - q[0] - q[2]) / 2 / dy], 1)
        return c, 2j * np.pi * EPS0 * (self.er - 1) * (A - grad) * dx * dy / self.h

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
        G, C, X = 0, self.basis(), self.shares()
        for p in self.metal:
            a, b, m = p.gram()
            c = C[p.first:p.first + p.n]
            G = G + c.conj().T @ (sparse.csr_matrix((m, (a, b)), (p.n, p.n)) @ c)
        for (A, _), p in zip(self.facing, self.metal[::-1]):
            H = A @ C[p.first:p.first + p.n]
            G = G + H.conj().T @ H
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


def wave(x):
    """exp(1j * x), faster than numpy's."""
    y = np.empty(x.shape, complex)
    y.real, y.imag = np.cos(x), np.sin(x)
    return y


def far_fields(blocks, theta, phi):
    """E_theta and E_phi times r exp(j k0 r) in the directions theta, phi (rad, 0 to pi and 0 to 2 pi), each
    (frequencies, directions, ports), of the blocks of Board.sources, one after the other."""
    theta, phi = np.asarray(theta, float), np.asarray(phi, float)
    u, out = np.sin(theta)[:, None] * np.stack([np.cos(phi), np.sin(phi)], 1), []
    for src in blocks:
        parts = {n: src[n] for n in ('top', 'bottom', 'up', 'bare') if n in src}
        c = np.concatenate([p[0] for p in parts.values()])
        mid = (c.min(0) + c.max(0)) / 2          # phases relative to the middle change least with the frequency
        size = np.linalg.norm(np.ptp(np.concatenate([p[0] for n, p in parts.items() if n != 'up']), 0))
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


def pattern(src, f, theta, phi, soft):
    """E_theta and E_phi at one frequency, each (directions, columns), of sources: h and er (complex) of the board, 'top'
    and 'bottom' (metal on the two faces: centroids, second moments, integrals of the current x and y, half the charge),
    'up' (vertical currents from face to face: places, currents) and 'bare' (polarisation currents: places, currents x
    and y).

    The currents radiate in free space, those in the metal and the polarisation currents of the board, which make up its
    dielectric. The vertical ones of these come from the voltage between the faces of the slab. In the infinite slab this
    voltage vanishes towards the horizon, within a few degrees, because the wave along the slab never ends. On a board of
    finite size it does not: it is taken at a complex wavenumber, soft (1 / m, half the inverse size of the board) off the
    real axis. Against 3D FEM of patches on four boards the field is then right within 2 % of its peak in all directions."""
    k0, h, er = 2 * np.pi * f / C0, src['h'], src['er']
    s = np.clip(np.sin(theta), 1e-6, 1 - 1e-9)[:, None]
    ux, uy, k = np.cos(phi)[:, None], np.sin(phi)[:, None], k0 * s
    K = np.concatenate([k * ux, k * uy], 1)
    J = []                                       # along and across the direction, top and bottom
    for name in ('top', 'bottom'):
        if name in src:
            c, S, x, y, q = src[name]
            e = wave(K @ c.T)
            r = e * (1 - 0.5 * (K ** 2 @ S[:, [0, 2]].T + 2 * K[:, :1] * K[:, 1:] * S[:, 1]))
            x, y = r @ x + 1j * (e * (K @ S[:, :2].T)) @ q, r @ y + 1j * (e * (K @ S[:, 1:].T)) @ q
            J.append((ux * x + uy * y, ux * y - uy * x))
        else:
            J.append((0, 0))
    Jz = wave(K @ src['up'][0].T) @ src['up'][1] if 'up' in src else 0
    kr, inv = np.unique(np.round(s[:, 0], 13), return_inverse=True)
    kr = kr * k0
    slab, free = ({n: x[inv.reshape(-1), None] for n, x in zip(KERNELS, spectra(kr + 1j * d, [2 * np.pi * f], e, h)[0])}
                  for e, d in ((er, soft), (1 + 1e-9, 0)))
    V = slab['zz'] * Jz - 1j * k * slab['zm'] * (J[0][0] - J[1][0])  # voltage from face to face
    Jz = Jz + 2j * np.pi * f * EPS0 * (er - 1) / h * V
    b = lambda n: free['a' + n] + k * k * free['b' + n]
    z = 1j * k * free['zm'] * Jz
    up = (theta <= np.pi / 2)[:, None]
    # tangential field on the face on whose side the direction lies
    Eu = np.where(up, b('tt') * J[0][0] + b('tb') * J[1][0] + z, b('tb') * J[0][0] + b('tt') * J[1][0] - z)
    Ev = np.where(up, free['att'] * J[0][1] + free['atb'] * J[1][1], free['atb'] * J[0][1] + free['att'] * J[1][1])
    if 'bare' in src:
        c, p = src['bare']
        e = wave(K @ c.T)
        x, y = e @ p[:, 0], e @ p[:, 1]
        Eu, Ev = Eu + b('m0') * (ux * x + uy * y), Ev + free['am0'] * (ux * y - uy * x)
    c = np.where(up, 1, -1) * np.sqrt(1 - s * s)
    a = 1j * k0 / (2 * np.pi) * np.where(up, wave(k0 * c * h), 1)
    return np.where(up, a, -a) * Eu, a * abs(c) * Ev
