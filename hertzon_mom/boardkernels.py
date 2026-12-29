"""Green's functions of the board solver (board.py): dielectric layers that go on without end and have air on both sides.

Interfaces are numbered from 0, the underside, to N, the top; layer i lies between the interfaces i and i + 1. Currents:

- horizontal ones: number 0 to N a sheet on that interface, N + 1 + r a current in the layers, constant over the
  thickness of each, with the density rings[r, i] in layer i
- vertical ones: number v with the density verticals[v, i] in layer i, constant over its thickness. A wall is one from an
  interface to another that goes on in the metal sheets there, so that no charge is left at its ends.

Kernels, each a function of the horizontal distance, named (kind, p, q):

    a, b   horizontal field over horizontal current p, q: the part f.f' and the part div f div f'
    z      vertical field, integrated over the thickness with the density of the vertical current q, over div f of p
    y      the same for two vertical currents
    l      wall q over div f of p;  m: wall p over the vertical current q;  k: wall p over wall q
"""
import heapq

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, jv

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / MU0 / C0 ** 2
NF = 4                                           # frequencies per pass of the matrix fill
END = 1 + np.linalg.solve(np.arange(8.0)[None] ** np.arange(8)[:, None], [-0.5, 1 / 12, 0, -1 / 120, 0, 1 / 252, 0,
                                                                         -1 / 240])
"""Weights at the start of an equidistant sum that make it the integral."""
POINTS = 30000                                   # steps of a table, at most (thin layers on a large board)
LEVEL, COARSER = 200, 8                          # after this many steps, the steps of a table are longer by this factor
IMAGES = 4                                       # images of a charge that are integrated exactly for close pairs, at most
POWERS = np.array([0, 2, 3, 4])                  # of the frequency in the matrix of a band that starts at zero
SAMPLES = np.array([0.038, 0.309, 0.691, 0.962])  # and the frequencies that it comes from, parts of the highest one


class Layers:
    """h, er: thickness and permittivity (complex) of the layers, from the bottom up."""

    def __init__(self, h, er):
        self.h, self.er = np.atleast_1d(np.asarray(h, float)), np.atleast_1d(np.asarray(er, complex))
        self.z = np.append(0, np.cumsum(self.h))
        self.N = len(self.h)

    def fields(self, kr, w, rings, verticals):
        """Spectra a, b (horizontal by horizontal), z (vertical by horizontal) and y (vertical by vertical), each
        (frequencies w, kr, ., .).

        Every layer is a line for each of the two polarisations; the voltages at the interfaces follow from the currents
        put in there. A current within a layer acts like currents at its two ends."""
        N, h, k2 = self.N, self.h, (kr * kr)[..., None]
        w = np.asarray(w, float)[:, None, None]
        rings, V = (np.reshape(np.asarray(x, complex), (-1, N)) for x in (rings, verticals))
        jw, k0 = 1j * w, w / C0
        g2 = k2 - k0 ** 2 * self.er              # (w, kr, layer)
        g, g0 = np.sqrt(g2), np.sqrt(k2 - k0 ** 2)[..., 0]
        e, one = np.exp(-g * h), -np.expm1(-g * h)
        both = one * (1 + e)                     # 1 - exp(-2 g h)
        tg = one / (1 + e) / g                   # tanh(g h / 2) / g
        n, m = np.arange(N), np.arange(N + 1)
        P = np.zeros((*g.shape[:2], N + 1, N + 1 + len(rings)), complex)
        P[..., m, m] = 1
        P[..., :-1, N + 1:] = tg[..., None] * rings.T
        P[..., 1:, N + 1:] += tg[..., None] * rings.T
        Q = np.zeros((*g.shape[:2], N + 1, len(V)), complex)
        Q[..., :-1, :] = V.T / g2[..., None]
        Q[..., 1:, :] -= V.T / g2[..., None]
        out = []
        for ys, y0 in ((g2 / (jw * MU0), g0 / (jw[..., 0] * MU0)), (jw * EPS0 * self.er + 0 * g2, jw[..., 0] * EPS0 / g0)):
            Y = np.zeros((*g.shape[:2], N + 1, N + 1), complex)
            c, s = ys / g * (1 + e * e) / both, ys / g * 2 * e / both
            Y[..., n, n] += c
            Y[..., n + 1, n + 1] += c
            Y[..., n, n + 1] = Y[..., n + 1, n] = -s
            Y[..., 0, 0] += y0
            Y[..., N, N] += y0
            ZP = np.linalg.solve(Y, P)
            E = -P.swapaxes(-1, -2) @ ZP
            if len(rings):
                E[..., N + 1:, N + 1:] += np.einsum('ri,si,fki->fkrs', rings, rings, (2 * tg - h) / ys)
            out.append(E)
        a = out[0]
        b = (out[1] - a) / k2[..., None]
        Qt = Q.swapaxes(-1, -2)
        z = -Qt @ ZP
        y = -k2[..., None] * (Qt @ np.linalg.solve(Y, Q))
        y += np.einsum('ui,vi,fki->fkuv', V, V, h * k0 ** 2 * self.er / (jw * EPS0 * self.er * g2))
        return a, b, z, y

    def static(self, s, reach, tol=1e-3):
        """Potential of a charge on interface s, times 4 pi eps0 / 2: for every interface {height d: c}, the sum of
        c / sqrt(rho^2 + d^2) up to the distance reach, by following the images from face to face."""
        e = np.concatenate([[1], self.er, [1]])
        out, amp, heap = [{} for _ in range(self.N + 1)], {}, []

        def send(d, n, up, a):                   # from interface n on, towards the next one
            i = n if up else n - 1
            if 0 <= i < self.N and abs(a) > tol:
                d += self.h[i]
                key = (round(d * 1e10), n + 1 if up else n - 1, up)
                if d <= reach:
                    if key not in amp:
                        heapq.heappush(heap, key)
                    amp[key] = amp.get(key, 0) + a

        a = 1 / (e[s] + e[s + 1])
        out[s][0] = a
        send(0, s, True, a)
        send(0, s, False, a)
        while heap:
            key = heapq.heappop(heap)
            d, n, up = key
            a = amp.pop(key)
            i, o = (e[n], e[n + 1]) if up else (e[n + 1], e[n])
            r = (i - o) / (i + o)
            out[n][d] = out[n].get(d, 0) + (1 + r) * a
            send(d * 1e-10, n, up, (1 + r) * a)
            send(d * 1e-10, n, not up, r * a)
        return [{d * 1e-10: c for d, c in x.items()} for x in out]


def names(N, sheets, rings, walls):
    """Names of all kernels for metal on these interfaces of N layers and these numbers of currents in the layers and
    walls. The vertical currents are those in the layers, then the walls."""
    H = [*sorted(sheets), *range(N + 1, N + 1 + rings)]
    V, W = range(rings), range(rings, rings + walls)
    pairs = lambda x: [(i, j) for i in x for j in x if i <= j]
    return ([(k, *p) for k in 'ab' for p in pairs(H)] + [('z', p, v) for p in H for v in V] + [('y', *p) for p in pairs(V)]
            + [('l', p, s) for p in H for s in W] + [('m', s, v) for s in W for v in V] + [('k', *p) for p in pairs(W)])


def spectra(layers, keys, kr, w, rings, walls):
    """Spectra (frequencies w, keys, kr) of the kernels with these names; walls: their interfaces (from, to)."""
    n = np.arange(layers.N)
    span = [(lo <= n) & (n < hi) for lo, hi in walls]
    a, b, z, y = layers.fields(kr, w, rings, np.concatenate([np.reshape(rings, (-1, layers.N)), np.reshape(
        span, (-1, layers.N))]))
    R = len(rings)
    ends = lambda s: walls[s - R]

    def one(key):
        kind, p, q = key
        if kind in 'ab':
            return (a if kind == 'a' else b)[..., p, q]
        if kind == 'z':
            return z[..., q, p]
        if kind == 'y':
            return y[..., p, q]
        if kind == 'l':
            lo, hi = ends(q)
            return b[..., p, hi] - b[..., p, lo] + z[..., q, p]
        lo, hi = ends(p)
        if kind == 'm':
            return z[..., q, hi] - z[..., q, lo] + y[..., p, q]
        return one(('l', hi, q)) - one(('l', lo, q)) + z[..., p, ends(q)[1]] - z[..., p, ends(q)[0]] + y[..., p, q]

    return np.stack([one(k) for k in keys], 1)


def images(layers, keys, w, rings, reach, far=0.0):
    """What the kernels are close to the source: {name: {height d: c (frequencies)}}, the sum of c / sqrt(rho^2 + d^2).
    reach: thickness of the board, which sets how far the images go, far: how far at least between sheets. The kernels left out are smooth there."""
    N, jw = layers.N, 1j * np.asarray(w)
    phi = [layers.static(s, max(3.01 * reach, far)) for s in range(N + 1)]
    out = {}

    def add(key, terms, factor, most):           # terms: (factor, interface, interface)
        x = {}
        for f, o, s in terms:
            for d, c in phi[s][o].items():
                if d < most:
                    x[d] = x.get(d, 0) + f * c
        x = {d: c * factor for d, c in x.items() if d == 0 or abs(c) > 1e-3}
        out[key] = {0.0: 0 * factor, **x}

    for key in keys:
        kind, p, q = key
        if kind in 'ab' and q <= N:
            if kind == 'a':
                d = layers.z[q] - layers.z[p]
                out[key] = {0.0: 0 * jw, d: -jw * MU0 / 2}
            else:
                add(key, [(1, p, q)], -1 / (jw * EPS0), max(3.01 * reach, far))
        elif kind == 'z' and p <= N:
            add(key, [t for i, x in enumerate(rings[q]) for t in ((x, i + 1, p), (-x, i, p))], 1 / (jw * EPS0), 2.01 * reach)
        elif kind == 'y':
            add(key, [(s * t * x * u, i + k, j + l) for i, x in enumerate(rings[p]) for j, u in enumerate(rings[q])
                      for k, s in ((0, 1), (1, -1)) for l, t in ((0, 1), (1, -1))], -1 / (jw * EPS0), 2.01 * reach)
    return out


def tables(layers, keys, fs, rings, walls, c, rmax, r, nc=80, step=0.01, reach=150.0, big=400.0, dr=0.05, rmin=1 / 300):
    """The kernels at the frequencies fs and the distances r, from 0 to rmax, without their part c / rho (c: frequencies,
    kernels). Sommerfeld integrals: a path around the branch points and poles, whose part is a smooth function of rho, then
    the real axis in geometric steps of k and rho, so that J0(k * rho) and the smooth end of the tail (at reach / rho) are
    rows of numbers. rmin: what counts as distance 0, over the thickness of the board. It is the same for thin layers: a
    current in the layers over itself grows like log(rho) there, and the matrix fill takes the value at 0 for the mean over
    a small area."""
    w = 2 * np.pi * np.asarray(fs)
    h, H = layers.h.min(), layers.z[-1]
    k1 = abs(w / C0 * np.sqrt(np.append(layers.er, 1))[:, None]).max()
    k0 = w.min() / C0
    ke = 1.3 * k1
    b = 1 / rmax
    nc = max(nc, int(5 * ke / b), int(8 / np.sqrt(k0 * rmax)))
    x, wg = np.polynomial.legendre.leggauss(nc)
    t = (x + 1) * np.pi / 2
    kc = ke / 2 * (1 - np.cos(t)) + 1j * b * np.sin(t)
    wc = (ke / 2 * np.sin(t) + 1j * b * np.cos(t)) * wg * np.pi / 2
    step = min(step, 1.5 / (6 * k1 * rmax))
    m = max(1, round(min(dr, 0.5 / ((k1 - k0) * rmax)) / step))
    ni = int(np.ceil(np.log(max(big / h, 6 * k1) / ke) / step))
    nr = int(np.ceil(np.log(rmax / min(H * rmin, h)) / (m * step))) + 1
    kt = ke * np.exp(step * np.arange(ni))
    k = np.concatenate([kc, kt + 0j])
    S = spectra(layers, keys, k, w, rings, walls)
    S = (S * k + c[..., None] * np.expm1(-2 * k * H)).reshape(-1, len(k))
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
    T = CubicSpline(np.log(rho[::-1]), (T * np.exp(1j * q * rho))[:, ::-1], axis=1)(np.log(np.maximum(r, rho[-1])))
    T = (T * np.exp(-1j * q * r)).reshape(len(fs), -1, len(r))
    return (T - c[..., None] / np.sqrt(r ** 2 + 4 * H * H)) / (2 * np.pi)


class Kernels:
    """All kernels of a board times the frequency, as tables for boardfill: value, slope and curvature at nodes with
    distances (r) that grow in steps of du, from the LEVEL-th on COARSER times as long, and the same again, see
    boardfill.node. The kernels are smooth on the scale of the distance, so the error is the same everywhere.

    Parts c / sqrt(rho^2 + z^2), the charge itself and its next images in the faces of the layers, are integrated exactly
    for close pairs; a second table without them serves these."""

    def __init__(self, layers, fs, sheets, rings, walls, rmax, fine=None, far=0.0):
        fine = fine or (25 if layers.N == 1 else 12)
        self.far = far
        self.keys = names(layers.N, sheets, len(rings), len(walls))
        self.at = {k: i for i, k in enumerate(self.keys)}
        w = 2 * np.pi * np.asarray(fs)
        self.images = {k: {d: c * fs / (2 * np.pi) for d, c in x.items()}
                       for k, x in images(layers, self.keys, w, rings, layers.z[-1], far).items()}
        c = np.zeros((len(fs), len(self.keys)), complex)
        for k, x in self.images.items():
            c[:, self.at[k]] = x[0.0] / fs * 2 * np.pi
        n = min(max(int(rmax / layers.h.min() * fine), 400), max(int(rmax / layers.z[-1] * 25), POINTS)) - 1
        self.du = du = rmax / n
        self.nodes = k = np.concatenate([np.arange(LEVEL + 1), COARSER * np.arange(LEVEL + 1),
                                         COARSER ** 2 * np.arange(n // COARSER ** 2 + 2)])
        steps, at = np.unique(np.concatenate([np.maximum(k - 1, 0), k, k + 1]), return_inverse=True)
        T = tables(layers, self.keys, fs, rings, walls, c, rmax, np.minimum(steps, n) * du) * np.reshape(fs, (-1, 1, 1))
        a, m, b = T[:, :, at].reshape(len(fs), len(self.keys), 3, -1).transpose(2, 1, 3, 0)
        self.T = np.stack([m, (b - a) / (2 * du), (b - 2 * m + a) / du ** 2])  # (3, kernels, nodes, frequencies)
        self.T[1, :, 0], self.T[2, :, 0] = (b - m)[:, 0] / du, 0

    def expand(self):
        """From the values at the SAMPLES of a band that starts at zero to the factors of the POWERS of the frequency. The
        kernels of the magnetic field begin with the square. Those of the electric field have a linear term, but it is the same
        at all distances and so does nothing between currents that leave no charge in total."""
        V = SAMPLES[:, None] ** POWERS
        full, magnetic = np.linalg.inv(V), np.zeros((NF, NF))
        magnetic[1:] = np.linalg.pinv(SAMPLES[:, None] ** (POWERS[1:] - 2)) / SAMPLES ** 2
        for i, key in enumerate(self.keys):
            M = magnetic if key[0] in 'almk' else full
            self.T[:, i] = self.T[:, i] @ M.T
            if key in self.images:
                self.images[key] = {d: M @ c for d, c in self.images[key].items()}

    def table(self, names):
        """Table of the kernels (names, or None), the factors c of their c / rho parts, the table without the images, factors
        and heights of the images."""
        k, r = (len(names) + 1) // 2, self.nodes * self.du
        full = np.zeros((len(r), k, 3, 2, 2 * NF), np.float32)
        terms = []
        for i, x in enumerate(names):
            if x:
                y = self.T[:, self.at[x]].transpose(1, 0, 2)
                full[:, i // 2, :, i % 2, :NF], full[:, i // 2, :, i % 2, NF:] = y.real, y.imag
                terms += [(z, i, np.concatenate([v.real, v.imag])) for z, v in self.images.get(x, {}).items() if abs(v).any()]
        rest = full.copy()
        size = {}
        for z, i, v in terms:
            size[z] = max(size.get(z, 0), abs(v).max() / max(abs(c).max() for _, j, c in terms if j == i))
        heights = sorted(size)
        first = IMAGES + (heights[:1] == [0])
        heights = heights[:first] + [z for z in heights[first:] if z < self.far and size[z] > 0.01]
        cs = np.zeros((len(heights), k, 2, 2 * NF), np.float32)
        for z, i, v in terms:
            if z not in heights:
                continue
            cs[heights.index(z), i // 2, i % 2] = v
            if z:
                R = 1 / (r * r + z * z)
                s = np.sqrt(R)
                rest[:, i // 2, :, i % 2] -= np.stack([s, -r * R * s, (2 * r * r - z * z) * R * R * s], 1)[:, :, None] * v
        one = cs[0] if heights and heights[0] == 0 else np.zeros((k, 2, 2 * NF), np.float32)
        return full, one, rest, cs, np.array(heights, float)

    def between(self, p, q, *sums, pool):
        """Sums over the points q: for every (kernel, x) in sums the kernel times x (q, ...), at the points p and the
        frequencies (p, ..., NF). pool: executor that shares the work."""
        def part(p):
            s = np.sqrt((p[:, :1] - q[:, 0]) ** 2 + (p[:, 1:] - q[:, 1]) ** 2) / self.du
            level = (s > LEVEL).astype(np.int32) + (s > LEVEL * COARSER)
            i = (s / np.array([1, COARSER, COARSER ** 2])[level] + 0.5).astype(np.int32) + level * (LEVEL + 1)
            d = (s - self.nodes[i]) * self.du
            out = []
            for name, x in sums:
                a, b, c = self.T[:, self.at[name]]
                out.append(np.stack([(a[:, f][i] + d * (b[:, f][i] + 0.5 * d * c[:, f][i])) @ x for f in range(NF)], -1))
            return out
        step = max(16, 10 ** 5 // len(q))
        return [np.concatenate(x) for x in zip(*pool.map(part, [p[k:k + step] for k in range(0, len(p), step)]))]
