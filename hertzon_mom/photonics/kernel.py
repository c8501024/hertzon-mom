"""Interaction of polarisation currents in flat layers: polynomials over the cells of a square grid and over the height.

The current of a cell is a component x, y or z times orthonormal Legendre polynomials in x, y and over the height of a layer.
The kernel between two cells is the Galerkin integral of (k^2 + grad div) exp(-jkr) / (4 pi r). The derivatives are moved
to the polynomials, so that only integrals of 1/r remain; they are computed with Gauss points, next to the singular point in
Duffy coordinates. The kernel depends on the distance of two cells in the plane only, in steps of the grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
from numpy.polynomial import legendre as L


@dataclass(frozen=True)
class Basis:
    """comp: 0, 1, 2 for x, y, z; layer: index of the layer; order: degree over its height; px, py: degrees in the cell."""
    comp: int
    layer: int
    order: int
    px: int = 0
    py: int = 0


def bases(heights, orders=(0, 1, 2), symmetry=None, plane=1):
    """The functions over the height. A single layer is symmetric about its middle: 'TE' keeps the even horizontal and the
    odd vertical currents, 'TM' the opposite; None keeps all of them (needed for several layers). PLANE is the largest total
    degree in x and y; the vertical currents and the higher horizontal ones are small and get one degree less."""
    out = []
    for comp in range(3):
        for layer in range(len(heights)):
            for p in orders:
                if symmetry is None or (p % 2 == 0) == ((comp < 2) == (symmetry == "TE")):
                    top = plane if (comp < 2 and p < 2) or plane < 2 else plane - 1
                    out += [Basis(comp, layer, p, t - py, py) for t in range(top + 1) for py in range(t + 1)]
    return out


def poly(z, z0, z1, p, deriv=0):
    c = np.zeros(p + 1)
    c[p] = np.sqrt((2 * p + 1) / (z1 - z0))
    return L.legval((2 * z - z0 - z1) / (z1 - z0), L.legder(c, deriv) if deriv else c) * (2 / (z1 - z0)) ** deriv


def correlation(zeta, la, pa, lb, pb, deriv=False):
    """c(zeta) = int p_a(z) p_b(z - zeta) dz, or its derivative."""
    lo, hi = np.maximum(la[0], lb[0] + zeta), np.minimum(la[1], lb[1] + zeta)
    ok = hi > lo
    x, w = L.leggauss(pa + pb + 2)
    z = (lo + hi)[:, None] / 2 + (hi - lo)[:, None] / 2 * x
    fa = poly(z, *la, pa)
    if not deriv:
        return ok * (hi - lo) / 2 * ((fa * poly(z - zeta[:, None], *lb, pb)) @ w)
    v = -(hi - lo) / 2 * ((fa * poly(z - zeta[:, None], *lb, pb, 1)) @ w)
    v += np.where(lb[1] + zeta < la[1], poly(hi, *la, pa) * poly(np.array(lb[1]), *lb, pb), 0)
    v -= np.where(lb[0] + zeta > la[0], poly(lo, *la, pa) * poly(np.array(lb[0]), *lb, pb), 0)
    return ok * v


def _gauss(a, b, n):
    x, w = L.leggauss(n)
    return (a + b) / 2 + (b - a) / 2 * x, (b - a) / 2 * w


def plane_correlation(p, q):
    """c(x) = int P_p(s) P_q(s - x) ds of the orthonormal polynomials of the unit cell, its second derivative and its slope.

    Returns {kind: (rise, fall, mirrored rise)}: coefficients in u of the parts -1 < x < 0 (x = u - 1), 0 < x < 1 (x = u)
    and -1 < x < 0 again with x = -u; and the jumps of the slope at x = -1, 0, 1."""
    from numpy.polynomial import polynomial as Q
    unit = lambda n: L.leg2poly([0] * n + [np.sqrt(2 * n + 1)])        # noqa: E731
    shift = lambda c, a, b: _compose(c, [a, b])                        # noqa: E731
    f, g = shift(unit(p), -1, 2), shift(unit(q), -1, 2)                # on 0 < s < 1
    n = p + q + 1
    x = (np.cos(np.pi * (np.arange(n + 1) + 0.5) / (n + 1)) + 1) / 2
    s, w = _gauss(0, 1, n + 1)
    right = [np.sum(w * (1 - v) * Q.polyval(v + (1 - v) * s, f) * Q.polyval((1 - v) * s, g)) for v in x]
    left = [np.sum(w * (1 - v) * Q.polyval((1 - v) * s, f) * Q.polyval(v + (1 - v) * s, g)) for v in x]     # x = -v
    V = np.vander(x, n + 1, increasing=True)
    R, M = np.linalg.solve(V, right), np.linalg.solve(V, left)
    rise = _compose(M, [1, -1])                                        # u = x + 1 = 1 - v
    out = {0: (rise, R, M), 1: (Q.polyder(rise), Q.polyder(R), -Q.polyder(M)),
           2: (Q.polyder(rise, 2), Q.polyder(R, 2), Q.polyder(M, 2))}
    d = [Q.polyval(t, c) for t, c in ((0., out[1][0]), (1., out[1][0]), (0., out[1][1]), (1., out[1][1]))]
    size = n + 1
    pad = lambda c: np.concatenate([c, np.zeros(size - len(c))])       # noqa: E731
    return {k: tuple(pad(np.atleast_1d(c)) for c in v) for k, v in out.items()}, (d[0], d[2] - d[1], -d[3])


def _compose(c, inner):
    from numpy.polynomial import polynomial as Q
    out = np.zeros(1)
    for a in np.asarray(c)[::-1]:
        out = Q.polyadd(Q.polymul(out, inner), [a])
    return np.concatenate([out, np.zeros(max(0, len(c) - len(out)))])[:len(c)]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _cells(M, N, skip, size, d, k, u, wu, zq, C, out):
    """Moments u^p v^q over the cells [i, i+1] x [j, j+1] and the heights zq with the weights C; SKIP: cells done before."""
    nc, np_, nq, nu = C.shape[0], out.shape[1], len(zq), len(u)
    f = d * d / (4 * np.pi)
    for i in nb.prange(min(M, size)):
        g = np.empty(nq, np.complex128)
        h = np.empty(nc, np.complex128)
        for j in range(min(N, size)):
            if i < skip and j < skip:
                continue
            for a in range(nu):
                x2 = ((i + u[a]) * d) ** 2
                for b in range(nu):
                    r2 = x2 + ((j + u[b]) * d) ** 2
                    w = f * wu[a] * wu[b]
                    for q in range(nq):
                        r = np.sqrt(r2 + zq[q] ** 2)
                        g[q] = w / r * complex(np.cos(k * r), -np.sin(k * r))
                    for c in range(nc):
                        s = 0j
                        for q in range(nq):
                            s += C[c, q] * g[q]
                        h[c] = s
                    up = 1.0
                    for p in range(np_):
                        vq = up
                        for q in range(np_):
                            for c in range(nc):
                                out[c, p, q, i, j] += h[c] * vq
                            vq *= u[b]
                        up *= u[a]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _faces(M, N, skip, size, d, k, u, wu, zq, C, out):
    """Moments v^q over the faces x = i, y in [j, j+1]."""
    nc, np_, nq, nu = C.shape[0], out.shape[1], len(zq), len(u)
    f = d / (4 * np.pi)
    for i in nb.prange(min(M, size)):
        for j in range(min(N, size)):
            if i < skip and j < skip:
                continue
            for b in range(nu):
                r2 = (i * d) ** 2 + ((j + u[b]) * d) ** 2
                for q in range(nq):
                    r = np.sqrt(r2 + zq[q] ** 2)
                    g = f * wu[b] / r * complex(np.cos(k * r), -np.sin(k * r))
                    for c in range(nc):
                        s = C[c, q] * g
                        for p in range(np_):
                            out[c, p, i, j] += s
                            s *= u[b]


class Kernel:
    """Kernel for a grid of pitch d and the background wave number k: table(M, N) for the distances 0..M-1, 0..N-1."""

    def __init__(self, d, heights, funcs, k):
        self.d, self.k, self.heights, self.funcs = d, float(k), [tuple(h) for h in heights], list(funcs)
        self.mirror = None                      # heights of the sources when they are mirrored at an interface
        self.curl = False
        self._terms([(a, b) for a in range(len(self.funcs)) for b in range(a, len(self.funcs))])
        par = lambda f: np.array([(f.comp == 0) + f.px, (f.comp == 1) + f.py])      # noqa: E731
        P = np.array([par(f) for f in self.funcs]).T % 2
        self.sign = np.where(P[:, :, None] == P[:, None], 1, -1).astype(np.int8)     # parity in the two distances
        ends = {round(abs(p - q), 12) for A in self.heights for B in self.heights for p in A for q in B}
        self.top = max(A[1] - B[0] for A in self.heights for B in self.heights)
        self.ends = sorted(ends | {0.0})
        self.degree = 2 * max(max(f.px, f.py) for f in self.funcs) + 2

    def _terms(self, pairs):
        """Which pairs of functions to compute: correlations over the height to integrate, and (a, b, kind, job)."""
        self.jobs, self.terms = {}, []
        for a, b in pairs:
            A, B = self.funcs[a], self.funcs[b]
            pair = (A.comp, B.comp) if self.curl else tuple(sorted((A.comp, B.comp)))
            slope = pair in ((0, 1), (1, 0)) if self.curl else pair in ((0, 2), (1, 2))
            self.terms.append((a, b, pair, self.jobs.setdefault((A.layer, A.order, B.layer, B.order, slope), len(self.jobs))))

    def observe(self, rows, curl=False):
        """Only the field that the first ROWS functions receive from the others; with CURL its curl."""
        self.curl = curl
        self._terms([(a, b) for a in range(rows) for b in range(rows, len(self.funcs))])
        return self

    def small(self, d, funcs):
        """The same for a grid of pitch d and other functions."""
        return Kernel(d, self.heights, funcs, self.k)

    def reflected(self, M, N):
        """What layers above and below the cladding add to table(M, N); see stack.LayeredKernel."""
        return 0.0

    def floor(self, limit):
        """Guided modes have a larger wave number than this. LIMIT: the wave number in the cores."""
        return self.k

    def _weights(self, cuts, n):
        """Gauss points over the height between the cuts and the correlations at them, folded to positive heights."""
        z, w = (np.concatenate(v) for v in zip(*[_gauss(a, b, n) for a, b in zip(cuts[:-1], cuts[1:])]))
        return z, np.ascontiguousarray(self._corr(z) * w)

    def _corr(self, z):
        C = np.empty((len(self.jobs), len(z)))
        for (la, pa, lb, pb, deriv), i in self.jobs.items():
            A, B = self.heights[la], (self.mirror or self.heights)[lb]
            C[i] = correlation(z, A, pa, B, pb, deriv) + correlation(-z, A, pa, B, pb, deriv)
        return C

    def table(self, M, N):
        """K[a, b, m, n]; the value at negative distances follows from sign."""
        d, k, nc, D = self.d, self.k, len(self.jobs), self.degree
        mom = np.zeros((nc, D, D, M, N), complex)
        fx, fy = np.zeros((nc, D, M + 1, N), complex), np.zeros((nc, D, N + 1, M), complex)
        near = sorted({0.0} | {s * d for s in (1, 2, 4, 8, 16, 32, 64, 128) if s * d < self.top * 0.999} | set(self.ends))
        near = [z for i, z in enumerate(near) if i == 0 or z - near[i - 1] > 1e-9]
        self._singular(near, mom, fx, fy)
        done = 1
        for size, nu, cuts, nz in ((4, 7 + D, near, 8), (12, 3 + D // 2, near, 5), (max(M, N) + 1, 1 + D // 2, self.ends, 7)):
            u, wu = _gauss(0, 1, nu)
            zq, C = self._weights(cuts, nz)
            _cells(M, N, done, size, d, k, u, wu, zq, C, mom)
            _faces(M + 1, N, done, size, d, k, u, wu, zq, C, fx)
            _faces(N + 1, M, done, size, d, k, u, wu, zq, C, fy)
            done = size
        return self._assemble(M, N, mom, fx, fy.swapaxes(2, 3))

    def _singular(self, cuts, mom, fx, fy):
        """The cell and the faces at the singular point: up to the first cut in Duffy coordinates, above with Gauss points."""
        d, k, h, D = self.d, self.k, cuts[1], self.degree
        g = lambda r: np.exp(-1j * k * r) / (4 * np.pi * r)   # noqa: E731
        x, w = _gauss(0, 1, 14)
        size = np.array([d, d, h])
        t, a, b = (v.ravel() for v in np.meshgrid(x, x, x, indexing="ij"))
        W = np.einsum("i,j,k->ijk", w * x ** 2, w, w).ravel()
        out = np.zeros(mom.shape[:3], complex)
        for lead in range(3):                                  # three pyramids with the tip in the singular point
            p = [None] * 3
            p[lead], p[(lead + 1) % 3], p[(lead + 2) % 3] = t, t * a, t * b
            r = np.sqrt(sum((p[i] * size[i]) ** 2 for i in range(3)))
            f = self._corr(p[2] * h) * (W * d * d * h * g(r))
            X, Y = (np.vander(v, D, increasing=True) for v in p[:2])
            out += np.einsum("cq,qi,qj->cij", f, X, Y, optimize=True)
        t, a = (v.ravel() for v in np.meshgrid(x, x, indexing="ij"))
        W = np.outer(w * x, w).ravel()
        face = np.zeros(fx.shape[:2], complex)
        for p in ((t, t * a), (t * a, t)):
            f = self._corr(p[1] * h) * (W * d * h * g(np.hypot(p[0] * d, p[1] * h)))
            face += f @ np.vander(p[0], D, increasing=True)
        if len(cuts) > 2:
            zq, C = self._weights(cuts[1:], 12)
            V = np.vander(x, D, increasing=True) * w[:, None] * d
            G = g(np.sqrt((x[:, None, None] * d) ** 2 + (x[:, None] * d) ** 2 + zq ** 2))
            out += np.einsum("cq,abq,ai,bj->cij", C, G, V, V, optimize=True)
            face += np.einsum("cq,aq,ai->ci", C, g(np.sqrt((x[:, None] * d) ** 2 + zq ** 2)), V, optimize=True)
        mom[:, :, :, 0, 0], fx[:, :, 0, 0], fy[:, :, 0, 0] = out, face, face

    def _assemble(self, M, N, mom, fx, fy):
        d, k = self.d, self.k
        corr = {}

        def plane(p, q):
            if (p, q) not in corr:
                corr[p, q] = plane_correlation(p, q)
            return corr[p, q]

        def over(f, coef, ax):
            """Integral over two cells at each node with the polynomials COEF; the moments are on axis 0, the nodes on AX."""
            rise, fall, mirror = (np.tensordot(c, f[:len(c)], (0, 0)) for c in coef)
            left = np.roll(rise, 1, ax)
            np.moveaxis(left, ax, 0)[0] = np.moveaxis(mirror, ax, 0)[0]
            return left + fall

        def nodes(f, jumps, ax):
            f = np.moveaxis(f, ax, 0)
            v = jumps[1] * f[:-1] + jumps[2] * f[1:]
            v[1:] += jumps[0] * f[:-2]
            v[0] += jumps[0] * f[1]
            return np.moveaxis(v, 0, ax)

        nf = len(self.funcs)
        K = np.zeros((nf, nf, M, N), complex)
        cache = {}

        def mass(job, x, y):
            """int c_x c_y g with the derivatives (kx, ky) of the correlations moved to them."""
            (px, qx, kx), (py, qy, ky) = x, y
            key = (job, x, y)
            if key not in cache:
                cx, jx = plane(px, qx)
                cy, jy = plane(py, qy)
                v = over(over(np.moveaxis(mom[job], 1, 0), cy[ky], 2), cx[kx], 0)
                if kx == 2:
                    v = v + d * nodes(over(fx[job], cy[ky], 1), jx, 0)
                if ky == 2:
                    v = v + d * nodes(over(fy[job], cx[kx], 0), jy, 1)
                cache[key] = v / d ** (kx + ky)
            return cache[key]

        for a, b, kind, job in self.terms:
            A, B = self.funcs[a], self.funcs[b]
            X, Y = (A.px, B.px), (A.py, B.py)
            m = lambda kx, ky: mass(job, X + (kx,), Y + (ky,))       # noqa: E731, B023
            if self.curl:                       # (curl g e_j)_i = e_ilj d_l g; the derivatives act on the correlations
                if kind[0] == kind[1]:
                    continue
                i, j = kind
                turn = -1 if (j - i) % 3 == 1 else 1              # e_ilj with l the third direction
                K[a, b] = -k ** 2 * turn * m(int(3 - i - j == 0), int(3 - i - j == 1))
                continue
            if kind == (2, 2):
                v = -m(2, 0) - m(0, 2)
                if A == B and not self.mirror:
                    v[0, 0] -= 1
            elif kind[0] == kind[1]:
                v = k ** 2 * m(0, 0) + (m(2, 0) if kind[0] == 0 else m(0, 2))
            else:
                v = m(int(0 in kind), int(1 in kind))
            K[a, b] = v
            if a != b:                          # reciprocity: K_ba(-m, -n) = K_ab(m, n)
                K[b, a] = v * self.sign[0, a, b] * self.sign[1, a, b]
        return K
