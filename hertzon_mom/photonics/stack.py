"""Flat layers above and below the cladding (substrate, air): the light that they reflect back to the cores.

The cores stay inside the cladding, whose Green's function is that of Kernel. Every plane wave that a current sends up or down
comes back with the reflection coefficient of the layers there, again and again between the two sides. The sum over the plane
waves is a radial integral, on a path off the real axis that avoids branch points and poles. Next to an interface the fields
of the static image charges are separated; Kernel computes them like the direct ones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy.interpolate import CubicSpline

from .kernel import Kernel, _gauss, plane_correlation, poly

NEAR = 0.3              # the image charges are separated for interfaces closer than this to a core (um)


@dataclass(frozen=True)
class Side:
    """The layers on one side: Z of the first interface, indices N outwards and the THICKNESS of all but the last."""
    z: float
    n: tuple
    thickness: tuple

    @classmethod
    def of(cls, layers, lam):
        """From [(z where the layer begins, index), ...], ordered outwards."""
        if not layers:
            return None
        z = [float(v) for v, _ in layers]
        n = [complex(v(lam) if callable(v) else v) for _, v in layers]
        return cls(z[0], tuple(v.real - 1j * abs(v.imag) for v in n), tuple(abs(b - a) for a, b in zip(z[:-1], z[1:])))

    def reflection(self, k0, n_clad, kr):
        """Coefficients of the electric field along the interface for waves with the wave number KR along it: (TE, TM)."""
        n = (n_clad, *self.n)
        kz = [-1j * np.sqrt(kr ** 2 - (k0 * v) ** 2 + 0j) for v in n]
        out = []
        for Z in ([1 / v for v in kz], [v / m ** 2 for v, m in zip(kz, n)]):
            g = 0
            for i in range(len(n) - 2, -1, -1):
                r = (Z[i + 1] - Z[i]) / (Z[i + 1] + Z[i])
                back = g * np.exp(-2j * kz[i + 1] * self.thickness[i]) if i < len(self.thickness) else 0
                g = (r + back) / (1 + r * back)
            out.append(g)
        return out

    def static(self, n_clad):
        return (n_clad ** 2 - self.n[0] ** 2) / (n_clad ** 2 + self.n[0] ** 2)


class _Image(Kernel):
    """The field of the currents mirrored at the height Z, times FACTOR."""

    def __init__(self, d, heights, funcs, k, z, factor):
        super().__init__(d, heights, funcs, k)
        self.mirror, self.factor = [(2 * z - b, 2 * z - a) for a, b in self.heights], factor
        ends = {round(abs(p - q), 12) for A in self.heights for B in self.mirror for p in A for q in B}
        self.ends = sorted(ends | {0.0})
        self.top = max(ends)

    def _assemble(self, *args):
        K = super()._assemble(*args)
        for a, b, *_ in self.terms:                             # the blocks below the diagonal follow from those above
            f = self.factor * (-1.0) ** (self.funcs[b].order + (self.funcs[b].comp == 2))
            K[a, b] *= f
            if a != b and not self.curl:
                K[b, a] *= f
        return K


class LayeredKernel(Kernel):
    """Kernel between the currents in the cladding with the layers BELOW and ABOVE (Side or None)."""

    def __init__(self, d, heights, funcs, k0, n_clad, below=None, above=None):
        super().__init__(d, heights, funcs, k0 * n_clad)
        self.k0, self.n_clad, self.below, self.above, self._floor = k0, n_clad, below, above, {}
        lo, hi = min(h[0] for h in self.heights), max(h[1] for h in self.heights)
        self.gaps = [s and sg * (s.z - h) for s, h, sg in ((below, lo, -1), (above, hi, 1))]
        if any(g is not None and g < -1e-9 for g in self.gaps):
            raise ValueError("The cores must lie in the cladding, between the layers below and above")
        self.images = [_Image(d, self.heights, self.funcs, self.k, s.z, s.static(n_clad))
                       for s, g in zip((below, above), self.gaps) if s and g < NEAR]
        self.pairs = [bool(s and g < NEAR) for s, g in zip((below, above), self.gaps)]

    def observe(self, rows, curl=False):
        for i in self.images:
            i.observe(rows, curl)
        return super().observe(rows, curl)

    def small(self, d, funcs):
        return LayeredKernel(d, self.heights, funcs, self.k0, self.n_clad, self.below, self.above)

    def floor(self, limit):
        """The fastest growing wave number that light beside the cores can have: that of the outer layers and of the modes that
        a layer (the slab of a rib) guides. A substrate with the index of the cores only makes the modes leak a little."""
        if limit in self._floor:
            return self._floor[limit]
        sides = []
        for s in (self.below, self.above):
            while s and s.n[-1].real * self.k0 >= 0.98 * limit:
                s = Side(s.z, s.n[:-1], s.thickness[:-1]) if len(s.n) > 1 else None
            sides.append(s)
        out = max([self.k] + [s.n[-1].real * self.k0 for s in sides if s])
        top = max([0.0] + [v.real * self.k0 for s in sides if s for v in s.n])
        if top > out:
            sides = [s and Side(s.z, tuple(complex(v.real) for v in s.n), s.thickness) for s in sides]
            gap = self.gap_between(sides)

            def resonance(kr):
                """Zero for the modes of the layers without cores: TE and TM."""
                b, t = (s.reflection(self.k0, self.n_clad, kr) if s else (0.0, 0.0) for s in sides)
                back = np.exp(-2j * np.sqrt(self.k ** 2 - kr ** 2 + 0j).conj() * gap)
                return [np.real(1 / x - y * back) if np.all(x) else np.real(1 / y - x * back) for x, y in zip(b, t)]
            grid = np.linspace(out * (1 + 1e-9), top * (1 - 1e-9), 800)[::-1]
            for f in np.transpose([resonance(v) for v in grid]):
                for i in np.flatnonzero(f[:-1] * f[1:] < 0):
                    if abs(f[i]) + abs(f[i + 1]) < 3:                     # no pole of the function itself
                        out = max(out, grid[i])
                        break
        self._floor[limit] = out
        return out

    def gap_between(self, sides):
        """Thickness of the cladding, as far as it has two sides."""
        return sides[1].z - sides[0].z if all(sides) else 1e3

    def table(self, M, N):
        """Without the smooth part of the reflections, which REFLECTED gives."""
        return sum((i.table(M, N) for i in self.images), super().table(M, N))

    def reflected(self, M, N):
        """The smooth rest of the reflected field: [a, b, m, n] as for table."""
        nf, d = len(self.funcs), self.d
        K = np.zeros((nf, nf, M, N), complex)
        if not (self.below or self.above):
            return K
        nu = 4
        u, w = _gauss(0, 1, nu)
        rmax = np.hypot(M * d, N * d) * 1.001
        r, radial, jobs = self._radial(rmax)
        x, y = ((np.arange(-1, n)[:, None] + u).ravel() * d for n in (M, N))
        rho = np.hypot(x[:, None], y)
        safe = np.maximum(rho, 1e-12)
        c, s = x[:, None] / safe, y / safe
        weights = {}

        def over(p, q):
            """Weights of the points of a cell and of the one before it for the polynomials P, Q."""
            if (p, q) not in weights:
                rise, fall, _ = plane_correlation(p, q)[0][0]
                V = np.vander(u, len(rise), increasing=True)
                weights[p, q] = d * w * (V @ rise), d * w * (V @ fall)
            return weights[p, q]

        def cells(F, wx, wy):
            F = F.reshape(M + 1, nu, N + 1, nu)
            F = np.einsum("iajb,a->ijb", F[:-1], wx[0]) + np.einsum("iajb,a->ijb", F[1:], wx[1])
            return F[:, :-1] @ wy[0] + F[:, 1:] @ wy[1]

        fields = {}
        for a, b, kind, _ in self.terms:
            A, B = self.funcs[a], self.funcs[b]
            fields.setdefault((A.layer, A.order, B.layer, B.order, kind), []).append((a, b))
        for (la, pa, lb, pb, kind), members in fields.items():
            at = lambda name: _spline(rho, r[1], radial[jobs[la, pa], jobs[lb, pb], name])      # noqa: E731, B023
            if self.curl:
                i, j = kind
                if i == j == 2:
                    continue
                if i == 2 or j == 2:
                    F = at(2 if j == 2 else 3) * (-s if 0 in kind else c)
                elif i == j:
                    F = at(1) * (2 * c * s) * (1 if i == 0 else -1)
                else:
                    F = (at(0) if i == 0 else -at(0)) - at(1) * (c * c - s * s)
            elif kind == (2, 2):
                F = at(3)
            elif kind[1] == 2:
                F = at(2) * (c if kind[0] == 0 else s)
            elif kind == (0, 1):
                F = at(1) * (2 * c * s)
            else:
                F = at(0) + at(1) * (c * c - s * s) * (1 if kind[0] == 0 else -1)
            done = {}
            for a, b in members:
                A, B = self.funcs[a], self.funcs[b]
                key = (A.px, B.px, A.py, B.py)
                if key not in done:
                    done[key] = cells(F, over(A.px, B.px), over(A.py, B.py))
                K[a, b] = done[key]
                if a != b and not self.curl:
                    K[b, a] = done[key] * self.sign[0, a, b] * self.sign[1, a, b]
        return K

    def _radial(self, rmax):
        """Radial functions [obs, source, kind] on a grid of distances, as coefficients of cubic splines."""
        gap = min(g for g, im in zip(self.gaps, self.pairs) if g is not None)
        top = 1.15 * max(self.k0 * abs(v) for s in (self.below, self.above) if s for v in s.n)
        top = max(min(top, np.hypot(self.k, 9 / max(gap, 1e-9))), 1.15 * self.k)          # faster waves do not reach the interface
        end = top + min(9 / max(gap, 1e-9), 250.0)
        step = min(0.25 / top, 0.02)
        r = np.arange(int(rmax / step) + 3) * step
        keys = sorted({(f.layer, f.order) for f in self.funcs})
        jobs = {k: i for i, k in enumerate(keys)}
        out = np.zeros((len(r), len(keys), len(keys), 4), complex)
        lo = 0.0
        while lo < r[-1] + step:                                # the path comes closer to the axis for larger distances
            hi = max(1.5, 2.5 * lo)
            part = np.flatnonzero((r >= lo) & (r < hi))
            for p in np.array_split(part, len(part) // 300 + 1):
                out[p] = self._integral(r[p], keys, top, end, min(1.0, 4 / hi))
            lo = hi
        return (r, step), np.moveaxis(CubicSpline(r, out, axis=0).c, 1, -1).transpose(1, 2, 3, 4, 0), jobs

    def _integral(self, r, keys, top, end, up):
        width = min(1.5 * up, 6 / max(r.max(), 1.0))
        cuts = np.concatenate([np.linspace(0, top, int(np.ceil(top / width)) + 1),
                               np.linspace(top, end, int(np.ceil((end - top) / min(6 / max(r.max(), 0.5), 6.0))) + 1)[1:]])
        x, w = _gauss(0, 1, 10)
        t = (cuts[:-1, None] + np.diff(cuts)[:, None] * x).ravel()
        w = (np.diff(cuts)[:, None] * w).ravel() * np.where(t > top + 0.5 * (end - top), np.cos(np.pi * np.clip((t - top) / (end - top) - 0.5, 0, 1)) ** 2, 1)
        bow = t < top
        kr = t + 1j * up * np.sin(np.pi * t / top) * bow
        w = w * (1 + 1j * up * np.pi / top * np.cos(np.pi * t / top) * bow)
        S = self._spectrum(kr, keys) * (w * kr / (2 * np.pi))            # [obs, source, kind, point]
        J = _bessel(kr, r)                                               # [order, point, distance]
        if self.curl:
            return np.stack([S[:, :, 0] @ J[0], S[:, :, 1] @ J[2], -1j * S[:, :, 2] @ J[1], -1j * S[:, :, 3] @ J[1]], -1).transpose(2, 0, 1, 3)
        return np.stack([S[:, :, 0] @ J[0], -S[:, :, 1] @ J[2], -1j * S[:, :, 2] @ J[1], S[:, :, 3] @ J[0]], -1).transpose(2, 0, 1, 3)

    def _spectrum(self, kr, keys):
        """Mean and half difference of the horizontal fields along and across KR, horizontal from vertical, vertical."""
        k, kz = self.k, -1j * np.sqrt(kr ** 2 - self.k ** 2)
        lo, hi = self.below, self.above
        zb = lo.z if lo else min(h[0] for h in self.heights)
        zt = hi.z if hi else max(h[1] for h in self.heights)
        L = zt - zb
        up, down = [], []
        for layer, p in keys:
            z, w = _gauss(*self.heights[layer], 40)
            f = poly(z, *self.heights[layer], p) * w
            up.append(f @ np.exp(-1j * kz * (z - zb)[:, None]))
            down.append(f @ np.exp(-1j * kz * (zt - z)[:, None]))
        up, down, turn = np.array(up), np.array(down), np.exp(-1j * kz * L)
        zero = (np.zeros_like(kz),) * 2
        b, t = (s.reflection(self.k0, self.n_clad, kr) if s else zero for s in (lo, hi))
        cb, ct = (s.static(self.n_clad) if near else 0 for s, near in zip((lo, hi), self.pairs))

        def waves(i):
            """Received as waves that go (up, down) from waves sent (up, down): the three distinct coefficients."""
            D = 1 - b[i] * t[i] * turn ** 2
            return b[i] / D - cb, t[i] / D - ct, b[i] * t[i] * turn / D

        if self.curl:                                       # -j K x E for the waves that arrive going up and down
            g = -1j * k ** 2 / (2j * kz)
            B, T, X = waves(1)
            to_up, to_down = up[:, None] * (B * up + X * down), down[:, None] * (T * down + X * up)
            a = g * kz * (to_up - to_down)
            to_up, to_down = up[:, None] * (B * up - X * down), down[:, None] * (X * up - T * down)
            b = g * kr * (to_up - to_down)
            B, T, X = waves(0)
            to_up, to_down = up[:, None] * (B * up + X * down), down[:, None] * (T * down + X * up)
            c, e = g * kz * (to_down - to_up), g * kr * (to_up + to_down)
            return np.stack([(c - a) / 2, (a + c) / 2, b, e], 2)

        uu, dd = up[:, None] * up, down[:, None] * down
        ud, du = up[:, None] * down, down[:, None] * up
        g = 1 / (2j * kz)
        B, T, X = waves(1)
        along = g * kz ** 2 * (B * uu + T * dd + X * (ud + du))
        cross = g * kz * kr * (B * uu - T * dd + X * (du - ud))
        vertical = g * kr ** 2 * (-B * uu - T * dd + X * (ud + du))
        B, T, X = waves(0)
        across = g * k ** 2 * (B * uu + T * dd + X * (ud + du))
        return np.stack([(along + across) / 2, (along - across) / 2, cross, vertical], 2)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _bessel(kr, r):
    """J0, J1, J2 of kr * r, for arguments in the right half plane near the real axis."""
    out = np.empty((3, len(kr), len(r)), np.complex128)
    for i in nb.prange(len(kr)):
        for j in range(len(r)):
            z = kr[i] * r[j]
            if abs(z) < 12:
                q = -z * z / 4
                a = b = c = 1.0 + 0j
                s0 = s1 = s2 = 1.0 + 0j
                for m in range(1, 60):
                    a *= q / (m * m)
                    b *= q / (m * (m + 1))
                    c *= q / (m * (m + 2))
                    s0 += a
                    s1 += b
                    s2 += c
                    if abs(a) < 1e-17:
                        break
                out[0, i, j], out[1, i, j], out[2, i, j] = s0, s1 * z / 2, s2 * z * z / 8
            else:
                for n in range(2):
                    mu, e = 4.0 * n * n, 1 / (8 * z)
                    P, Q, term = 1 + 0j, 0j, 1 + 0j
                    for m in range(1, 13):
                        term *= (mu - (2 * m - 1) ** 2) / m * e
                        if m % 2:
                            Q += term if m % 4 == 1 else -term
                        else:
                            P += -term if m % 4 == 2 else term
                    x = z - (n / 2 + 0.25) * np.pi
                    out[n, i, j] = np.sqrt(2 / (np.pi * z)) * (P * np.cos(x) - Q * np.sin(x))
                out[2, i, j] = 2 / z * out[1, i, j] - out[0, i, j]
    return out


@nb.njit(parallel=True, cache=True)
def _spline(rho, step, c):
    out = np.empty(rho.shape, np.complex128)
    for i in nb.prange(rho.shape[0]):
        for j in range(rho.shape[1]):
            k = int(rho[i, j] / step)
            t = rho[i, j] - k * step
            out[i, j] = ((c[k, 0] * t + c[k, 1]) * t + c[k, 2]) * t + c[k, 3]
    return out
