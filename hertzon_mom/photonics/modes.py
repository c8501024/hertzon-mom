"""Guided modes of a straight waveguide in the discretisation of the solver, and the currents that launch them.

Along a straight guide the kernel depends on the distance only. A current u exp(-j beta x) solves the equation without
excitation when A(beta) u = 0, with A(beta) the sum of the kernel over the cells of a line. The sum is cut off smoothly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sf
from scipy import linalg as sl
from scipy.optimize import brentq

from shapely.geometry import box
from shapely.ops import unary_union

from .grid import REACH, Cells
from .kernel import Kernel
from .stack import LayeredKernel, Side


def step(t, beta):
    """Smooth step from 0 (t <= 0) to 1 (t >= 1): the integral of a Kaiser window, whose spectrum ends at about 2 BETA."""
    x = np.linspace(-1, 1, 2001)
    w = np.i0(beta * np.sqrt(1 - x ** 2))
    c = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
    return np.interp(t, (x + 1) / 2, c / c[-1])


@dataclass
class Mode:
    beta: complex
    forward: np.ndarray       # scaled current of a slice, [cell, function], travelling along +axis
    backward: np.ndarray


class _Strip(Cells):
    """One slice of a straight guide with the walls INTERVALS, [(lo, hi), ...] for every layer."""

    def __init__(self, intervals, d, funcs):
        lo = min(a for part in intervals for a, _ in part)
        hi = max(b for part in intervals for _, b in part)
        shapes = [unary_union([box(-d, a, 2 * d, b) for a, b in part]) for part in intervals]
        super().__init__(shapes, 0.0, lo, d, 1, max(1, int(np.ceil((hi - lo) / d - 1e-6))), funcs)


def kernel_of(d, heights, funcs, lam, n_clad, below=None, above=None):
    """The kernel at the wavelength LAM for the lists of layers BELOW and ABOVE the cladding."""
    if below or above:
        return LayeredKernel(d, heights, funcs, 2 * np.pi / lam, n_clad, Side.of(below, lam), Side.of(above, lam))
    return Kernel(d, heights, funcs, 2 * np.pi / lam * n_clad)


def strip_modes(intervals, heights, index, cladding, wavelength, cell, funcs, count=1, below=None, above=None):
    """The COUNT modes of a straight guide: INTERVALS [(lo, hi), ...] across it for every layer of HEIGHTS and INDEX."""
    kernel = kernel_of(cell, heights, funcs, wavelength, np.real(cladding), below, above)
    cells = _Strip(intervals, cell, funcs)
    root = np.sqrt((np.asarray(index, complex) / np.real(cladding)) ** 2 - 1)
    return modes_of(kernel, 0, cells, np.tile(root, (len(cells.ij), 1)), count, np.max(np.real(index)) / np.real(cladding))[1]


def modes_of(kernel, axis, cells, roots, count, n_max):
    """(Line, modes), with the line long enough for the mode that reaches farthest into the cladding."""
    sharp = isinstance(kernel, LayeredKernel)                   # the loss into a substrate needs a longer sum
    length = (70 if sharp else 50) / kernel.k
    start = None
    while True:
        line = Line(kernel, axis, cells, roots, length, 20.0 if sharp else 12.0)
        modes = [line._polish(b) for b in start] if start else line.modes(count, n_max)
        start = [m.beta.real for m in modes]
        need = (48 if sharp else 34) / min(m.beta.real - kernel.floor(n_max * kernel.k) for m in modes)
        if need <= 1.02 * length or length > 2000 / kernel.k:
            return line, modes
        length = min(1.05 * need, 2100 / kernel.k)


class Line:
    """A straight guide along AXIS (0 or 1): CELLS holds one slice of it, ROOTS the roots of the contrast [cell, layer]."""

    def __init__(self, kernel, axis, cells, roots, length, window=12.0):
        self.kernel, self.axis, self.d = kernel, axis, kernel.d
        M = self.M = int(np.ceil(length / self.d))
        at = cells.ij[:, 1 - axis]
        self.at = at - at.min()
        nw = max(self.at.max() + 1, REACH + 1)
        T = kernel.table(M, nw) if axis == 0 else kernel.table(nw, M)
        self.nc, self.nf = len(at), len(kernel.funcs)
        self.n = self.nc * self.nf
        self.cut = 1 - step((np.arange(M) / M - 0.15) / 0.85, window)
        self.R = cells.R[cells.cut]
        self.near = cells.slices(kernel, T[:, :, :REACH + 1, :REACH + 1].transpose(2, 3, 0, 1), axis)
        T = T + (kernel.reflected(M, nw) if axis == 0 else kernel.reflected(nw, M))
        self.T = T if axis == 0 else T.swapaxes(2, 3)                        # [f, f, along, across]
        self.root = roots[:, [f.layer for f in kernel.funcs]]
        self.along, self.across = kernel.sign[axis], kernel.sign[1 - axis]   # parities

    def _full(self, K):
        """The matrix between the unknowns of a slice from the kernel [f, f, distance across] and its parity."""
        dn = self.at[:, None] - self.at[None]
        K = K[:, :, np.abs(dn)] * np.where(dn < 0, self.across[:, :, None, None], 1)
        K = np.einsum("ica,cdij->iadj", self.R, K, optimize=True)
        return np.einsum("iadj,jdb->iajb", K, self.R, optimize=True)

    def matrix(self, beta, deriv=False):
        m = np.arange(self.M)
        p, q = np.exp(1j * beta * m * self.d) * self.cut, np.exp(-1j * beta * m * self.d) * self.cut
        if deriv:
            p, q = p * 1j * m * self.d, -q * 1j * m * self.d
        q[0] = 0
        up, dn = np.einsum("abmn,m->abn", self.T, p), np.einsum("abmn,m->abn", self.T, q)
        A = self._full(up + dn * self.along[:, :, None])
        for m in range(REACH + 1):
            A += self.near[m] * (p[m] + q[m] * self.along[None, :, None, :])
        A = -(A * self.root[:, :, None, None] * self.root).reshape(self.n, self.n)
        if not deriv:
            A.flat[::self.n + 1] += 1
        return A

    def modes(self, count, n_max):
        """The COUNT guided modes with the largest index (relative to the cladding, below N_MAX): zeros of the sorted
        eigenvalues of the matrix, which is Hermitian without losses."""
        k = self.kernel.k
        known = {}

        def eig(b):
            if b not in known:
                A = self.matrix(b)
                known[b] = sl.eigh((A + A.conj().T) / 2, eigvals_only=True, check_finite=False,
                                   subset_by_index=[0, min(count, self.n) - 1])
            return known[b]

        lo, hi = self.kernel.floor(k * n_max) * 1.002, k * n_max
        found = int(np.sum((eig(lo) < 0) & (eig(hi) > 0)))
        if found < count:
            raise ValueError(f"The waveguide has only {found} guided mode(s), {count} requested")
        return [self._polish(brentq(lambda b, i=i: eig(b)[i], lo, hi, xtol=3e-4 * k)) for i in range(count)]

    def _polish(self, beta):
        rng = np.random.default_rng(0)
        u, v = rng.standard_normal((2, self.n)) + 0j
        for _ in range(12):
            A = self.matrix(beta)
            lu = sl.lu_factor(A, check_finite=False)
            for _ in range(2):                                  # inverse iteration for the null vectors on both sides
                u, v = sl.lu_solve(lu, u, check_finite=False), sl.lu_solve(lu, v, trans=1, check_finite=False)
                u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
            change = (v @ A @ u) / (v @ self.matrix(beta, True) @ u)
            beta = beta - change
            if abs(change) < 1e-10 * abs(beta):
                break
        nf = len(self.kernel.funcs)
        u = u.reshape(-1, nf)
        comp = np.array([f.comp for f in self.kernel.funcs])
        # fix the phase by the largest horizontal or vertical current across the guide
        cross = np.where(comp == self.axis, 0, np.abs(u))
        u = u * np.exp(-1j * np.angle(u.flat[np.argmax(cross)]))
        mirror = (comp == self.axis) + np.array([(f.px, f.py)[self.axis] for f in self.kernel.funcs])
        v = u * (-1.0) ** mirror
        N = 1j * (v.ravel() @ self.matrix(beta, True) @ u.ravel()) / self.d
        scale = 1 / np.sqrt(N)
        return Mode(beta, u * scale, v * scale)

    def launch(self, mode, x, rise, flip=False):
        """Excitation at the slices x (ascending, d apart) whose answer is the mode, switched on by RISE(x) towards +x.
        FLIP: +x is the negative direction of the axis; MODE.forward then holds the current of the mode that travels there."""
        d, M = self.d, self.M
        X = x[0] + np.arange(-M, len(x) + M) * d
        cur = mode.forward.ravel()[None] * (rise(X) * np.exp(-1j * mode.beta * X))[:, None]
        nx, nw = len(X), self.T.shape[3]
        fx, fy = sf.next_fast_len(2 * nx), sf.next_fast_len(2 * nw)
        cur = cur.reshape(nx, self.nc, self.nf)
        src = np.zeros((self.nf, fx, fy), complex)
        src[:, :nx, self.at] = np.einsum("iab,xib->axi", self.R, cur * self.root)
        src = sf.fft2(src, workers=-1)
        field = np.zeros_like(src)
        K = self.T * self.cut[:, None]
        for a in range(self.nf):
            for b in range(self.nf):
                g = np.zeros((fx, fy), complex)
                sx, sy = self.along[a, b], self.across[a, b]
                up, dn = (sx, 1) if flip else (1, sx)
                g[:M, :nw], g[fx - M + 1:, :nw] = up * K[a, b], dn * K[a, b, :0:-1]
                g[0] = np.where(np.arange(fy) < nw, g[0] * up, 0)        # distance zero has no direction
                g[:, fy - nw + 1:] = sy * g[:, nw - 1:0:-1]
                field[a] += sf.fft2(g, workers=-1) * src[b]
        out = np.einsum("iab,axi->xib", self.R, sf.ifft2(field, workers=-1)[:, :nx, self.at])
        for m in range(REACH + 1):
            for sign in ((1, -1) if m else (1,)):
                near = self.near[m] * (self.along[None, :, None, :] if (sign < 0) != flip and m else 1)
                part = np.einsum("iajb,xjb->xia", near, cur * self.root)
                out += np.roll(part, sign * m, 0)
        return (cur - self.root * out)[M:M + len(x)].reshape(len(x), -1)
