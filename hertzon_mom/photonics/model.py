"""Silicon photonics with a method of moments: only the cores are discretised, the cladding is in the Green's function."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numba as nb
import numpy as np
import shapely
from scipy import fft as sf
from shapely.geometry import box
from shapely.ops import unary_union

from .fields import plane
from .grid import REACH, Cells
from .kernel import bases
from .modes import kernel_of, modes_of, step, strip_modes
from .rskel import Skeleton, entries
from .stack import NEAR
from .sweep import C0, Band, solve_band


@dataclass
class Layer:
    """A core layer from z0 to z1 (um) of the refractive index n, a number or a function of the wavelength in um."""
    shape: object                   # shapely (multi)polygon, um
    z0: float
    z1: float
    index: object


@dataclass
class Port:
    """End of a straight waveguide at (x, y), which leaves the circuit in the direction out: '+x', '-x', '+y' or '-y'.

    The model continues the guide outwards. width: how far around the point the cross-section counts (um)."""
    x: float
    y: float
    out: str
    width: float = 2.0
    modes: int = 1


@dataclass
class Result:
    wavelength: float
    S: np.ndarray                   # all modes of port 1, then of port 2, ...
    neff: list
    info: dict = field(default_factory=dict)
    currents: np.ndarray = None


def _index(n, lam):
    return complex(n(lam) if callable(n) else n)


def _cell(lam, index):
    return lam / max(abs(_index(n, lam)) for n in index) / 3.9


def guide_modes(intervals, heights, index, cladding, wavelength, count=1, polarisation=None, cell=None, order=2, below=None,
                above=None):
    """The COUNT modes with the largest index of a straight waveguide.

    intervals: [(from, to), ...] across the guide for every layer; heights: (z0, z1) of every layer; index: of the cores, one
    or one per layer. polarisation: 'TE' or 'TM' for a single layer, which is faster; None finds both. below, above: the layers
    outside the cladding, as for PhotonicModel."""
    n = [_index(v, wavelength) for v in (index if isinstance(index, (list, tuple)) else [index] * len(heights))]
    funcs = bases(heights, (0, 1, 2), polarisation if len(heights) == 1 else None, order)
    wall = min(b - a for part in intervals for a, b in part)
    cell = wall / np.ceil(wall / (cell or _cell(wavelength, n)) - 1e-6)          # the grid fits the narrowest core
    return strip_modes(intervals, heights, n, _index(cladding, wavelength), wavelength, cell, funcs, count, below, above)


class PhotonicModel:
    """cell: largest cell of the grid in the plane (um); order: degree of the polynomials in a cell (1 or 2);
    wavelength: the middle of the band, for the sizes that follow from it. rise, absorber, gap: lengths of the parts of the
    continued guides that launch and absorb the light. polarisation: 'TE' or 'TM' (one layer, symmetric about its middle) or None for both
    together; 'auto' takes TE for one layer, and both for several or next to a layer outside the cladding.
    below, above: what lies outside the cladding, [(z where the layer begins, index), ...] ordered outwards, such as
    below=[(-2.11, silicon)] for a substrate and above=[(1.0, 1.0)] for air. The cores must lie in the cladding, but may
    touch these layers: a strip on glass in air has cladding=1.0 and below=[(0, silica), (-2, silicon)]."""

    def __init__(self, layers, ports, cladding, cell=None, order=2, heights=(0, 1, 2), polarisation="auto", absorber=4.0,
                 rise=None, gap=0.3, wavelength=1.55, below=None, above=None):
        self.layers, self.ports, self.cladding = list(layers), list(ports), cladding
        self.below, self.above = list(below or []), list(above or [])
        self.zs = [(la.z0, la.z1) for la in self.layers]
        close = [min(la.z0 for la in self.layers) - v[0][0] for v in (self.below,) if v]
        close += [v[0][0] - max(la.z1 for la in self.layers) for v in (self.above,) if v]
        if len(self.layers) > 1:
            polarisation = None
        elif polarisation == "auto":             # layers at a distance do not mix the two
            polarisation = None if min(close, default=np.inf) < NEAR else "TE"
        self.funcs = bases(self.zs, heights, polarisation, order)
        self.nf = len(self.funcs)
        self.layer = np.array([f.layer for f in self.funcs])
        self.rise, self.gap, self.absorb = rise, gap, absorber
        if cell is None:
            cell = _cell(wavelength, [la.index for la in self.layers])
        self._grid(cell, wavelength)

    def _grid(self, cell, lam):
        shapes, feeds = [la.shape for la in self.layers], []
        edge, walls = None, {}
        for p in self.ports:
            ax, sign = "xy".index(p.out[1]), 1 if p.out[0] == "+" else -1
            at, across = (p.x, p.y)[ax], (p.x, p.y)[1 - ax]
            inside = at - sign * 1e-4
            cutline = [(inside, across - p.width / 2), (inside, across + p.width / 2)]
            line = shapely.LineString(cutline if ax == 0 else [c[::-1] for c in cutline])
            parts = []
            for i, s in enumerate(shapes):
                hit = shapely.intersection(line, s)
                parts += [(i, g.bounds[1 - ax], g.bounds[3 - ax]) for g in getattr(hit, "geoms", [hit]) if g.length > 0]
            if not parts:
                raise ValueError(f"No waveguide at the port ({p.x}, {p.y})")
            base = min(q[1] for q in parts)
            walls[tuple((i, round(lo - base, 6), round(hi - base, 6)) for i, lo, hi in parts), p.modes] = None
            if edge is None:                     # the grid fits the guide of the first port
                i, lo, hi = max(parts, key=lambda q: q[2] - q[1])
                cell = (hi - lo) / np.ceil((hi - lo) / cell - 1e-6)
                edge = (1 - ax, lo)
            feeds.append((ax, sign, at, parts))
        if self.rise is None:                    # long enough to launch the guided light only
            n_clad = _index(self.cladding, lam).real
            idx = [_index(la.index, lam).real for la in self.layers]
            slow = np.inf
            for parts, count in walls:
                cuts = [[(lo, hi) for j, lo, hi in parts if j == i] for i in range(len(shapes))]
                for m in strip_modes(cuts, self.zs, idx, n_clad, lam, cell, self.funcs, count, self.below, self.above):
                    slow = min(slow, m.beta.real - kernel_of(cell, self.zs, self.funcs, lam, n_clad, self.below, self.above).floor(2 * np.pi / lam * max(idx)))
            self.rise = 14 / slow
        length = self.gap + self.rise + self.absorb
        full = [[s] for s in shapes]
        for ax, sign, at, parts in feeds:
            a, e = sorted((at - sign * 0.01, at + sign * length))
            for i, lo, hi in parts:
                full[i].append(box(a, lo, e, hi) if ax == 0 else box(lo, a, hi, e))
        full = [unary_union(f) for f in full]
        self.full, d = full, cell
        b = np.array([s.bounds for s in full])
        lo, hi = b[:, :2].min(0), b[:, 2:].max(0)
        lo = lo - 1e-9
        lo[edge[0]] = edge[1] - np.ceil((edge[1] - lo[edge[0]]) / d - 1e-6) * d
        n = np.ceil((hi - lo) / d - 1e-6).astype(int)
        self.d, self.origin, self.shape = d, lo, tuple(n)
        self.cells = Cells(full, *lo, d, *n, self.funcs)
        ij = self.cells.ij
        self.centre = lo + (ij + 0.5) * d
        # absorbing ends: a growing loss of the cores
        self.loss = np.zeros(len(ij))
        self.feeds = []
        for ax, sign, at, parts in feeds:
            t = sign * (self.centre[:, ax] - at)                        # distance outwards from the port
            w0, w1 = min(q[1] for q in parts) - d, max(q[2] for q in parts) + d
            mine = (t > 0) & (self.centre[:, 1 - ax] > w0) & (self.centre[:, 1 - ax] < w1)
            self.loss[mine] = np.maximum(self.loss[mine], np.clip((t[mine] - self.gap - self.rise) / self.absorb, 0, 1))
            k = int(np.floor((at + sign * (self.gap + 0.5 * self.rise) - lo[ax]) / d))
            self.feeds.append((ax, sign, at, mine, np.flatnonzero(mine & (ij[:, ax] == k))))
        self.unknowns = len(ij) * self.nf

    # one wavelength

    def materials(self, lam):
        n_clad = _index(self.cladding, lam).real
        root = np.empty((len(self.cells.ij), len(self.layers)), complex)
        plain = np.empty(len(self.layers), complex)
        for i, la in enumerate(self.layers):
            n = _index(la.index, lam)
            n = n.real - 1j * abs(n.imag)
            plain[i] = np.sqrt((n / n_clad) ** 2 - 1)
            root[:, i] = np.sqrt(((n - 1j * self.sigma(lam) * self.loss ** 3) / n_clad) ** 2 - 1)
        return n_clad, root, plain

    def sigma(self, lam):
        """Largest extinction of the absorbing ends: 2 x 50 dB over their length."""
        return 4 * 11.5 * lam / (2 * np.pi * self.absorb)

    def prepare(self, lam, near=True, kernel=True):
        """The kernel at one wavelength, and with NEAR the integrals at the walls. Without KERNEL only what the ports need."""
        t0 = time.perf_counter()
        n_clad, root, plain = self.materials(lam)
        k0 = 2 * np.pi / lam
        ker = kernel_of(self.d, self.zs, self.funcs, lam, n_clad, self.below, self.above)
        if not kernel:
            return dict(lam=lam, k0=k0, nb=n_clad, root=root, plain=plain, kernel=ker)
        size = [max(n, REACH + 1) for n in self.shape]
        K = ker.table(*size)
        rest = ker.reflected(*size)
        K = np.ascontiguousarray(K.transpose(2, 3, 0, 1).astype(np.complex64))
        t1 = time.perf_counter()
        sys = dict(lam=lam, k0=k0, nb=n_clad, root=root, plain=plain, kernel=ker, K=K)
        if near:
            self.cells.correct(ker, K)
            sys["near"] = self.cells.near.astype(np.complex64)
        if self.below or self.above:             # smooth, so that it needs no correction at the walls
            K += rest.transpose(2, 3, 0, 1)
        sys["times"] = [t1 - t0, time.perf_counter() - t1]
        return sys

    def port_modes(self, sys):
        """For every port: the modes and the excitations on its feed."""
        out, known = [], {}
        n_clad, lam = sys["nb"], sys["lam"]
        top = max(_index(la.index, lam).real for la in self.layers) / n_clad
        for (ax, sign, at, mine, cut), port in zip(self.feeds, self.ports):
            sl = _Slice(self.cells, cut)
            key = (ax, (sl.ij[:, 1 - ax] - sl.ij[:, 1 - ax].min()).tobytes(), sl.fill.tobytes(), port.modes)
            if key not in known:
                root = np.broadcast_to(sys["plain"], (len(cut), len(self.layers)))
                known[key] = modes_of(sys["kernel"], ax, sl, root, port.modes, top)
            line, modes = known[key]
            ij = self.cells.ij
            rows = np.unique(ij[mine, ax])
            x = self.origin[ax] + (rows + 0.5) * self.d
            vecs = []
            for m in modes:
                b = np.zeros(self.unknowns, complex)
                # the distance s runs into the circuit, with s = 0 at the port
                s = -sign * (x - at)
                o = np.argsort(s)
                rise = lambda s: step((s + self.gap + self.rise) / self.rise, 6.5)        # noqa: E731
                use = m if sign < 0 else type(m)(m.beta, m.backward, m.forward)
                f = line.launch(use, s[o], rise, flip=sign > 0)
                # the excitation is cut off at the port; what remains launches slightly more or less than one wave
                back = use.backward.ravel()[None] * np.exp(1j * m.beta * s[o])[:, None]
                f = f / np.sum(f * back)
                where = {tuple(c): i for i, c in enumerate(ij)}
                for q, r in enumerate(rows[o]):
                    for c, cell in enumerate(ij[cut]):
                        cell = cell.copy()
                        cell[ax] = r
                        i = where[tuple(cell)]
                        b[i * self.nf:(i + 1) * self.nf] = f[q].reshape(-1, self.nf)[c]
                vecs.append(b)
            out.append((modes, vecs))
        return out

    def operator(self, sys):
        """Product of the matrix with the columns of a matrix, by FFT. Needs sys['near'], not sys['K'] any more."""
        nx, ny = self.shape
        fx, fy = (2 * sf.next_fast_len(int(n)) for n in (nx, ny))
        nf, K, ker = self.nf, sys["K"], sys["kernel"]
        qx, qy = fx // 2 + 1, fy // 2 + 1
        hat = np.empty((qx, qy, nf, nf), np.complex64)        # one quadrant; the others follow from the parity
        for a in range(nf):
            for b in range(a, nf):
                g = np.zeros((fx, fy), np.complex64)
                q = K[:nx, :ny, a, b]
                sx, sy = ker.sign[0, a, b], ker.sign[1, a, b]
                g[:nx, :ny] = q
                g[fx - nx + 1:, :ny] = sx * q[:0:-1]
                g[:nx, fy - ny + 1:] = sy * q[:, :0:-1]
                g[fx - nx + 1:, fy - ny + 1:] = sx * sy * q[:0:-1, :0:-1]
                hat[:, :, a, b] = sf.fft2(g, workers=-1)[:qx, :qy]
                if a != b:
                    hat[:, :, b, a] = sx * sy * hat[:, :, a, b]
        flip = ker.sign[:, 0].astype(np.float32)              # parity of every function relative to the first one
        cells, root, near = self.cells, sys["root"][:, self.layer].astype(np.complex64), sys["near"]
        cutted = np.flatnonzero(cells.cut >= 0)
        R, (i, j) = cells.R[cells.cut[cutted]].astype(np.float32), cells.ij.T
        c, dm, dn = np.nonzero(cells.index >= 0)
        rows = None
        if len(c):
            look = np.full(np.array(self.shape) + 2 * REACH, -1)
            look[i + REACH, j + REACH] = np.arange(len(i))
            o = look[i[c] - dm + 2 * REACH, j[c] - dn + 2 * REACH]
            rows = np.searchsorted(c, np.arange(len(i) + 1)), o, near[cells.index[c, dm, dn]]

        def apply(x):
            m = x.shape[1]
            y = x.reshape(-1, nf, m).astype(np.complex64) * root[:, :, None]
            far = y.copy()
            far[cutted] = R @ y[cutted]
            v = np.zeros((fx, fy, nf, m), np.complex64)
            v[i, j] = far
            v = sf.fft2(v, axes=(0, 1), workers=-1, overwrite_x=True)
            _times(hat, v, flip)
            z = sf.ifft2(v, axes=(0, 1), workers=-1, overwrite_x=True)[i, j]
            z[cutted] = R.transpose(0, 2, 1) @ z[cutted]
            if rows is not None:
                _add_near(*rows, y, z)
            return x - (z * root[:, :, None]).reshape(x.shape)
        return apply

    def factor(self, sys, tol=1e-3, dense=1500):
        cells, ker, nf = self.cells, sys["kernel"], self.nf
        layer = self.layer

        def entry(rows, cols):
            return entries(rows // nf, rows % nf, cols // nf, cols % nf, cells.ij, cells.cut, sys["root"], layer, cells.R,
                           sys["K"], ker.sign[0], ker.sign[1], sys["near"], cells.index, REACH)
        tags = np.concatenate([cells.fill, self.loss[:, None]], 1).round(9)
        return Skeleton(entry, cells.ij, nf, np.ascontiguousarray(tags), tol, dense=dense)

    def solve(self, lam, tol=1e-5, currents=False):
        """S-parameters at the wavelength LAM (um), referred to the port planes, for waves of the time factor exp(+j w t)."""
        sys = self.prepare(lam)
        t0 = time.perf_counter()
        ports = self.port_modes(sys)
        t1 = time.perf_counter()
        fac = self.factor(sys)
        t2 = time.perf_counter()
        B = np.stack([b for _, vecs in ports for b in vecs], 1)
        apply = self.operator(sys)
        X, steps = np.empty_like(B), []
        for c in range(B.shape[1]):
            X[:, c], n = gmres(lambda v: apply(v[:, None])[:, 0], fac.solve, B[:, c], tol)
            steps.append(n)
        t3 = time.perf_counter()
        S = B.T @ X
        neff = [m.beta / sys["k0"] for modes, _ in ports for m in modes]
        info = dict(unknowns=self.unknowns, times=dict(zip(("kernel", "near", "ports", "factor", "solve"),
                                                           sys["times"] + [t1 - t0, t2 - t1, t3 - t2])),
                    iterations=steps, top=len(fac.top), reused=fac.reused)
        return Result(lam, S, neff, info, X if currents else None)

    def fields(self, result, z=0.0, source=0, margin=0.5):
        """E and H in the horizontal plane at the height Z (um), up to MARGIN around the cores, for 1 W in the mode SOURCE (the
        number of a column of S). RESULT: of solve(..., currents=True). The plane must lie in the cladding or the cores."""
        if result.currents is None:
            raise ValueError("Solve with currents=True to compute fields")
        return plane(self, result.wavelength, result.currents[:, source], z, margin)

    def sweep(self, wavelengths, tol=0.02, factors=3, nodes=None, log=None):
        """S-parameters [wavelength, out, in] and effective indices [wavelength, mode] at WAVELENGTHS (um), and information
        about the solution. TOL: largest relative residual, weighted with the strength of the field. FACTORS, NODES:
        number of frequencies at which the matrix is factorised and computed."""
        lam = np.asarray(wavelengths, float)
        band = Band(self, lam.min(), lam.max(), factors, nodes)
        S, neff, info = solve_band(band, C0 / lam, tol, log=log)
        return S, neff, dict(info, unknowns=self.unknowns)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _times(hat, v, flip):
    """v <- hat v at every wave number; HAT holds one quadrant, FLIP the parities of the functions in x and y."""
    fx, fy, nf, m = v.shape
    for i in nb.prange(fx):
        w = np.empty((nf, m), np.complex64)
        k = np.int64(i)
        p = min(k, fx - k)
        for j in range(fy):
            q = min(j, fy - j)
            w[:] = 0
            for b in range(nf):
                s = (flip[0, b] if p != k else 1) * (flip[1, b] if q != j else 1)
                for a in range(nf):
                    t = (flip[0, a] if p != k else 1) * (flip[1, a] if q != j else 1)
                    h = np.complex64(hat[p, q, a, b] * (s * t))
                    for c in range(m):
                        w[a, c] += h * v[k, j, b, c]
            v[k, j] = w


@nb.njit(parallel=True, fastmath=True, cache=True)
def _add_near(start, cols, blocks, y, z):
    nf, m = y.shape[1:]
    for c in nb.prange(len(start) - 1):
        for t in range(start[c], start[c + 1]):
            for a in range(nf):
                for b in range(nf):
                    h = blocks[t, a, b]
                    for k in range(m):
                        z[c, a, k] += h * y[cols[t], b, k]


class _Slice(Cells):
    """One slice of a feed, with the functions of the cells of the whole model."""

    def __init__(self, cells, pick):
        self.__dict__.update(cells.__dict__)
        self.ij, self.cut, self.fill = cells.ij[pick], cells.cut[pick], cells.fill[pick]


def gmres(apply, pre, b, tol, limit=60):
    """Right-preconditioned GMRES without restart: (x, steps)."""
    beta = np.linalg.norm(b)
    V, Z, H = [b / beta], [], np.zeros((limit + 1, limit), complex)
    for k in range(limit):
        Z.append(pre(V[k]))
        w = apply(Z[k])
        for _ in range(2):
            for i, v in enumerate(V):
                h = np.vdot(v, w)
                H[i, k] += h
                w = w - h * v
        H[k + 1, k] = np.linalg.norm(w)
        rhs = np.zeros(k + 2, complex)
        rhs[0] = beta
        y, *_ = np.linalg.lstsq(H[:k + 2, :k + 1], rhs, rcond=None)
        if np.linalg.norm(H[:k + 2, :k + 1] @ y - rhs) < tol * beta:
            break
        V.append(w / H[k + 1, k])
    return sum(c * z for c, z in zip(y, Z)), k + 1


__all__ = ["guide_modes", "PhotonicModel", "Layer", "Port", "Result", "C0"]
