"""Electric and magnetic field of a solution in a horizontal plane, for pictures and for the power through a section."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft as sf

from .kernel import Basis, correlation, poly
from .modes import kernel_of

ETA0 = 376.730313
THICK = 0.02            # the field is averaged over this height (um)


@dataclass
class Fields:
    """Peak values E (V/m) and H (A/m), [x, y, component], at the points x, y (um) of the height z, for 1 W at the port."""
    x: np.ndarray
    y: np.ndarray
    z: float
    E: np.ndarray
    H: np.ndarray

    @property
    def poynting(self):
        """Mean power density, W/m^2."""
        return 0.5 * np.cross(self.E, self.H.conj()).real


def plane(model, lam, current, z, margin=0.5):
    """Fields of the CURRENT (one column of Result.currents) in the plane at height Z, MARGIN (um) around the cores."""
    d, cells, nf = model.d, model.cells, model.nf
    n_clad, root, _ = model.materials(lam)
    k0 = 2 * np.pi / lam
    obs = [Basis(c, 0, 0, t - q, q) for c in range(3) for t in range(3) for q in range(t + 1)]
    src = [Basis(f.comp, f.layer + 1, f.order, f.px, f.py) for f in model.funcs]
    heights = [(z - THICK / 2, z + THICK / 2), *model.zs]
    m = int(np.ceil(margin / d))
    nx, ny = (int(v) for v in model.shape)
    M, N = nx + m, ny + m
    x = current.reshape(-1, nf)
    R = cells.R[cells.cut]
    P = np.einsum("iab,ib->ia", R, x * root[:, model.layer])
    i, j = cells.ij.T
    fx, fy = sf.next_fast_len(2 * M), sf.next_fast_len(2 * N)
    sources = np.zeros((nf, fx, fy), np.complex64)
    sources[:, i, j] = P.T
    sources = sf.fft2(sources, workers=-1)
    at = np.arange(-m, nx + m) % fx, np.arange(-m, ny + m) % fy
    sub = cells.fine[0][0]
    s = (np.arange(sub) + 0.5) / sub - 0.5
    out = []
    for curl in (False, True):
        ker = kernel_of(d, heights, obs + src, lam, n_clad, model.below, model.above).observe(len(obs), curl)
        K = ker.table(M, N)[:len(obs), len(obs):]
        K = K + ker.reflected(M, N)[:len(obs), len(obs):] if model.below or model.above else K
        values = np.zeros(((nx + 2 * m) * sub, (ny + 2 * m) * sub, 3), np.complex64)
        for a, A in enumerate(obs):
            total = np.zeros((fx, fy), np.complex64)
            for b, B in enumerate(src):
                sx, sy = (ker.sign[q, a, len(obs) + b] * (-1 if curl else 1) for q in (0, 1))
                g = np.zeros((fx, fy), np.complex64)
                g[:M, :N] = K[a, b]
                if not curl and A.comp == B.comp == 2 and (A.px, A.py) == (B.px, B.py):
                    g[0, 0] -= correlation(np.zeros(1), heights[0], 0, heights[B.layer], B.order)[0]
                g[fx - M + 1:, :N] = sx * g[M - 1:0:-1, :N]
                g[:, fy - N + 1:] = sy * g[:, N - 1:0:-1]
                total += sf.fft2(g, workers=-1) * sources[b]
            part = sf.ifft2(total, workers=-1)[np.ix_(*at)] / (np.sqrt(THICK) * d)
            shape = np.outer(poly(s, -0.5, 0.5, A.px), poly(s, -0.5, 0.5, A.py))
            values[:, :, A.comp] += np.einsum("ij,ab->iajb", part, shape).reshape(values.shape[:2])
        out.append(values)
    E, H = out
    _inside(model, x / root[:, model.layer], z, E, m, sub)
    unit = 1e6 / np.sqrt(k0 * n_clad ** 2 / (4 * ETA0))
    X, Y = (model.origin[q] + (np.arange(-m * sub, (n + m) * sub) + 0.5) * d / sub for q, n in enumerate((nx, ny)))
    return Fields(X, Y, z, E * unit, H * (1j * unit / (k0 * ETA0)))


def _inside(model, x, z, E, m, sub):
    """Inside the cores the solution itself is the electric field; it has the jump at the walls."""
    cells, d = model.cells, model.d
    W = cells.fine[0][2]
    for l, (lo, hi) in enumerate(model.zs):
        if not lo <= z <= hi:
            continue
        mine = [a for a, f in enumerate(model.funcs) if f.layer == l]
        pl = [cells.planes.index((model.funcs[a].px, model.funcs[a].py)) for a in mine]
        high = np.array([poly(np.array(z), lo, hi, model.funcs[a].order) for a in mine])
        for c, (i, j) in enumerate(cells.ij):
            if cells.fill[c, l] <= 0:
                continue
            w = W[cells.cut[c], l]                                         # the last one holds the full cell
            filled = np.ones(sub * sub, bool)
            if cells.cut[c] >= 0:
                f = cells.covered[cells.cut[c], l]
                filled = f > 0.5
                w = w / np.maximum(f, 0.5)[:, None]
            block = np.zeros((sub * sub, 3), complex)
            for a, p, h in zip(mine, pl, high):
                block[:, model.funcs[a].comp] += w[:, p] * (x[c, a] * h * sub / d)
            at = np.s_[(i + m) * sub:(i + m + 1) * sub, (j + m) * sub:(j + m + 1) * sub]
            E[at] = np.where(filled.reshape(sub, sub, 1), block.reshape(sub, sub, 3), E[at])
