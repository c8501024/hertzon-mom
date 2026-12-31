"""Magnetic field around a board of finite size, from the sources that board.far_fields takes as well.

All currents radiate in free space, those in the metal and the polarisation currents that make up the dielectric (see
board.pattern), so the field at any point is a sum over current elements with all terms of their near field. The current
of a triangle is linear: three points with its second moments carry it. The field is right down to heights of about half
the size of the triangles over a sheet; closer to it the points begin to show.
"""
import numpy as np

from .board import _POOL, C0, EPS0, current
from .boardfill import jit
from .boardkernels import Layers

TURN = np.pi * 2 / 3 * np.arange(3) + 0.3        # three points on an ellipse have its second moments
GAUSS = np.array([0.5 - 12 ** -0.5, 0.5 + 12 ** -0.5])
GRID = 256                                       # points per side for the voltage between the faces of the layers


@jit
def _sum(p, m, r, k, H):
    """Adds the field at the points r of the current elements m (A m; element, 3, column) at p to H (point, 3, column)."""
    for i in range(len(r)):
        for j in range(len(p)):
            x, y, z = r[i, 0] - p[j, 0], r[i, 1] - p[j, 1], r[i, 2] - p[j, 2]
            R2 = x * x + y * y + z * z + 1e-18
            R = np.sqrt(R2)
            a = 1 / (4 * np.pi * R2 * R)
            c, s = np.cos(k * R), np.sin(k * R)
            g = complex(a * (c + k * R * s), a * (k * R * c - s))         # (1 + jkR) exp(-jkR) / (4 pi R^3)
            x, y, z = x * g, y * g, z * g
            for n in range(m.shape[2]):
                H[i, 0, n] += m[j, 1, n] * z - m[j, 2, n] * y
                H[i, 1, n] += m[j, 2, n] * x - m[j, 0, n] * z
                H[i, 2, n] += m[j, 0, n] * y - m[j, 1, n] * x


def magnetic_field(blocks, f, points, combine=None):
    """H (A/m) at the points (n, 3) in m, z from the lower face of the board, at one frequency f of the blocks of
    BoardSweep.sources: (n, 3, ports) for 1 W offered to each port, or (n, 3, columns) with combine (ports, columns), the
    waves of the ports of every column. Points in the metal or inside the board have no meaning."""
    for src in map(current, blocks):
        k = int(np.argmin(abs(src['f'] - f)))
        if abs(src['f'][k] - f) <= 1e-6 * f:
            break
    else:
        raise ValueError(f'the sources have no frequency {f:g} Hz')
    p, m = elements(src, k, combine)
    r = np.asarray(points, float).reshape(-1, 3)
    H = np.zeros((*r.shape, m.shape[2]), complex)
    step = max(1, min(256, int(2e7 / len(p)) + 1))
    for job in [_POOL.submit(_sum, p, m, r[i:i + step], 2 * np.pi * f / C0, H[i:i + step]) for i in range(0, len(r), step)]:
        job.result()
    return H


def elements(src, k, combine=None):
    """The current elements of a block at its frequency number k: places (n, 3) and moments (A m; n, 3, columns)."""
    f, share = src['f'][k], src['shares'][k].T                              # (vector of the basis, port)
    if combine is not None:
        share = share @ np.asarray(combine)
    layers = Layers(src['h'], src['er'])
    z, N = layers.z, layers.N
    P, M, flat = [], [], {}

    def put(c, height, jx=None, jy=None, jz=None):
        P.append(np.concatenate([c, np.broadcast_to(height, (len(c), 1))], 1))
        some = next(x for x in (jx, jy, jz) if x is not None)
        M.append(np.stack([np.zeros_like(some) if x is None else x for x in (jx, jy, jz)], 1))

    around = [n for n in src if n.startswith('ring')]
    ups = [n for n in src if n.startswith('up')]
    for name in src:
        if name.startswith(('sheet', 'ring')):
            c, S = src[name][:2]
            x, y, q = (a @ share for a in src[name][2:5])
            a = np.sqrt(np.maximum(S[:, 0], 1e-30))                         # S = L L^T
            b = S[:, 1] / a
            d = np.sqrt(np.maximum(S[:, 2] - b * b, 0))
            parts = []
            for t in TURN:
                u, v = 2 ** 0.5 * np.cos(t), 2 ** 0.5 * np.sin(t)
                off = np.stack([a * u, b * u + d * v], 1)
                parts.append((c + off, (x + q * off[:, :1]) / 3, (y + q * off[:, 1:]) / 3))
            flat[name] = [np.concatenate(a) for a in zip(*parts)]
            if name not in around:               # the ring only cancels the layers outside the board
                put(flat[name][0], z[int(name[5:])], *flat[name][1:])
    flow = {n: src[n][1] @ share for n in ups}
    for n in ups:
        for i in range(N):
            if src[n][2][i]:
                for g in GAUSS:
                    put(src[n][0], z[i] + g * layers.h[i], jz=flow[n] * src[n][2][i] * layers.h[i] / 2)
    if 'bare' in src:                        # sources stored by a version before 0.3.8 have no 'mixed'
        mix = src['mixed'][k] if 'mixed' in src else src['weights'][k] @ src['mix']
        x = np.einsum('ndcm,m,cp->ndp', src['bare'][1], mix, share, optimize=True)
        for i in range(N):
            put(src['bare'][0], z[i] + layers.h[i] / 2, x[:, 0] * layers.h[i] / z[-1], x[:, 1] * layers.h[i] / z[-1])
    c, J = upwards(src, layers, f, flat, around, ups, flow)
    for i in range(N):
        put(c, z[i] + layers.h[i] / 2, jz=J[i])
    return np.concatenate(P), np.concatenate(M)


def upwards(src, layers, f, flat, around, ups, flow):
    """Vertical polarisation currents of the layers, from the voltage between their faces as in board.pattern: places
    (n, 2) and currents (A m; layer, n, columns)."""
    w, N = 2 * np.pi * f, layers.N
    c = np.concatenate([x[0] for x in flat.values()] + [src[n][0] for n in ups])
    lo, size = c.min(0), np.ptp(c, 0)
    d = size.max() * 2 / GRID                     # as much empty space as board, the grid is periodic
    kx = 2 * np.pi * np.fft.fftfreq(GRID, d)
    K = np.stack(np.meshgrid(kx, kx, indexing='ij'))
    kr, back = np.unique(np.round(np.hypot(*K), 6), return_inverse=True)
    soft = 0.5 / np.linalg.norm(size)
    _, _, volt, more = layers.fields(kr + 1j * soft, [w], np.array([src[n][5] for n in around]).reshape(-1, N),
                                     np.concatenate([np.eye(N), *(src[n][2][None] for n in ups)]))

    def spread(c, x):
        """Spectrum of x (n, columns) at the places c."""
        t = (c - lo) / d
        i = np.floor(t).astype(int)
        t -= i
        g = np.zeros((GRID, GRID, x.shape[1]), complex)
        for a in (0, 1):
            for b in (0, 1):
                np.add.at(g, (i[:, 0] + a, i[:, 1] + b), x * (abs(1 - a - t[:, 0]) * abs(1 - b - t[:, 1]))[:, None])
        return np.fft.fft2(g, axes=(0, 1))

    V = 0
    for name, (c, x, y) in flat.items():
        i = N + 1 + around.index(name) if name in around else int(name[5:])
        V = V + volt[0, :, :N, i][back.reshape(GRID, GRID)][:, :, :, None] * (
            1j * (K[0, :, :, None] * spread(c, x) + K[1, :, :, None] * spread(c, y)))[:, :, None]
    for n, name in enumerate(ups, N):
        V = V + more[0, :, :N, n][back.reshape(GRID, GRID)][:, :, :, None] * spread(src[name][0], flow[name])[:, :, None]
    V = np.fft.ifft2(V, axes=(0, 1))              # the voltage times the area of a cell
    n = (np.ceil(size / d) + 1).astype(int)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing='ij'))
    J = 1j * w * EPS0 * (layers.er - 1)[:, None, None] * V[i, j].transpose(1, 0, 2)
    return lo + d * np.stack([i, j], 1), J
