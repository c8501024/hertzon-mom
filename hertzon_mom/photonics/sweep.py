"""Many wavelengths at once: the fields of a band lie in a small space, which a few solutions span.

The matrix is smooth over the frequency and is computed at a few frequencies only, with polynomials in between. One
factorisation in the middle of the band is applied to the residuals at the frequencies and ports that are worst; the
results extend the space until the residuals are below TOL and the S-parameters stay the same. The narrow resonances come from the small
matrix, which is solved at every wavelength.
"""
from __future__ import annotations

import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

C0 = 299.792458                     # um THz


class Band:
    """The model between two wavelengths, as polynomials through NODES frequencies."""

    def __init__(self, model, lo, hi, factors=3, nodes=None):
        t0 = time.perf_counter()
        self.model = model
        f0, f1 = C0 / hi, C0 / lo
        n_clad = np.real(model.materials((lo + hi) / 2)[0])
        n_core = max(complex(la.index((lo + hi) / 2) if callable(la.index) else la.index).real for la in model.layers)
        reach = np.hypot(*(np.array(model.shape) * model.d))
        theta = np.pi * (f1 - f0) / C0 * n_clad * min(reach, 40.0)       # half the phase that the band spans
        count = min(max(4, 1 + int(np.ceil(theta))), 9) if f1 > f0 else 1
        count = nodes or count
        factors = min(factors, count)
        wall = min(3, count)
        self.nodes = _points(f0, f1, count)
        self.walls = _points(f0, f1, wall)
        corr = []
        if (model.cells.cut >= 0).any():
            for f in self.walls:
                corr.append(model.prepare(C0 / f)["near"])
        # the excitations turn with the guided light over the length of a feed, faster than the matrix
        feed = model.gap + model.rise + model.absorb
        turn = np.pi * (f1 - f0) / C0 * 4 / 3 * n_core * feed / 2
        most = next(n for n in range(4, 40) if 2 * (turn / 2) ** n / math.factorial(n) < 1e-4) if f1 > f0 else 1
        self.at = self.nodes if most <= count else _points(f0, f1, most)
        self.ports = [model.port_modes(model.prepare(C0 / f, kernel=False)) for f in self.at]
        self.ops, keep = [], []
        where = np.unique(np.round((np.arange(factors) + 0.5) * count / factors - 0.5).astype(int))
        for q, f in enumerate(self.nodes):
            sys = model.prepare(C0 / f, near=False)
            w = _lagrange(self.walls, f)
            sys["near"] = sum(c * v for c, v in zip(corr, w)).astype(np.complex64) if corr else model.cells.near.astype(np.complex64)
            self.ops.append(model.operator(sys))
            if q in where:
                keep.append(sys)
            else:
                del sys["K"]
        t1 = time.perf_counter()
        self.factors = []
        for sys in keep:
            self.factors.append(model.factor(sys))
            del sys["K"]
        self.f_factor = self.nodes[where]
        self._align()
        self.B = [np.stack([b for _, vecs in p for b in vecs], 1) for p in self.ports]
        self.beta = np.array([[m.beta for modes, _ in p for m in modes] for p in self.ports])
        self.times = {"kernel": t1 - t0, "factor": time.perf_counter() - t1}

    def _align(self):
        """The same sign of a mode at all frequencies."""
        for p, q in zip(self.ports[:-1], self.ports[1:]):
            for (ma, _), (mb, vb) in zip(p, q):
                for i, (a, b) in enumerate(zip(ma, mb)):
                    if np.real(np.vdot(a.forward, b.forward)) < 0:
                        b.forward, b.backward, vb[i] = -b.forward, -b.backward, -vb[i]

    def weights(self, f):
        return _lagrange(self.nodes, f)

    def port_weights(self, f):
        return _lagrange(self.at, f)


def _points(f0, f1, n):
    return (f0 + f1) / 2 + (f1 - f0) / 2 * np.cos(np.pi * (2 * np.arange(n)[::-1] + 1) / (2 * n))


def _lagrange(x, f):
    return np.array([np.prod([(f - b) / (a - b) for b in np.delete(x, i)]) for i, a in enumerate(x)])


def solve_band(band, freqs, tol=0.02, most=600, block=12, log=None, change=1e-3):
    """S-parameters [frequency, out, in] and the effective indices at FREQS (THz).

    The fields of the space that satisfy the equations tested with the space itself give S-parameters with an error of
    second order, also at narrow resonances. There the field is strong, and the same residual makes a larger error: the
    residuals count with the strength of the field. The sweep ends when these are below TOL and the last vectors have moved
    no S-parameter by more than CHANGE."""
    t0 = time.perf_counter()
    freqs = np.asarray(freqs, float)
    nq, npt, n = len(band.nodes), band.B[0].shape[1], band.B[0].shape[0]
    rng = np.random.default_rng(0)
    probes = 2 * most + 60
    grid = np.unique(np.linspace(0, len(freqs) - 1, min(len(freqs), 80)).astype(int))
    V = np.zeros((n, 0), np.complex64)
    W = [np.zeros((n, 0), np.complex64) for _ in range(nq)]
    M = np.zeros((nq, 0, 0), complex)
    G = np.zeros((len(band.B), 0, npt), complex)
    pick = rng.integers(0, 2, (probes, n)).astype(np.float32) * 2 - 1   # random combinations that measure the residuals
    sB = np.stack([pick @ b.astype(np.complex64) for b in band.B])
    sW = np.zeros((nq, probes, 0), np.complex64)
    size = np.linalg.norm(sB[len(sB) // 2], axis=0) / np.sqrt(probes)
    ends = np.unique([0, len(band.B) // 2, len(band.B) - 1])
    new, at_f = np.concatenate([band.B[q] for q in ends], 1), np.repeat(band.at[ends], npt)
    rounds, S, moved, converged = 0, None, np.inf, False
    while True:
        Z = np.empty(new.shape, np.complex64)
        for i, factor in enumerate(band.factors):
            mine = np.flatnonzero(np.abs(band.f_factor[:, None] - at_f).argmin(0) == i)
            if len(mine):
                Z[:, mine] = factor.solve(new[:, mine])
        Q = _extend(V, Z)
        if not Q.shape[1]:                                         # single precision is exhausted
            break
        k, m = V.shape[1], Q.shape[1]
        grown = np.zeros((nq, k + m, k + m), complex)
        grown[:, :k, :k] = M
        G = np.concatenate([G, np.stack([Q.T @ b for b in band.B])], 1)
        more = np.empty((nq, probes, m), np.complex64)
        for q in range(nq):
            AQ = band.ops[q](Q)
            grown[q, :k, k:] = V.T @ AQ
            grown[q, k:, k:] = Q.T @ AQ
            grown[q, k:, :k] = grown[q, :k, k:].T                  # the matrix is symmetric
            W[q] = np.concatenate([W[q], AQ], 1)
            more[q] = pick @ AQ
        V, M, sW = np.concatenate([V, Q], 1), grown, np.concatenate([sW, more], 2)
        rounds += 1
        last, (S, strong) = S, map(np.array, zip(*_map(lambda f: _tested(band, M, G, f), freqs)))
        step = np.full(len(freqs), np.inf) if last is None else np.abs(S - last).max((1, 2))
        # the residuals on a grid, at the resonances and where the last vectors changed most
        peaks = np.flatnonzero((strong > np.r_[0, strong[:-1]]) & (strong > np.r_[strong[1:], 0]) & (strong > 1.5 * np.median(strong)))
        peaks = peaks[np.argsort(-strong[peaks])[:60]]
        look = np.unique(np.concatenate([grid, peaks, [step.argmax()]]))
        use = min(probes, 2 * V.shape[1] + 60)
        small = _map(lambda f: _reduced(band, sW[:, :use], sB[:, :use], f), freqs[look])
        force = np.array([np.linalg.norm(y, axis=0) for _, y, _ in small])
        res = np.array([v for _, _, v in small]) / size * np.maximum(force / np.median(force, 0), 1)
        worst, moved = res.max(), step.max()
        converged = bool(worst < tol and moved < change)
        if log:
            log(f"{V.shape[1]} vectors, residual {worst:.1e}, change {moved:.1e}, {time.perf_counter() - t0:.0f} s")
        if converged or V.shape[1] >= most:
            break
        new, at_f = [], []
        left = res.copy()
        for _ in range(block):
            i, p = np.unravel_index(left.argmax(), left.shape)
            if left[i, p] < 0.1 * min(tol, worst):
                break
            f = freqs[look[i]]
            w, y, _ = small[i]
            y = y[:, p].astype(np.complex64)
            left_over = sum(c * b[:, p] for c, b in zip(band.port_weights(f), band.B)) - sum(c * (v @ y) for c, v in zip(w, W))
            new.append(left_over / size[p])
            at_f.append(f)
            left[np.abs(freqs[look] - f) <= np.ptp(freqs) / 40, p] = 0
        new, at_f = np.stack(new, 1), np.array(at_f)
    if (np.abs(S) ** 2).sum(1).max() > 1.02:
        warnings.warn("The sweep gives more power at the ports than goes in; use a smaller tol", RuntimeWarning, stacklevel=3)
    beta = np.stack([band.port_weights(f) @ band.beta for f in freqs])
    neff = beta * C0 / (2 * np.pi * freqs[:, None])
    info = dict(vectors=V.shape[1], rounds=rounds, residual=worst, change=moved, converged=converged, nodes=nq,
                times=dict(band.times, sweep=time.perf_counter() - t0))
    return S, neff, info


def _extend(V, Z, drop=2e-5):
    """Orthonormal vectors that add the columns of Z to the space V, without what rounding errors would dominate."""
    Z = Z / np.linalg.norm(Z, axis=0)
    for _ in range(2):
        Z = Z - V @ (V.conj().T @ Z)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    Q = U[:, s > drop]
    for _ in range(2):
        Q = np.linalg.qr(Q - V @ (V.conj().T @ Q))[0]
    return Q


def _map(task, values):
    with threadpool_limits(1, "blas"), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(task, values))


def _tested(band, M, G, f):
    """S-parameters from the equations tested with the space itself, and the size of the fields."""
    w = band.weights(f)
    g = np.tensordot(band.port_weights(f), G, 1)
    y = np.linalg.solve(np.tensordot(w, M, 1), g)
    return g.T @ y, np.linalg.norm(y)


def _reduced(band, sW, sB, f):
    """Weights of the nodes, the combination of the vectors with the smallest residual, and the residual for every port."""
    w = band.weights(f)
    A, b = np.tensordot(w, sW, 1), np.tensordot(band.port_weights(f), sB, 1)
    Q, R = np.linalg.qr(A)
    c = Q.conj().T @ b
    return w, np.linalg.solve(R, c), np.linalg.norm(b - Q @ c, axis=0) / np.sqrt(len(b))
