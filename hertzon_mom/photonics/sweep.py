"""Many wavelengths at once: the fields of a band lie in a small space, which a few solutions span.

The matrix is smooth over the frequency and is computed at a few frequencies only, with polynomials in between. One
factorisation in the middle of the band is applied to the residuals at the frequencies and ports that are worst; the
results extend the space until no residual of the sweep is larger than TOL. The narrow resonances come from the small
matrix, which is solved at every wavelength.
"""
from __future__ import annotations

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
        self.ops, self.ports, keep = [], [], []
        where = np.unique(np.round((np.arange(factors) + 0.5) * count / factors - 0.5).astype(int))
        for q, f in enumerate(self.nodes):
            sys = model.prepare(C0 / f, near=False)
            w = _lagrange(self.walls, f)
            sys["near"] = sum(c * v for c, v in zip(corr, w)).astype(np.complex64) if corr else model.cells.near.astype(np.complex64)
            self.ports.append(model.port_modes(sys))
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
        """The same sign of a mode at all nodes."""
        for p, q in zip(self.ports[:-1], self.ports[1:]):
            for (ma, _), (mb, vb) in zip(p, q):
                for i, (a, b) in enumerate(zip(ma, mb)):
                    if np.real(np.vdot(a.forward, b.forward)) < 0:
                        b.forward, b.backward, vb[i] = -b.forward, -b.backward, -vb[i]

    def weights(self, f):
        return _lagrange(self.nodes, f)


def _points(f0, f1, n):
    return (f0 + f1) / 2 + (f1 - f0) / 2 * np.cos(np.pi * (2 * np.arange(n)[::-1] + 1) / (2 * n))


def _lagrange(x, f):
    return np.array([np.prod([(f - b) / (a - b) for b in np.delete(x, i)]) for i, a in enumerate(x)])


def solve_band(band, freqs, tol=0.02, most=400, block=12, log=None):
    """S-parameters [frequency, out, in] and the effective indices at FREQS (THz)."""
    t0 = time.perf_counter()
    freqs = np.asarray(freqs, float)
    nq, npt, n = len(band.nodes), band.B[0].shape[1], band.B[0].shape[0]
    rng = np.random.default_rng(0)
    probes = 2 * most
    look = freqs if len(freqs) <= 80 else freqs[np.unique(np.linspace(0, len(freqs) - 1, 80).astype(int))]
    V = np.zeros((n, 0), np.complex64)
    W = [np.zeros((n, 0), np.complex64) for _ in range(nq)]
    M = np.zeros((nq, 0, 0), complex)
    G = np.zeros((nq, 0, npt), complex)
    pick = rng.integers(0, 2, (probes, n)).astype(np.float32) * 2 - 1   # random combinations that measure the residuals
    sB = np.stack([pick @ b.astype(np.complex64) for b in band.B])
    sW = [np.zeros((probes, 0), np.complex64) for _ in range(nq)]
    size = np.linalg.norm(sB[nq // 2], axis=0) / np.sqrt(probes)
    new = np.concatenate([band.B[q] for q in np.unique([0, nq // 2, nq - 1])], 1)
    at_f = list(np.repeat(band.nodes[np.unique([0, nq // 2, nq - 1])], npt))
    rounds = 0
    while True:
        Z = np.empty(new.shape, np.complex64)
        for i, factor in enumerate(band.factors):
            mine = np.flatnonzero(np.abs(band.f_factor[:, None] - np.array(at_f)).argmin(0) == i)
            if len(mine):
                Z[:, mine] = factor.solve(new[:, mine])
        Q = _extend(V, Z)
        if not Q.shape[1]:                                         # single precision is exhausted
            full = _map(lambda f: _reduced(band, sWa, sB, f), freqs)
            break
        k, m = V.shape[1], Q.shape[1]
        grown = np.zeros((nq, k + m, k + m), complex)
        grown[:, :k, :k] = M
        G2 = np.zeros((nq, k + m, npt), complex)
        G2[:, :k] = G
        for q in range(nq):
            AQ = band.ops[q](Q)
            grown[q, :k, k:] = V.T @ AQ
            grown[q, k:, k:] = Q.T @ AQ
            grown[q, k:, :k] = grown[q, :k, k:].T                  # the matrix is symmetric
            G2[q, k:] = Q.T @ band.B[q]
            W[q] = np.concatenate([W[q], AQ], 1)
            sW[q] = np.concatenate([sW[q], pick @ AQ], 1)
        V, M, G = np.concatenate([V, Q], 1), grown, G2
        rounds += 1
        sWa = np.stack(sW)
        use = min(probes, 2 * V.shape[1] + 60)
        small = _map(lambda f: _reduced(band, sWa[:, :use], sB[:, :use], f), look)
        res = np.array([r for _, _, r in small]) / size
        worst = res.max()
        if worst < tol:                                            # the sweep may have resonances between them
            full = _map(lambda f: _reduced(band, sWa[:, :use], sB[:, :use], f), freqs)
            every = np.array([r for _, _, r in full]) / size
            worst = every.max()
            if worst >= tol:
                bad = np.flatnonzero(every.max(1) >= 0.5 * tol)
                look = np.unique(np.concatenate([look, freqs[bad[::max(1, len(bad) // 40)]], [freqs[every.max(1).argmax()]]]))
                small = _map(lambda f: _reduced(band, sWa[:, :use], sB[:, :use], f), look)
                res = np.array([r for _, _, r in small]) / size
        if log:
            log(f"{V.shape[1]} vectors, residual {worst:.1e}, {time.perf_counter() - t0:.0f} s")
        if worst < tol or V.shape[1] >= most:
            if worst >= tol:
                full = _map(lambda f: _reduced(band, sWa[:, :use], sB[:, :use], f), freqs)
            break
        new, at_f = [], []
        left = res.copy()
        for _ in range(block):
            i, p = np.unravel_index(left.argmax(), left.shape)
            if left[i, p] < 0.3 * tol:
                break
            w, y, _ = small[i]
            new.append(sum(c * (b[:, p] - v @ y[:, p].astype(np.complex64)) for c, b, v in zip(w, band.B, W)) / size[p])
            at_f.append(look[i])
            left[np.abs(look - look[i]) <= (look.max() - look.min()) / 40, p] = 0
        new = np.stack(new, 1)
    S = np.empty((len(freqs), npt, npt), complex)
    for i, f in enumerate(freqs):
        w, y, _ = full[i]
        half = np.tensordot(w, G, 1).T @ y                        # the error of the sum below is of second order
        S[i] = half + half.T - y.T @ np.tensordot(w, M, 1) @ y
    if (np.abs(S) ** 2).sum(1).max() > 1.02:
        warnings.warn("The sweep gives more power at the ports than goes in; use a smaller tol", RuntimeWarning, stacklevel=3)
    beta = np.stack([band.weights(f) @ band.beta for f in freqs])
    neff = beta * C0 / (2 * np.pi * freqs[:, None])
    info = dict(vectors=V.shape[1], rounds=rounds, residual=worst, converged=bool(worst < tol), nodes=nq,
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


def _reduced(band, sW, sB, f):
    """Weights of the nodes, the combination of the vectors with the smallest residual, and the residual for every port."""
    w = band.weights(f)
    A, b = np.tensordot(w, sW, 1), np.tensordot(w, sB, 1)
    Q, R = np.linalg.qr(A)
    c = Q.conj().T @ b
    return w, np.linalg.solve(R, c), np.linalg.norm(b - Q @ c, axis=0) / np.sqrt(len(b))
