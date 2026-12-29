"""Frequency sweep of a board on an infinite ground: one factorisation and one small basis for a whole band.

w Z(w) is a smooth function of the frequency, over a band a Chebyshev series of a few terms (Series). The matrix fill
writes these terms at once: the constant one in double precision, because the potentials of the charges on fine cells and
of the currents nearly cancel in a resonance, the others in single precision.

Only the matrix in the middle of the band is factorised, in single precision (Band). Every step applies this factor to the
residuals at the frequencies and ports that are worst, eight at a time, and adds the results to one basis for all
frequencies and ports. The system of this basis is small, it is solved at every frequency (Galerkin, with the transposed
basis: the matrix is symmetric, which makes the error of the port currents quadratic). The steps end when a correction
no longer changes the currents of the feed lines. The steps need far fewer operations than a full solution at every
frequency of the basis.
"""
from concurrent.futures import ThreadPoolExecutor
import time

import numba as nb
import numpy as np
import scipy.linalg as sla
from numpy.polynomial.chebyshev import chebvander

from .board import blas
from .greens import C0
from .simd import load8, pointer, splat8, store
from .symsolve import SymFactor

BLOCK = 8                  # residuals per step, as many as _times takes at once
SKETCH = 48                # random combinations of the equations that measure the residual
GRID = 201                 # frequencies at which it is watched, at most
PHASE = 30.0               # rad: half the change of phase across the board, along the metal, over one band
LAST = 1e-3                # largest part of the last term of the series in S
MOST = 17                  # terms of a series


@nb.njit(parallel=True, cache=True)
def _times(W0, W1, x, y):
    """y[i, k] = sum_j W_k[i, j] x[j] for eight vectors at once: x (N, 16) and y (N, n, 16), real parts, then imaginary
    parts; W_0 (N, N, 2), the others in W1 (N, N, 2 (n - 1)), real parts, then imaginary parts."""
    N, n = y.shape[0], y.shape[1]
    for t in nb.prange((N + 15) // 16):
        px, py = pointer(x), pointer(y)
        for i in range(16 * t, min(16 * t + 16, N)):
            for k in range(n):
                a = splat8(0.0); b = a; c = a; d = a
                for j in range(N):
                    if k == 0:
                        u = splat8(W0[i, j, 0]); v = splat8(W0[i, j, 1])
                    else:
                        u = splat8(np.float64(W1[i, j, k - 1])); v = splat8(np.float64(W1[i, j, n - 2 + k]))
                    xr = load8(px, 16 * j); xi = load8(px, 16 * j + 8)
                    a += u * xr; b += v * xi; c += u * xi; d += v * xr
                store(py, 16 * (i * n + k), a - b); store(py, 16 * (i * n + k) + 8, c + d)


@nb.njit(parallel=True, cache=True)
def _middle(W0, W1, t, s, M):
    """M = sum_k t[k] W_k, rows and columns times s."""
    N = len(s); n = len(t)
    for i in nb.prange(N):
        for j in range(N):
            a = t[0] * W0[i, j, 0]; b = t[0] * W0[i, j, 1]
            for k in range(1, n):
                a += t[k] * W1[i, j, k - 1]; b += t[k] * W1[i, j, n - 2 + k]
            M[i, j] = complex(s[i] * s[j] * a, s[i] * s[j] * b)


class Series:
    """w Z(w) between the frequencies lo and hi, sum_k t_k(f) W_k with n terms: Chebyshev polynomials first, and two more
    terms with every call of more()."""

    def __init__(self, model, lo, hi, n, load=0.0):
        """load: resistance (ohm) in series with every port gap. It keeps the feed lines from resonating between their
        ends; S does not depend on it."""
        self.model, self.lo, self.hi, self.load, self.parts, self.x = model, lo, hi, load, [], np.zeros(0)
        x = np.cos(np.pi * (np.arange(n) + 0.5) / n); self.first = n
        self.fill(x, np.linalg.inv(chebvander(x, n - 1)))

    @property
    def n(self):
        return len(self.x)

    def fill(self, x, C):
        """Adds the frequencies x (-1..1 across the band), as the terms sum_l C[k, l] w_l Z(w_l)."""
        f = (self.lo + self.hi) / 2 + (self.hi - self.lo) / 2 * np.asarray(x); W0, W1 = self.model.assemble_series(f, C)
        V = self.model.excitation().real; m = len(C) - 1; c = self.load * (C @ (2 * np.pi * f))
        for v in V.T if self.load else ():
            e = np.flatnonzero(v); at = np.ix_(e, e); v = np.outer(v[e], v[e]); W0[at + (0,)] += c[0] * v
            for k in range(m): W1[at + (k,)] += c[k + 1] * v
        self.parts.append((W0, W1)); self.x = np.r_[self.x, x]

    def more(self):
        """Two more terms: the series becomes exact at two more frequencies, where its error is largest (first the ends
        of the band)."""
        x = np.linspace(-1, 1, 801); new = []
        for _ in range(2):
            new.append(x[np.argmax(np.prod(abs(x[:, None] - np.r_[self.x, new]), 1))])
        self.fill(new, np.array([[1.0, 0.0], [-1.0, 1.0]]))         # the value at the first and the step to the second

    def weights(self, f):
        """t_k at the frequencies f: (len(f), n)."""
        x = (2 * np.asarray(f, float) - self.lo - self.hi) / (self.hi - self.lo); n = self.first
        if self.n == n: return chebvander(x, n - 1)
        d = self.x[:, None] - self.x + np.eye(self.n); L = np.ones((len(x), self.n))                 # Lagrange polynomials
        for i, q in enumerate(self.x):
            o = np.arange(self.n) != i; L[:, o] *= (x[:, None] - q) / d[o, i]
        T = L.copy(); T[:, :n] = L[:, :n] @ chebvander(self.x[:n], n - 1); T[:, n::2] += L[:, n + 1::2]
        return T

    def times(self, X, since=0):
        """W_k X for X (N, K), from the term `since` on: (N, terms, K)."""
        N, K = X.shape; out = np.empty((N, self.n - since, K), complex); at = -since
        for W0, W1 in self.parts:
            n = 1 + W1.shape[2] // 2
            for a in range(0, K if at >= 0 else 0, 8):
                c = X[:, a:a + 8]; m = c.shape[1]; x = np.zeros((N, 16)); y = np.empty((N, n, 16))
                x[:, :m] = c.real; x[:, 8:8 + m] = c.imag; _times(W0, W1, x, y)
                out[:, at:at + n, a:a + 8] = y[:, :, :m] + 1j * y[:, :, 8:8 + m]
            at += n
        return out

    def middle(self, double=False):
        """The matrix in the middle of the band, scaled to a diagonal of one, and the scale."""
        W0, W1 = self.parts[0]; n = self.first; i = np.arange(len(W0)); t = chebvander(np.zeros(1), n - 1)[0]
        d = t[0] * (W0[i, i, 0] + 1j * W0[i, i, 1]) + (W1[i, i, :n - 1] + 1j * W1[i, i, n - 1:]) @ t[1:]
        s = abs(d) ** -0.5; M = np.empty((len(s),) * 2, complex if double else np.complex64)
        _middle(W0, W1, t, s, M)
        return M, s


class _Double:
    """LU of a matrix in double precision."""

    def __init__(self, A):
        self.lu = sla.lu_factor(A, overwrite_a=True, check_finite=False)

    def solve(self, b):
        return sla.lu_solve(self.lu, b, check_finite=False)


class Band:
    """Solutions between two frequencies."""

    def __init__(self, model, lo, hi, n, load, times, gpu=False):
        self.model, self.times, self.load = model, times, load
        t = time.time(); self.series = Series(model, lo, hi, n, load); times['fill'] += time.time() - t
        t = time.time(); M, self.scale = self.series.middle(); self.lu = None
        if gpu:
            from .solver import _LU32
            self.lu = _LU32(M, True)
        else:
            with blas(nb.get_num_threads() if len(M) > 1500 else 1): lu = SymFactor(M, overwrite=True)
            if lu.ok: self.lu = lu
        if self.lu is None: self.sharper()
        times['lu'] += time.time() - t
        self.V = model.excitation().real; self.B = self.V * self.scale[:, None]; N, P = self.B.shape
        self.Q, self.D = np.zeros((N, 0), complex), np.zeros((N, 0), complex)                          # basis, W_k basis
        self.A = np.zeros((n, 0, 0), complex); self.I = [np.zeros((M.shape[0], 0), complex) for _, M in model.samp]
        self.R = np.random.default_rng(1).normal(size=(SKETCH, N)) / SKETCH ** 0.5; self.RD = np.zeros((SKETCH, 0), complex)
        self.steps = 0

    def sharper(self):
        """The factor in double precision, for the low frequencies where the potential of the charges is much larger
        than that of the currents."""
        self.lu = None
        with blas(nb.get_num_threads()): self.lu = _Double(self.series.middle(True)[0])

    def extend(self, X):
        """Adds the columns X to the basis."""
        t = time.time(); Q, n = self.Q, self.series.n; X = X / np.linalg.norm(X, axis=0)
        for _ in range(2):
            X = X - Q @ (Q.conj().T @ X)
        U, s, _ = np.linalg.svd(X, full_matrices=False); q = U[:, s > 1e-8]
        q = q - Q @ (Q.conj().T @ q); q = np.linalg.qr(q)[0]; old, k = Q.shape[1], Q.shape[1] + q.shape[1]
        Y = self.scale[:, None, None] * self.series.times(self.scale[:, None] * q)                     # (N, n, new)
        self.Q = np.hstack([Q, q]); A = np.zeros((n, k, k), complex); A[:, :old, :old] = self.A
        new = np.einsum('ij,ink->njk', self.Q, Y, optimize=True)
        A[:, :, old:] = new; A[:, old:, :old] = new[:, :old].transpose(0, 2, 1); self.A = A
        Y = Y.transpose(0, 2, 1).reshape(len(q), -1)                # columns: vector by vector, all terms of each
        self.D = np.hstack([self.D, Y]); self.RD = np.hstack([self.RD, self.R @ Y])
        self.I = [np.hstack([i, M @ (self.scale[:, None] * q)]) for i, (_, M) in zip(self.I, self.model.samp)]
        self.times['proj'] += time.time() - t

    def more(self):
        """Two more terms in the series, for the same basis."""
        n = self.series.n; t = time.time(); self.series.more(); self.times['fill'] += time.time() - t; t = time.time()
        Y = self.scale[:, None, None] * self.series.times(self.scale[:, None] * self.Q, n); N, _, k = Y.shape
        self.A = np.concatenate([self.A, np.einsum('ij,ink->njk', self.Q, Y, optimize=True)])
        self.D = np.concatenate([self.D.reshape(N, k, n), Y.transpose(0, 2, 1)], 2).reshape(N, -1); self.RD = self.R @ self.D
        self.times['proj'] += time.time() - t

    def reduced(self, f, drop=0):
        """Solutions in the basis at the frequencies f: (len(f), basis, port). drop: leave out the last terms."""
        T = self.series.weights(f); T[:, self.series.n - drop:] = 0; QB = self.Q.T @ self.B
        w = 2 * np.pi * np.asarray(f, float); n, k = self.series.n, self.Q.shape[1]; size = max(1, min(64, 2 ** 22 // k ** 2))

        def part(i):
            return np.linalg.solve((T[i] @ self.A.reshape(n, -1)).reshape(-1, k, k), w[i, None, None] * QB)
        with ThreadPoolExecutor(nb.get_num_threads()) as ex:
            return np.concatenate(list(ex.map(part, [slice(a, a + size) for a in range(0, len(w), size)])))

    def run(self, f, tol, most, log=None):
        """Extends the basis until the currents of the feed lines are right within tol at the frequencies f. Returns the
        relative residual (len(f), port) and whether the steps converged."""
        times = self.times; w = 2 * np.pi * f; T = self.series.weights(f); size = np.linalg.norm(self.B, axis=0)
        RB = self.R @ self.B; P = len(size); gap = max(1, len(f) // (2 * BLOCK // P + 3)); errors = []; last = False
        t = time.time(); X = None if self.steps else self.lu.solve(self.B); times['lu'] += time.time() - t
        while True:
            if X is not None: self.extend(X); self.steps += 1
            k = self.Q.shape[1]
            t = time.time(); Y = self.reduced(f)
            C = np.einsum('fkp,fn->fpkn', Y, T).reshape(len(f), P, -1)                                   # shares of D
            res = np.linalg.norm(w[:, None, None] * RB.T - C @ self.RD.T, axis=2) / (w[:, None] * size)
            if last or k >= most:
                times['greedy'] += time.time() - t
                return res, last
            left, pairs = res.copy(), []                            # the worst frequencies and ports, apart from each other
            while len(pairs) < BLOCK and (not pairs or left.max() > 0.02 * res.max()):
                j, p = np.unravel_index(left.argmax(), left.shape); pairs.append((j, p)); left[max(0, j - gap):j + gap + 1, p] = 0
            j, p = np.array(pairs).T; R = w[j] * self.B[:, p] - self.D @ C[j, p].T; times['greedy'] += time.time() - t
            t = time.time(); X = self.lu.solve(R); x = self.scale[:, None] * X
            change = np.max([abs(M @ x).max(0) for _, M in self.model.samp], 0)
            errors.append((change / np.max([abs(np.einsum('ik,ck->ic', i, Y[j, :, p])).max(0) for i in self.I], 0)).max())
            last = errors[-1] < tol
            if log: log('%d vectors: residual %.1e, currents change by %.1e' % (k, res.max(), errors[-1]))
            if not last and len(errors) > 6 and min(errors[-5:]) > 0.5 * min(errors[:-5]) and not isinstance(self.lu, _Double):
                self.sharper(); X = self.lu.solve(R); errors = []
            times['lu'] += time.time() - t

    def gaps(self, f, drop=0):
        """The reduced solutions for 1 V in the gap of each port, without the load."""
        Y = self.reduced(f, drop); G = self.load * np.einsum('kq,fkp->fqp', self.Q.T @ self.B, Y)
        return Y @ np.linalg.inv(np.eye(G.shape[1]) - G)

    def solutions(self, f):
        """Currents (len(f), Ne, port) for 1 V in the gap of each port and none in the others."""
        return np.array([self.scale[:, None] * (self.Q @ y) for y in self.gaps(f)])

    def line_currents(self, f, drop=0):
        """The samples of these currents on the feed lines, for line_waves."""
        Y = self.gaps(f, drop)
        return [(x, np.einsum('ik,fkp->fip', i, Y)) for (x, _), i in zip(self.model.samp, self.I)]


def line_waves(model, f, data, start=None):
    """S of the waves on the feed lines at the increasing frequencies f, as Model.waves finds it one by one: the same
    fit, all frequencies together. data: for every port the places x and the currents (len(f), x, excitation) of
    Model.samp. start: propagation constants per wavenumber and line width, close to f[0]. Returns S, the
    propagation constants (len(f), port), and start for a band above."""
    key = lambda p: (round(p['width'], 9), p['_layer'])
    keys = [key(p) for p in model.ports]; P = len(keys); A = np.zeros((len(f), P, P), complex); B = A.copy()
    gams = np.zeros((len(f), P), complex); k0 = 2 * np.pi * f / C0; out = {}
    if start is None:
        model.waves(None, data=[(x, I[0]) for x, I in data]); start = {q: g / k0[0] for q, g in model._last_gam_w.items()}
    for q in sorted(set(keys)):
        ks = [k for k in range(P) if keys[k] == q]; x = data[ks[0]][0]
        J = np.concatenate([data[k][1] / np.linalg.norm(data[k][1], axis=(1, 2))[:, None, None] for k in ks], 2)
        ratio = np.zeros(len(f), complex); a = 0                    # propagation constant over k0: nearly constant
        while a < len(f):                                           # from there on up, some octave parts at a time
            b = max(a + 1, int(np.searchsorted(f, 1.3 * f[a], side='right')))
            r, ok = _fit(x, J[a:b], start[q] if a == 0 else ratio[a - 1], k0[a:b])
            if not ok:                                              # one by one, as before
                g = {q: start[q] * k0[0] if a == 0 else ratio[a - 1] * k0[a - 1]}
                for i in range(a, b):
                    one = [(x_, I[i]) for x_, I in data]; model.waves(None, data=one, gam_start=None if a == 0 and i == 0 else {**{z: g[q] for z in keys}, **g})
                    g = {q: model._last_gam_w[q]}; r[i - a] = g[q] / k0[i]
            ratio[a:b] = r; a = b
        out[q] = ratio[-1]; g = ratio * k0
        E = np.exp(-g[:, None] * x); E = np.stack([E, 1 / E], 2); H = E.conj().transpose(0, 2, 1); G = np.linalg.solve(H @ E, H)
        for k in ks:
            c = G @ data[k][1]; A[:, k] = c[:, 0]; B[:, k] = -c[:, 1]; gams[:, k] = g
    return B @ np.linalg.inv(A), gams, out


def _fit(x, J, ratio, k0):
    """Propagation constants g / k0 that make sum |J - E(g) c|^2 smallest over g and the amplitudes c of the two waves
    E = exp(-+ g x), at every frequency: Gauss-Newton steps with the amplitudes eliminated. And whether they converged."""
    g = ratio * k0 * np.ones(len(k0), complex); size = abs(x).max()
    for _ in range(25):
        e = np.exp(-g[:, None] * x); E = np.stack([e, 1 / e], 2); H = E.conj().transpose(0, 2, 1); G = np.linalg.solve(H @ E, H)
        c = G @ J; d = np.stack([-x * e, x / e], 2) @ c; d = d - E @ (G @ d)
        s = np.einsum('fnk,fnk->f', d.conj(), J - E @ c) / np.einsum('fnk,fnk->f', d.conj(), d).real
        g = g + s
        if not np.isfinite(g).all(): break
        if (abs(s) * size).max() < 1e-11:
            return g / k0, bool((abs(g / k0 / ratio - 1) < 0.3).all())
    return g / k0, False


def band_sweep(*args, **kw):
    """_sweep with the products in one thread each: the threads of the matrix fill and of _times need the cores."""
    with blas(1):
        return _sweep(*args, **kw)


def _sweep(model, fmin, fmax, grid, tol=1e-4, kmax=40, log=None, z0=50.0, nnodes=None, gpu=False, at=()):
    """S at the frequencies grid (fmin to fmax), see solver.rb_sweep. Bands are as wide as a wave on the metal changes
    its phase across the board by PHASE; every band gets as many terms as its width needs for the coupling within a
    good wavelength (farther on electrically thick substrates). How much S changes without the last term tells what the
    next ones may matter: more than LAST, and the series gets two more terms, until they change S by less than that."""
    from .solver import _free_memory, renorm
    f, back = np.unique(np.r_[np.asarray(grid, float), np.asarray(at, float)], return_inverse=True); say = log or (lambda s: None)
    N, P, st = model.mesh.Ne, len(model.ports), model.stack; load = float(np.mean(model.port_zc(fmin, None).real))
    times = dict(fill=0.0, lu=0.0, proj=0.0, greedy=0.0, waves=0.0); checks, middles, vectors = [], [], 0
    S, err, gams = np.zeros((len(f), P, P), complex), np.zeros(len(f)), np.zeros((len(f), P), complex); X = {}
    k = 2 * np.pi / C0 * np.sqrt(st.er.max()); cuts = int(np.ceil(k * (fmax - fmin) / 2 * model.rmax / PHASE - 1e-9))
    edges = np.linspace(min(fmin, f[0]), max(fmax, f[-1]), max(1, cuts) + 1); todo = list(zip(edges[:-1], edges[1:]))
    done = np.zeros(len(f), bool); start = None; free = _free_memory(); room = int((0.8 * free / N ** 2 - 16) / 8) if free else MOST

    def terms(lo, hi):
        lam = 2 * C0 / (lo + hi); reach = min(model.rmax, lam * (1.2 + 1600 * (st.z[model.layer_if].max() / lam) ** 2))
        if st.covered: reach = model.rmax * np.sqrt(st.er.max())
        return max(4, int(np.ceil(2.7 + np.pi / C0 * (hi - lo) * reach)))
    while todo:
        lo, hi = todo.pop(0); on = np.flatnonzero((f >= lo) & (f <= hi) & ~done)
        if not len(on):
            continue
        lo, hi = f[on[0]], f[on[-1]]; halves = [(lo, (lo + hi) / 2), ((lo + hi) / 2, hi)]; wide = hi - lo > 1e-3 * hi
        if len(on) < 3 or hi - lo < 1e-6 * hi:                      # few frequencies: one by one
            for i in on:
                with blas(nb.get_num_threads()): S[i], gams[i], tm, x = model.solve(f[i], method='dense')
                middles.append(f[i]); done[i] = True
                times['fill'] += tm['fill']; times['lu'] += tm['solve']
                if f[i] in at: X[f[i]] = x
            start = None
            continue
        n = nnodes or terms(lo, hi); most = min(MOST, max(4, room))
        if n > most and nnodes is None and wide:
            todo[:0] = halves
            continue
        t = time.time(); band = Band(model, lo, hi, n, load, times, gpu); middles.append((lo + hi) / 2)
        pick = lambda m: on[np.unique(np.linspace(0, len(on) - 1, min(len(on), m)).astype(int))]
        few, watch = pick(33), f[pick(GRID)]
        waves = lambda drop=0: line_waves(model, f[few], band.line_currents(f[few], drop), start)[0]
        res, ok = band.run(watch, tol, kmax * max(P, 6), log); now = waves(); change = abs(waves(1) - now).max()
        while True:
            checks.append((band.series.n, float(change)))
            if not ok or change <= max(LAST, 3 * tol) or nnodes or band.series.n + 2 > most: break
            last = now; band.more(); res, ok = band.run(watch, tol, kmax * max(P, 6), log); now = waves(); change = abs(now - last).max()
        say('%.4g to %.4g GHz: %d terms, %d vectors in %d steps, change by the last terms %.0e, %.2f s' % (
            lo / 1e9, hi / 1e9, band.series.n, band.Q.shape[1], band.steps, change, time.time() - t))
        if nnodes is None and (change > max(LAST, 3 * tol) or not ok) and wide:
            todo[:0] = halves; band = None                          # too wide for one series or one basis
            continue
        if not ok: say('the solution has not converged')
        t = time.time(); S[on], gams[on], start = line_waves(model, f[on], band.line_currents(f[on]), start); times['waves'] += time.time() - t
        done[on] = True; err[on] = np.interp(f[on], watch, res.max(1)); vectors += band.Q.shape[1]
        for q in set(at) & set(f[on]): X[q] = band.solutions([q])[0]
        band = None                                                 # before the next large allocation
    ZC = np.array([model.port_zc(q, g) for q, g in zip(f, gams)])
    if z0 is not None: S = np.array([renorm(s, z, z0) for s, z in zip(S, ZC)])
    out = back[:len(grid)]
    times.update(zc=ZC[out], n_lu=len(middles), interp_check=checks, vectors=vectors, split=len(middles) > 1, gpu=bool(gpu), N=int(N))
    if len(at): times['X'] = np.array([X[q] for q in np.asarray(at, float)])
    return np.asarray(grid, float), S[out], np.array(middles), times, err[out]
