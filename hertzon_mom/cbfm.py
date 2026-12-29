"""Compressed solution of large boards: characteristic basis functions (CBFM) on a compressed matrix.

A dense matrix needs 16 N^2 bytes and N^3 operations. Here the coupling of distant parts of the board is stored as
low-rank products (adaptive cross approximation, ACA), and the system is solved iteratively. The preconditioner has two
levels: characteristic basis functions of compact domains (the currents that plane waves, the domain's own ports and
the neighbouring domains induce on it) form a small coarse system, and overlapping local solutions remove the rest. The
result converges to the solution of the full matrix; the basis functions only decide how many iterations it takes.

The CBFM follows OpenCBFM by Rob Maaskant (MIT licence, see LICENSE-OpenCBFM.txt), rewritten and extended.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import numba as nb
import scipy.linalg as sla
import scipy.sparse as sp
from threadpoolctl import threadpool_limits
from . import integrals as F
from .greens import MU0, C0, table_grid

SIZE = 1000                # basis functions per domain
DIRECTIONS = 72            # plane waves per polarisation that excite every domain
OVERLAP = 2                # rings of neighbouring functions around a domain in the local solutions
LEAF = 96                  # smallest cluster of the matrix compression
ACA_TOL = 1e-5             # relative accuracy of a compressed block
RHS = 16                   # right-hand sides solved together


def _map(fun, jobs):
    """fun over jobs on all threads, one BLAS thread each."""
    with threadpool_limits(1), ThreadPoolExecutor(F.nb.get_num_threads()) as ex:
        return list(ex.map(fun, jobs))


# ------------------------------------------------------------------------------------------------ matrix entries
@nb.njit(nogil=True, cache=True)
def _green(tab, grid, ntab, r2):
    """Vector and scalar potential at the distance sqrt(r2): tab (ntab - 1, 8), a cubic on every step of
    greens.table_grid. The linear interpolation of the dense fill leaves a noise that spoils the compression."""
    lr0, dlr, nlog, rs, dr = grid
    if r2 > rs * rs and nlog < ntab:
        x = nlog - 1 + (np.sqrt(r2) - rs) / dr
    else:
        x = (0.5 * np.log(r2) - lr0) / dlr
    i = min(max(int(x), 0), ntab - 2); b = x - i; t = tab[i]
    return (t[0] + b * (t[1] + b * (t[2] + b * t[3])), t[4] + b * (t[5] + b * (t[6] + b * t[7])))


@nb.njit(nogil=True, cache=True, error_model='numpy')
def _entries(Z, tris, src, rowmap, colmap, srcpos, P, area, cent, diam, tedge, slen, q7, w7, q3, w3, ptr, qidx, PAn, PQn,
             lay, pid, grid, rem, rem0, tot, cA, cq, far_fac):
    """Add the reactions of the test triangles tris on the triangles src to Z[rowmap, colmap] (map < 0: not wanted),
    with the quadrature rules of integrals.fill_many. srcpos: position of every triangle in src or -1."""
    ntab = tot.shape[1] + 1; S = len(src)
    near = np.full(S, -1, np.int64); PA = np.empty((3, 3), np.complex128)
    pp = np.empty((7, 2)); pq = np.empty((7, 2)); r = np.empty(3, np.int64); c = np.empty(3, np.int64)
    for p in tris:
        some = False
        for i in range(3):
            r[i] = rowmap[tedge[p, i]] if tedge[p, i] >= 0 else -1
            some |= r[i] >= 0
        if not some:
            continue
        for k in range(ptr[p], ptr[p + 1]):
            s = srcpos[qidx[k]]
            if s >= 0: near[s] = k
        cx = cent[p, 0]; cy = cent[p, 1]
        for s in range(S):
            q = src[s]; pr = pid[lay[p], lay[q]]
            for j in range(3):
                c[j] = colmap[tedge[q, j]] if tedge[q, j] >= 0 else -1
            dx = cx - cent[q, 0]; dy = cy - cent[q, 1]; dc = dx * dx + dy * dy; lim = far_fac * max(diam[p], diam[q])
            if near[s] < 0 and dc > lim * lim:
                gA, gq = _green(tot[pr], grid, ntab, dc)
                gA *= cA; gq *= cq
                for i in range(3):
                    if r[i] < 0: continue
                    ax = cx - P[p, i, 0]; ay = cy - P[p, i, 1]
                    for j in range(3):
                        if c[j] < 0: continue
                        ab = ax * (cent[q, 0] - P[q, j, 0]) + ay * (cent[q, 1] - P[q, j, 1])
                        Z[r[i], c[j]] += slen[p, i] * slen[q, j] * (gA * ab + gq)
                continue
            if near[s] >= 0:
                PA[:] = PAn[near[s]]; PQ = PQn[near[s]]; near[s] = -1
                n = 7; qr = q7; w = w7; tab = rem[pr]; zA = rem0[pr, 0]; zq = rem0[pr, 1]
            else:
                PA[:] = 0; PQ = 0j
                n = 3; qr = q3; w = w3; tab = tot[pr]; zA = 0j; zq = 0j
            for k in range(n):
                for d in range(2):
                    pp[k, d] = qr[k, 0] * P[p, 0, d] + qr[k, 1] * P[p, 1, d] + qr[k, 2] * P[p, 2, d]
                    pq[k, d] = qr[k, 0] * P[q, 0, d] + qr[k, 1] * P[q, 1, d] + qr[k, 2] * P[q, 2, d]
            aa = area[p] * area[q]; r2min = np.exp(2 * grid[0])
            for k in range(n):
                for l in range(n):
                    dx = pp[k, 0] - pq[l, 0]; dy = pp[k, 1] - pq[l, 1]; r2 = dx * dx + dy * dy
                    if r2 <= r2min:
                        gA = zA; gq = zq
                    else:
                        gA, gq = _green(tab, grid, ntab, r2)
                    ww = w[k] * w[l] * aa
                    PQ += ww * gq; gA *= ww
                    for i in range(3):
                        ax = pp[k, 0] - P[p, i, 0]; ay = pp[k, 1] - P[p, i, 1]
                        for j in range(3):
                            PA[i, j] += gA * (ax * (pq[l, 0] - P[q, j, 0]) + ay * (pq[l, 1] - P[q, j, 1]))
            for i in range(3):
                if r[i] < 0: continue
                for j in range(3):
                    if c[j] >= 0:
                        Z[r[i], c[j]] += slen[p, i] * slen[q, j] / aa * (cA * PA[i, j] + cq * PQ)


@nb.njit(nogil=True, cache=True, error_model='numpy')
def _aca(rows, cols, tol, maxrank, U, V, rsrc, csrc, rpos, cpos, rmap, cmap, one, sup, args):
    """Partially pivoted ACA of Z[rows, cols] ~ U^T V; returns the rank, or -1 beyond maxrank."""
    m = len(rows); n = len(cols); seen = np.zeros(m, np.bool_); buf = np.empty((1, max(m, n)), np.complex128)
    i = 0; rank = 0; small = 0; power = 0.0
    for step in range(min(m, n)):
        if rank >= maxrank:
            return -1
        b = buf[:, :n]; b[:] = 0; e = rows[i]; one[e] = 0
        _entries(b, sup[e], csrc, one, cmap, cpos, *args)
        one[e] = -1; row = b[0].copy(); seen[i] = True
        for r in range(rank):
            u = U[r, i]
            for c in range(n): row[c] -= u * V[r, c]
        j = 0; best = 0.0
        for c in range(n):
            a = row[c].real ** 2 + row[c].imag ** 2
            if a > best: best = a; j = c
        if best < 1e-60:                                            # nothing left in this row: the next unseen one
            i = -1
            for r in range(m):
                if not seen[r]: i = r; break
            if i < 0: break
            continue
        b = buf[:, :m]; b[:] = 0; e = cols[j]; one[e] = 0
        _entries(b, sup[e], rsrc, one, rmap, rpos, *args)           # the matrix is symmetric
        one[e] = -1; col = b[0].copy(); piv = row[j]; nu = 0.0; nv = 0.0; cross = 0.0
        for r in range(rank):
            u = V[r, j]
            for c in range(m): col[c] -= u * U[r, c]
        for c in range(m):
            col[c] /= piv; nu += col[c].real ** 2 + col[c].imag ** 2
        for c in range(n): nv += row[c].real ** 2 + row[c].imag ** 2
        for r in range(rank):
            x = 0j; y = 0j
            for c in range(m): x += np.conj(col[c]) * U[r, c]
            for c in range(n): y += np.conj(row[c]) * V[r, c]
            cross += (x * y).real
        power += nu * nv + 2 * cross
        U[rank, :m] = col; V[rank, :n] = row; rank += 1
        # three small steps in a row: one alone is often accidental, because the two potentials and the metal layers
        # of a block are nearly independent of each other
        small = small + 1 if nu * nv < tol * tol * max(power, 0.0) else 0
        if small >= 3: break
        best = -1.0
        for c in range(m):
            if not seen[c]:
                a = col[c].real ** 2 + col[c].imag ** 2
                if a > best: best = a; i = c
        if best < 0: break
    return rank


@nb.njit(nogil=True, cache=True)
def _truncate(U, W, tol):
    """U W^T with as few terms as the accuracy tol needs, as (U, V): the cross approximation takes more. The columns
    of U and W are nearly independent, so the Cholesky factors of their Gram matrices replace two QR factorisations."""
    k = U.shape[1]; d = np.empty(k)                                 # sizes of the terms, both factors normalised
    for i in range(k):
        c = np.sqrt((W[:, i].real ** 2 + W[:, i].imag ** 2).sum()); e = np.sqrt((U[:, i].real ** 2 + U[:, i].imag ** 2).sum())
        W[:, i] /= c; U[:, i] /= e; d[i] = c * e
    lu = np.linalg.cholesky(np.ascontiguousarray(U.conj().T) @ U); lw = np.linalg.cholesky(np.ascontiguousarray(W.conj().T) @ W)
    ru = np.ascontiguousarray(lu.conj().T); rw = np.ascontiguousarray(lw.conj().T)
    u, s, v = np.linalg.svd((ru * d) @ np.ascontiguousarray(rw.T))
    n = k; rest = 0.0; lim = (tol * tol) * (s ** 2).sum()
    while n > 1 and rest + s[n - 1] ** 2 <= lim:
        rest += s[n - 1] ** 2; n -= 1
    a = np.linalg.solve(ru, np.ascontiguousarray(u[:, :n]) * s[:n]); b = np.linalg.solve(rw, np.ascontiguousarray(v[:n].T))
    return U @ np.ascontiguousarray(a), np.ascontiguousarray((W @ np.ascontiguousarray(b)).T)


def _pieces(y, n):
    """Cubic splines through y (ntab, K) on the two parts of a table (n logarithmic distances), as polynomials of the
    step: (ntab - 1, 4 K), lowest order first."""
    from scipy.interpolate import CubicSpline
    parts = [y[:n]] + ([y[n - 1:]] if n < len(y) else [])
    c = np.concatenate([CubicSpline(np.arange(len(p)), p).c[::-1] for p in parts], axis=1)     # (4, ntab - 1, K)
    return np.ascontiguousarray(c.transpose(1, 2, 0).reshape(len(y) - 1, -1))


class Entries:
    """Any block of the matrix Model.assemble(f) fills completely, with the same quadrature."""

    def __init__(self, model, f, far_fac=8.0):
        self.model = model; self.mesh = m = model.mesh; self.f = f; self.N = m.Ne
        kt = model._k_table(f); r, n = table_grid(kt, model.rmax)
        with ThreadPoolExecutor(F.nb.get_num_threads()) as ex:
            gs = list(ex.map(lambda k: model._greens_pair(f, k, kt), range(len(model.pairs))))
        tab = lambda A, q: np.array([_pieces(np.c_[getattr(g, A)[1:], getattr(g, q)[1:]], n) for g in gs])
        w = 2 * np.pi * f
        slen = m.tsign * m.elen[np.maximum(m.tedge, 0)]
        self._a = (model.P, m.area, m.cent, m.diam, m.tedge, slen, F.Q7, F.W7, F.Q3, F.W3, model.ptr, model.qidx,
                   model.PAn, model.PQn, m.lay, model.pid, (np.log(r[0]), np.log(r[1] / r[0]), n, r[n - 1], r[-1] - r[-2]),
                   tab('remA', 'remq'), np.array([[g.remA[0], g.remq[0]] for g in gs]), tab('totA', 'totq'),
                   1j * w / 4, 1 / (1j * w), float(far_fac))
        self.sup = [np.array([t for t in (a, b) if t >= 0]) for a, b in zip(m.tp, m.tm)]
        self._sup = np.c_[m.tp, m.tm]; self._sup2 = nb.typed.List(self.sup)
        self.loss = model.surface_impedance(w)
        self.via = np.full(self.N, -1); self.via[m.via_edges] = np.arange(len(m.via_edges))
        self.Zv = model.via_impedance(w)

    def _maps(self, ids):
        t = np.unique(self._sup[ids]); t = t[t >= 0]
        pos = np.full(len(self.mesh.tris), -1); pos[t] = np.arange(len(t))
        m = np.full(self.N, -1); m[ids] = np.arange(len(ids))
        return t, pos, m

    def block(self, rows, cols, dtype=np.complex128):
        Z = np.zeros((len(rows), len(cols)), np.complex128)
        rt, _, rm = self._maps(rows); ct, cp, cm = self._maps(cols)
        _entries(Z, rt, ct, rm, cm, cp, *self._a)
        if self.loss is not None:
            G = self.loss[rows][:, cols].tocoo(); Z[G.row, G.col] += G.data
        a, b = self._vias(rows), self._vias(cols)
        if len(a) and len(b):
            Z[np.ix_(a, b)] += self.Zv[np.ix_(self.via[rows[a]], self.via[cols[b]])]
        return Z.astype(dtype, copy=False)

    def _vias(self, ids):
        return np.flatnonzero(self.via[ids] >= 0)

    def low_rank(self, rows, cols, tol):
        """(U, V) with Z[rows, cols] ~ U V, or None when the block does not compress."""
        m, n = len(rows), len(cols)
        rt, rp, rm = self._maps(rows); ct, cp, cm = self._maps(cols)
        most = min(max(4, m * n // (m + n)), m, n)                  # half of the memory of the dense block
        U, V = np.empty((most, m), complex), np.empty((most, n), complex)
        k = _aca(rows, cols, tol, most, U, V, rt, ct, rp, cp, rm, cm, np.full(self.N, -1), self._sup2, self._a)
        if k < 0:
            return None
        try:
            U, V = _truncate(U[:k].T.copy(), V[:k].T.copy(), tol)
        except np.linalg.LinAlgError:                               # dependent terms: as they are
            U, V = U[:k].T, V[:k]
        a, b = self._vias(rows), self._vias(cols)
        if len(a) and len(b):                                       # the coupling of the via walls, by its own factors
            u, s, v = np.linalg.svd(self.Zv[np.ix_(self.via[rows[a]], self.via[cols[b]])], full_matrices=False)
            q = max(1, int((s > tol * s[0]).sum()))
            u2 = np.zeros((m, q), complex); v2 = np.zeros((q, n), complex)
            u2[a] = u[:, :q] * s[:q]; v2[:, b] = v[:q]
            U = np.c_[U, u2]; V = np.r_[V, v2]
        return U.astype(np.complex64), V.astype(np.complex64)


# ------------------------------------------------------------------------------------------------ compressed matrix
def _bisect(p, ids, size):
    """Compact groups of at most size points."""
    if len(ids) <= size:
        return [ids]
    q = p[ids] - p[ids].mean(0)
    o = np.argsort(q @ np.linalg.eigh(q.T @ q)[1][:, -1], kind='stable')
    parts = -(-len(ids) // size); cut = len(ids) * (parts // 2) // parts
    return _bisect(p, ids[o[:cut]], size) + _bisect(p, ids[o[cut:]], size)


class Operator:
    """The matrix as dense near blocks and low-rank far blocks; only the upper half is stored (it is symmetric). The
    near blocks are in double precision: vector and scalar potential nearly cancel in resonant currents on fine cells,
    single precision alone changes S of a narrow filter by 1e-3.

    The first level are the domains; two clusters further apart than the smaller one is large are compressed, the others
    are split down to LEAF functions."""

    def __init__(self, entries, size=SIZE, tol=ACA_TOL):
        self.e = entries; m = entries.mesh; st = entries.model.stack; self.N = m.Ne
        z = st.z[entries.model.layer_if][m.lay]
        lo = np.c_[m.nodes[m.tris].min(1), z]; hi = np.c_[m.nodes[m.tris].max(1), z]          # boxes of the triangles
        tm = np.where(m.tm >= 0, m.tm, m.tp)
        self.lo = np.minimum(lo[m.tp], lo[tm]); self.hi = np.maximum(hi[m.tp], hi[tm]); self.mid = (self.lo + self.hi) / 2
        self.trees = [self._tree(d, 0) for d in _bisect(self.mid, np.arange(self.N), size)]
        self.dom = [t['ids'] for t in self.trees]
        self.off = np.cumsum([0] + [len(d) for d in self.dom]); self.perm = np.concatenate(self.dom)
        self.inv = np.empty(self.N, int); self.inv[self.perm] = np.arange(self.N)
        jobs = []
        for i in range(len(self.dom)):
            self._halves(self.trees[i], i, jobs)
            for j in range(i + 1, len(self.dom)):
                self._split(self.trees[i], self.trees[j], i, j, jobs)
        jobs.sort(key=lambda q: -len(q[2]['ids']) * len(q[3]['ids']))

        def build(job):
            i, j, a, b, far = job
            U = entries.low_rank(a['ids'], b['ids'], tol) if far else None
            U, V = U if U is not None else (entries.block(a['ids'], b['ids']), None)
            return i, j, a['at'], b['at'], U, V
        self.blocks = _map(build, jobs)
        self.bytes = sum(b[4].nbytes + (0 if b[5] is None else b[5].nbytes) for b in self.blocks)
        self.pairs = {}
        for b in self.blocks:
            self.pairs.setdefault(b[:2], []).append(b)

    def _tree(self, ids, at):
        node = {'at': at, 'lo': self.lo[ids].min(0), 'hi': self.hi[ids].max(0), 'kids': None}
        if len(ids) > LEAF:
            q = self.mid[ids] - self.mid[ids].mean(0)
            o = np.argsort(q @ np.linalg.eigh(q.T @ q)[1][:, -1], kind='stable'); h = len(ids) // 2
            node['kids'] = self._tree(ids[o[:h]], at), self._tree(ids[o[h:]], at + h)
            ids = np.concatenate([k['ids'] for k in node['kids']])
        node['ids'] = ids
        return node

    def _halves(self, a, i, jobs):
        """The upper half of the block of domain i, always dense: its factorisation needs all of it anyway."""
        if a['kids'] is None:
            jobs.append((i, i, a, a, False))
        else:
            jobs.append((i, i, *a['kids'], False))
            for k in a['kids']: self._halves(k, i, jobs)

    def _split(self, a, b, i, j, jobs):
        gap = np.linalg.norm(np.maximum(0, np.maximum(a['lo'] - b['hi'], b['lo'] - a['hi'])))
        far = gap >= min(np.linalg.norm(t['hi'] - t['lo']) for t in (a, b))
        if far or a['kids'] is None or b['kids'] is None:
            jobs.append((i, j, a, b, far))
        else:
            for p in a['kids']:
                for q in b['kids']:
                    self._split(p, q, i, j, jobs)

    def __matmul__(self, X):
        """Z X for X (N, K) in the order of self.perm."""
        X = X.astype(complex, copy=False); X4 = X.astype(np.complex64); nt = F.nb.get_num_threads()

        def run(part):
            Y = np.zeros_like(X)
            for i, j, la, lb, U, V in part:
                a, b = self.off[i] + la, self.off[j] + lb
                sa = slice(a, a + U.shape[0]); sb = slice(b, b + (U if V is None else V).shape[1])
                Y[sa] += U @ X[sb] if V is None else U @ (V @ X4[sb])
                if a != b:
                    Y[sb] += U.T @ X[sa] if V is None else V.T @ (U.T @ X4[sa])
            return Y
        return sum(_map(run, [self.blocks[t::nt] for t in range(nt)]))

    def domain_product(self, i, j, X):
        """Z[domain i, domain j] X."""
        Y = np.zeros((len(self.dom[i]), X.shape[1]), complex); X = X.astype(complex)
        for _, _, la, lb, U, V in self.pairs[min(i, j), max(i, j)]:
            sa = slice(la, la + U.shape[0]); sb = slice(lb, lb + (U if V is None else V).shape[1])
            if i <= j:
                Y[sa] += U @ X[sb] if V is None else U @ (V @ X[sb])
            if i > j or i == j and la != lb:
                Y[sb] += U.T @ X[sa] if V is None else V.T @ (U.T @ X[sa])
        return Y


# ------------------------------------------------------------------------------------------------ solver
def _span(J, tol, keep=0, scale=None):
    """Orthonormal real basis of the columns of J down to the relative singular value tol; the last `keep` columns are
    represented completely. scale: size that tol refers to (default: every column on its own)."""
    n = np.linalg.norm(J, axis=0); J = J / np.maximum(n if scale is None else scale, 1e-300)
    U, s, _ = np.linalg.svd(np.c_[J.real, J.imag], full_matrices=False)
    B = U[:, s > (s[0] if scale is None else 1.0) * tol]
    if keep:
        P = np.c_[J[:, -keep:].real, J[:, -keep:].imag]; P = P - B @ (B.T @ P)
        P = P[:, np.linalg.norm(P, axis=0) > 1e-10]
        if P.shape[1]: B = np.linalg.qr(np.c_[B, P])[0]
    return B


class CBFM:
    """Preconditioned iterative solution of Z(f) X = rhs. ports: excitations the basis functions are made for."""

    def __init__(self, model, f, ports=None, size=SIZE, tol=ACA_TOL):
        self.e = e = Entries(model, f)
        self.op = op = Operator(e, size, tol); nd = len(op.dom)
        ports = np.asarray(model.excitation() if ports is None else ports).real
        m = model.mesh
        inc = sp.csr_matrix((np.ones(sum(map(len, e.sup))), (np.repeat(np.arange(op.N), [len(s) for s in e.sup]),
                                                               np.concatenate(e.sup))), (op.N, len(m.tris)))
        self.near = (inc @ inc.T).tocsr()                           # functions that share a triangle
        self.ext = [self._collar(d) for d in op.dom]
        self.lu = _map(self._factor, range(nd))
        self.touch = self._neighbours()
        prim = _map(lambda i: self._primary(i, ports), range(nd))
        self.basis = _map(lambda i: self._secondary(i, prim), range(nd))
        self.moff = np.cumsum([0] + [b.shape[1] for b in self.basis])
        R = np.zeros((self.moff[-1],) * 2, np.complex64, order='F'); B = self.basis

        def project(p):
            i, j = p; P = B[i].T @ op.domain_product(i, j, B[j])
            si, sj = slice(*self.moff[i:i + 2]), slice(*self.moff[j:j + 2])
            R[si, sj] = P; R[sj, si] = P.T
        _map(project, sorted(op.pairs))
        self.coarse = sla.lu_factor(R, overwrite_a=True, check_finite=False)

    def _collar(self, d):
        """The functions of a domain followed by OVERLAP rings of functions around them."""
        x = np.zeros(self.op.N); x[d] = 1
        for _ in range(OVERLAP if len(self.op.dom) > 1 else 0):
            x = (self.near @ x > 0) * 1.0
        x[d] = 0
        return np.concatenate([d, np.flatnonzero(x)])

    def _factor(self, i):
        e = self.ext[i]; n = len(self.op.dom[i]); A = np.empty((len(e), len(e)), np.complex64, order='F')
        for _, _, a, b, U, _ in self.op.pairs[i, i]:
            A[a:a + U.shape[0], b:b + U.shape[1]] = U; A[b:b + U.shape[1], a:a + U.shape[0]] = U.T
        if len(e) > n:
            C = self.e.block(e[n:], e); A[n:] = C; A[:n, n:] = C[:, :n].T
        return sla.lu_factor(A, overwrite_a=True, check_finite=False)

    def _local(self, i, B):
        return sla.lu_solve(self.lu[i], B.astype(np.complex64), check_finite=False)

    def _neighbours(self):
        """Domains that touch, or are closer than a tenth of their size."""
        op = self.op; own = np.empty(op.N, int)
        for i, d in enumerate(op.dom): own[d] = i
        g = self.near.tocoo(); t = [set() for _ in op.dom]
        for a, b in set(zip(own[g.row].tolist(), own[g.col].tolist())): t[a].add(b)
        lo = np.array([q['lo'] for q in op.trees]); hi = np.array([q['hi'] for q in op.trees])
        for i in range(len(t)):
            gap = np.linalg.norm(np.maximum(0, np.maximum(lo[i] - hi, lo - hi[i])), axis=1)
            t[i] |= set(np.flatnonzero(gap < 0.1 * np.linalg.norm(hi[i] - lo[i])).tolist())
            t[i].discard(i)
        return [sorted(q) for q in t]

    def _primary(self, i, ports):
        """Currents that plane waves and the domain's own ports induce."""
        e = self.ext[i]; n = len(self.op.dom[i]); T = self._waves(e)
        g = ports[e]; g = g[:, np.any(g != 0, 0)]
        return _span(self._local(i, np.c_[T / np.linalg.norm(T, axis=0).max(), g])[:n].astype(complex), 1e-4, g.shape[1])

    def _waves(self, ids):
        """Reactions of the functions ids on exp(j k r) in the plane, both polarisations, from broadside to beyond the
        wavenumber of the substrate."""
        model = self.e.model; m = model.mesh
        q = np.arange(DIRECTIONS) + .5; ph = q * np.pi * (3 - np.sqrt(5))
        kr = 1.3 * 2 * np.pi * self.e.f / C0 * np.sqrt(model._er_comp * q / DIRECTIONS)
        kt = np.stack([kr * np.cos(ph), kr * np.sin(ph)])
        B = np.zeros((len(ids), 2 * DIRECTIONS), complex); c0 = self.op.mid[ids, :2].mean(0)
        for t, loc, s in ((m.tp, m.ip, 1.0), (m.tm, m.im, -1.0)):
            on = np.flatnonzero(t[ids] >= 0); e = ids[on]; P = model.P[t[e]]; v = P[np.arange(len(e)), loc[e]]
            for k in range(7):
                r = F.Q7[k] @ P; f = (r - v) * (s * F.W7[k] * m.elen[e] / 2)[:, None]; w = np.exp(1j * ((r - c0) @ kt))
                B[on] += np.hstack([f[:, :1] * w, f[:, 1:] * w])
        return B

    def _secondary(self, i, prim):
        """The basis functions of domain i: its primary currents and those that the primary currents of the
        neighbouring domains induce. The collar carries its own share of a neighbour's current, so only the part of
        the neighbour outside the collar is a source."""
        op = self.op; e = self.ext[i]; n = len(op.dom[i]); J = []
        for j in self.touch[i]:
            out = ~np.isin(op.dom[j], e[n:]); G = op.domain_product(i, j, prim[j] * out[:, None])
            if len(e) > n and out.any():
                G = np.r_[G, self.e.block(e[n:], op.dom[j][out]) @ prim[j][out].astype(np.complex64)]
            elif len(e) > n:
                G = np.r_[G, np.zeros((len(e) - n, G.shape[1]))]
            J.append(self._local(i, G)[:n])
        if not J:
            return prim[i]
        J = np.hstack(J).astype(complex); scale = np.linalg.norm(J, axis=0).max()
        for _ in range(2):
            J = J - prim[i] @ (prim[i].T @ J)
        return np.linalg.qr(np.c_[prim[i], _span(J, 1e-3, scale=scale)])[0]

    def _coarse(self, r):
        nd = range(len(self.op.dom)); at = self.op.off
        c = np.concatenate(_map(lambda i: self.basis[i].T @ r[at[i]:at[i + 1]], nd))
        c = sla.lu_solve(self.coarse, c.astype(np.complex64), check_finite=False).astype(complex)
        return np.concatenate(_map(lambda i: self.basis[i] @ c[self.moff[i]:self.moff[i + 1]], nd))

    def _precondition(self, r):
        """Coarse solution, local solutions of what it leaves (domain plus collar, only the domain is kept), coarse
        solution again."""
        op = self.op; x = self._coarse(r); q = r - op @ x
        x = x + np.concatenate(_map(lambda i: self._local(i, q[op.inv[self.ext[i]]])[:len(op.dom[i])], range(len(op.dom))))
        return x + self._coarse(r - op @ x)

    def solve(self, rhs, tol=1e-6, x0=None, maxiter=60):
        """X (N, K) with a relative residual below tol for every column. Sets iterations and residual."""
        rhs = np.asarray(rhs, complex); X = np.empty_like(rhs); p = self.op.perm; self.iterations = 0; self.residual = 0.0
        for a in range(0, rhs.shape[1], RHS):
            s = slice(a, a + RHS)
            Y, it, res = self._fgmres(rhs[p, s], None if x0 is None else x0[p, s], tol, maxiter)
            X[p, s] = Y; self.iterations = max(self.iterations, it); self.residual = max(self.residual, float(res.max()))
        return X

    def _fgmres(self, B, X, tol, maxiter):
        """Flexible GMRES, every column with a Krylov space of its own, all of them advanced together."""
        nb_ = np.linalg.norm(B, axis=0); K = B.shape[1]; X = self._coarse(B) if X is None else X.copy(); it = 0
        for cycle in range(3):                                      # restarts also renew the true residual
            r = B - self.op @ X; beta = np.linalg.norm(r, axis=0); res = beta / nb_
            on = np.flatnonzero(res > tol)
            if not len(on) or it >= maxiter: break
            r, beta = r[:, on], beta[on]; k = len(on)
            V, W = [(r / beta).astype(np.complex64)], []; H = np.zeros((k, maxiter + 1, maxiter), complex)
            for m in range(maxiter - it):
                W.append(self._precondition(V[m]).astype(np.complex64)); q = self.op @ W[m]
                for _ in range(2):
                    for i in range(m + 1):
                        h = np.einsum('ij,ij->j', V[i].conj(), q); H[:, i, m] += h; q -= h * V[i]
                H[:, m + 1, m] = np.linalg.norm(q, axis=0)
                y = [np.linalg.lstsq(H[c, :m + 2, :m + 1], beta[c] * np.eye(m + 2)[0], rcond=None)[0] for c in range(k)]
                left = [np.linalg.norm(beta[c] * np.eye(m + 2)[0] - H[c, :m + 2, :m + 1] @ y[c]) for c in range(k)]
                if np.all(np.array(left) <= 0.7 * tol * nb_[on]): break
                V.append((q / np.maximum(H[:, m + 1, m].real, 1e-300)).astype(np.complex64))
            it += len(W); y = np.array(y)
            for i, w in enumerate(W): X[:, on] += y[:, i] * w
        else:
            res = np.linalg.norm(B - self.op @ X, axis=0) / nb_
        return X, it, res


# ------------------------------------------------------------------------------------------------ frequency sweep
class Rational:
    """Rational interpolation of the currents X_j at the frequencies z_j (minimal rational interpolation):

        X(z) = sum_j q_j X_j / (z - z_j) / D(z),  D(z) = sum_j q_j / (z - z_j),

    with the unit vector q that makes |sum_j q_j X_j| smallest. All ports share the denominator. For a matrix that is
    linear in z the residual of X(z) is proportional to 1 / |D(z)|, so the next full solution belongs where |D| is
    smallest. Like a reduced basis it needs about one solution per resonance, but no matrix at other frequencies."""

    def __init__(self, z, X):
        self.z = np.asarray(z, float)
        A = np.stack([x.ravel() for x in X], 1); self.q = np.linalg.svd(np.linalg.qr(A, mode='r'))[2][-1].conj()

    def weights(self, z):
        """Weight of every X_j at z, and |D(z)| (infinite at a z_j)."""
        d = z - self.z
        if np.any(d == 0):
            return (d == 0) * 1.0, np.inf
        w = self.q / d; D = w.sum()
        return w / D, abs(D)


def _lag(x, nodes):
    c = np.ones(len(nodes))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j: c[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
    return c


class _Reduced:
    """Galerkin model on the basis Q (N, m) of w Z X = w V, with w Z interpolated from nodes: B[l] = (w Z)_l Q."""
    def __init__(self, Q, B, V):
        n = range(len(B))
        self.A = np.array([Q.conj().T @ B[l] for l in n])                       # (n, m, m)
        self.Gm = np.array([[B[l].conj().T @ B[k] for k in n] for l in n])      # (n, n, m, m)
        self.H = np.array([B[l].conj().T @ V for l in n])                       # (n, m, P)
        self.QV = Q.conj().T @ V; self.vv = np.linalg.norm(V, axis=0) ** 2

    def solve(self, C, om):
        """Coefficients (ngrid, m, P) at the frequencies om with the interpolation weights C (ngrid, n), and the
        relative residual of the worst port at each."""
        Y = np.linalg.solve(np.einsum('gl,lij->gij', C, self.A), om[:, None, None] * self.QV[None])
        Gr = np.einsum('gl,gk,lkij->gij', C.conj(), C, self.Gm)
        Hr = np.einsum('gl,lip->gip', C.conj(), self.H)
        quad = np.einsum('gip,gij,gjp->gp', Y.conj(), Gr, Y).real
        cross = np.einsum('gip,gip->gp', Y.conj(), Hr).real * om[:, None]
        res = np.sqrt(np.maximum(quad - 2 * cross + om[:, None] ** 2 * self.vv[None], 0)) / (om[:, None] * np.sqrt(self.vv)[None])
        return Y, res.max(1)


def _reduced_waves(model, grid, Q, Y, z0):
    """S and line impedances at the frequencies grid from the reduced solutions Q Y[i]."""
    from .bands import line_waves
    from .solver import renorm
    o = np.argsort(grid, kind='stable'); back = np.argsort(o, kind='stable')
    S, gams, _ = line_waves(model, grid[o], [(x, np.einsum('ik,fkp->fip', M @ Q, Y[o])) for x, M in model.samp])
    S = S[back]; ZC = np.array([model.port_zc(f, g) for f, g in zip(grid, gams[back])])
    return (S if z0 is None else np.array([renorm(s, z, z0) for s, z in zip(S, ZC)])), ZC


START = 0.02               # agreement of S at which the first step of the sweep has enough solutions


def cbfm_sweep(model, fmin, fmax, grid, tol=1e-4, kmax=40, log=None, z0=50.0, at=()):
    """S at the frequencies grid (inside fmin..fmax) from few compressed solutions; arguments and return values as in
    solver.rb_sweep."""
    grid = np.asarray(grid, float); f, back = np.unique(np.r_[grid, np.asarray(at, float)], return_inverse=True)
    _, S, snaps, tm, err = _sweep(model, fmin, fmax, f, tol, kmax, log, z0, set(at)); out = back[:len(grid)]
    tm['zc'] = tm['zc'][out]; X = tm.pop('X')
    if len(at): tm['X'] = np.array([X[q] for q in np.asarray(at, float)])
    return grid, S[out], snaps, tm, err[out]


def _sweep(model, fmin, fmax, grid, tol, kmax, log, z0, at):
    """cbfm_sweep for increasing frequencies; the currents at the frequencies at are in timings['X'] by frequency.

    First solutions are added where the rational interpolation of the ones before is expected to be worst, until it
    predicts the next one. They then span a reduced basis as in rb_sweep: w Z is interpolated from compressed matrices
    at Chebyshev nodes, the residual on the whole grid decides about further solutions and the number of nodes. The
    projection is much less sensitive to the error of the iterative solutions than the interpolation. The matrices at
    the nodes are built one after the other and kept only when there is plenty of memory."""
    import time
    from .solver import _free_memory
    tol = max(tol, 1e-4)                                            # the matrices themselves are good to about 1e-6
    n = len(grid); V = model.excitation(); N, P = V.shape; om = 2 * np.pi * grid
    tm = {'fill': 0.0, 'lu': 0.0, 'proj': 0.0, 'greedy': 0.0, 'waves': 0.0, 'iterations': [], 'refine_res': [], 'interp_check': []}
    to_x = lambda f: (2 * f - fmin - fmax) / max(fmax - fmin, 1e-300); to_f = lambda x: (fmin + fmax + (fmax - fmin) * x) / 2
    key = lambda x: round(float(x), 9)
    x = to_x(grid); fs = []; X = []; Q = np.zeros((N, 0), complex); ops = {}; prod = {}

    def keep(k, op):
        if k not in ops and op.bytes * (6 - len(ops)) < 0.4 * _free_memory(): ops[k] = op

    def solution(f, x0=None):
        nonlocal Q
        t = time.time(); c = CBFM(model, f); tm['fill'] += time.time() - t
        t = time.time(); Xi = c.solve(V, x0=x0); tm['lu'] += time.time() - t
        tm['iterations'].append(c.iterations); tm['refine_res'].append(c.residual); tm['matrix_bytes'] = c.op.bytes
        if len(fs) < 3: keep(key(to_x(f)), c.op)                    # the ends and the middle: nodes of the interpolation
        fs.append(f); Y = Xi
        for _ in range(2): Y = Y - Q @ (Q.conj().T @ Y)
        Q = np.hstack([Q, np.linalg.qr(Y)[0]])
        return Xi

    def products(k):
        """w Z Q at the node k; only for the part of the basis that it has not seen yet."""
        B = prod.get(k, Q[:, :0]); new = Q[:, B.shape[1]:]
        if new.shape[1]:
            t = time.time(); op = ops.get(k) or Operator(Entries(model, to_f(k))); tm['fill'] += time.time() - t
            keep(k, op)
            t = time.time(); Y = np.empty_like(new); Y[op.perm] = op @ new[op.perm]
            prod[k] = np.hstack([B, 2 * np.pi * to_f(k) * Y]); tm['proj'] += time.time() - t
        return prod[k]

    data = lambda Xi: [(s, M @ Xi) for s, M in model.samp]
    todo = [fmin, fmax, to_f(0.0)] if fmax > fmin else [fmin]
    while todo:
        f = todo.pop(0); w = Rational(fs, X).weights(f)[0] if len(fs) > 2 else None
        guess = None if w is None else sum(a * b for a, b in zip(w, X))
        X.append(solution(f, guess)); e = np.inf
        if guess is not None:
            e = float(abs(model.waves(None, data=data(guess))[0] - model.waves(None, data=data(X[-1]))[0]).max())
        if log: log(f"k={len(fs)} at {f / 1e9:.4f} GHz: {tm['iterations'][-1]} iterations, interpolation error of S {e:.1e}")
        if not todo and len(fs) > 2 and e > START and len(fs) < min(kmax, n + 3):
            r = Rational(fs, X); todo = [grid[int(np.argmin([r.weights(q)[1] for q in grid]))]]
            if todo[0] in fs: todo = []
    X = []
    nnodes = 3 if fmax > fmin else 1; known = []
    while True:
        fine = tol if nnodes >= 17 else 0.1 * tol
        xn = np.cos(np.pi * np.arange(nnodes) / (nnodes - 1)) if nnodes > 1 else np.zeros(1)
        C = np.array([_lag(q, xn) for q in x])
        # the interpolation of w Z is checked at two nodes of the next level, before the residual asks for more
        # solutions, and more strictly than in rb_sweep: here the solutions are those of the exact matrix, not of the
        # interpolated one, and the residual near a resonance shows the difference
        nxt = np.cos(np.pi * (2 * np.arange(nnodes - 1) + 1) / (2 * (nnodes - 1))) if nnodes > 1 else []
        while True:
            red = _Reduced(Q, [products(key(q)) for q in xn], V)
            t = time.time(); Y, err = red.solve(C, om); err[np.isin(grid, known)] = 0; tm['greedy'] += time.time() - t
            i = int(err.argmax()); rc = 0.0
            for q in (sorted({float(nxt[np.argmin(abs(nxt - z))]) for z in (-0.5, 0.5)}) if nnodes > 1 else []):
                c = _lag(q, xn); w = 2 * np.pi * to_f(q); y = np.linalg.solve(np.einsum('l,lij->ij', c, red.A), w * red.QV)
                D = products(key(q)) - sum(a * products(key(b)) for a, b in zip(c, xn))
                rc = max(rc, float((np.linalg.norm(D @ y, axis=0) / (w * np.sqrt(red.vv))).max()))
            if log: log(f'k={len(fs)} m={Q.shape[1]}, {nnodes} nodes: interpolation {rc:.1e}, maxres={err[i]:.2e} at {grid[i] / 1e9:.4f} GHz')
            if rc > fine or err[i] < tol or len(fs) >= kmax: break
            known.append(grid[i]); solution(grid[i], Q @ Y[i])
        tm['interp_check'].append((nnodes, rc))
        if rc <= fine: break
        if nnodes >= 17:                                             # too wide for one interpolant: both halves
            ops.clear(); prod.clear(); fm = (fmin + fmax) / 2
            parts = [_sweep(model, a, b, g, tol, kmax, log, z0, at)
                     for a, b, g in ((fmin, fm, grid[grid <= fm]), (fm, fmax, grid[grid > fm])) if len(g)]
            for q in parts:
                for k, v in q[3].items():
                    if isinstance(v, (float, list)): tm[k] = tm[k] + v
            tm.update(zc=np.concatenate([q[3]['zc'] for q in parts]), X={k: x for q in parts for k, x in q[3]['X'].items()},
                      gpu=False, N=N, method='cbfm', split=True,
                      n_lu=len(fs) + sum(q[3]['n_lu'] for q in parts))
            return grid, np.concatenate([q[1] for q in parts]), np.concatenate([q[2] for q in parts]), tm, \
                np.concatenate([q[4] for q in parts])
        nnodes = 2 * nnodes - 1
    t = time.time(); S, tm['zc'] = _reduced_waves(model, grid, Q, Y, z0); tm['waves'] += time.time() - t
    tm.update(gpu=False, N=N, n_lu=len(fs), method='cbfm', X={f: Q @ y for f, y in zip(grid, Y) if f in at})
    return grid, S, np.array(fs), tm, err
