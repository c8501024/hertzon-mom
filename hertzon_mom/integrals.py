"""MPIE/RWG matrix fill (numba) for planar metal on a grounded slab."""
import numpy as np
import numba as nb

_a, _b = 0.0597158717, 0.4701420641
_c, _d = 0.7974269853, 0.1012865073
Q7 = np.array([[1 / 3, 1 / 3, 1 / 3], [_a, _b, _b], [_b, _a, _b], [_b, _b, _a], [_c, _d, _d], [_d, _c, _d], [_d, _d, _c]])
W7 = np.array([0.225] + [0.1323941527] * 3 + [0.1259391805] * 3)
Q3 = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
W3 = np.array([1 / 3] * 3)


@nb.njit(cache=True, fastmath=False)
def tri_pot(P, x0, y0, d):
    """I0 = int_T 1/R dS, (Ix, Iy) = int_T (rho'-rho0)/R dS for observer (x0,y0) at height d. P (3,2) CCW."""
    I0 = 0.0; Ix = 0.0; Iy = 0.0; ad = abs(d)
    for i in range(3):
        ax = P[i, 0]; ay = P[i, 1]; bx = P[(i + 1) % 3, 0]; by = P[(i + 1) % 3, 1]
        L = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
        lx = (bx - ax) / L; ly = (by - ay) / L
        ux = ly; uy = -lx
        lp = (bx - x0) * lx + (by - y0) * ly
        lm = (ax - x0) * lx + (ay - y0) * ly
        t0 = (ax - x0) * ux + (ay - y0) * uy
        R02 = t0 * t0 + d * d
        Rp = np.sqrt(lp * lp + R02); Rm = np.sqrt(lm * lm + R02)
        if R02 < 1e-30 * (L * L):
            f2 = 0.0
        elif lm >= 0 or lp >= 0:
            if lm < 0 and lp >= 0:
                f2 = np.log((Rp + lp) / (Rm + lm)) if (Rm + lm) > 1e-300 else 0.0
            else:
                f2 = np.log((Rp + lp) / (Rm + lm))
        else:
            f2 = np.log((Rm - lm) / (Rp - lp))
        beta = 0.0
        if ad > 0:
            beta = np.arctan(t0 * lp / (R02 + ad * Rp)) - np.arctan(t0 * lm / (R02 + ad * Rm))
        I0 += t0 * f2 - ad * beta
        v = 0.5 * (R02 * f2 + lp * Rp - lm * Rm)
        Ix += ux * v; Iy += uy * v
    return I0, Ix, Iy


def gram(mesh):
    """G_mn = int f_m . f_n dS (for surface impedance), sparse."""
    from scipy.sparse import csr_matrix
    P = mesh.nodes[mesh.tris]; rows, cols, vals = [], [], []
    r = np.einsum('kv,tvd->ktd', Q7, P)                                  # (7, Nt, 2)
    e = np.maximum(mesh.tedge, 0); c = mesh.tsign * mesh.elen[e] / (2 * mesh.area[:, None])
    for i in range(3):
        for j in range(3):
            ok = (mesh.tedge[:, i] >= 0) & (mesh.tedge[:, j] >= 0)
            v = np.einsum('k,ktd,ktd->t', W7, r - P[:, i], r - P[:, j]) * mesh.area * c[:, i] * c[:, j]
            rows.append(e[ok, i]); cols.append(e[ok, j]); vals.append(v[ok])
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(mesh.Ne, mesh.Ne))


@nb.njit(parallel=True, cache=True)
def near_qs(P, area, cent, diam, q7, w7, lay, pid, a_n, a_d, a_c, q_n, q_d, q_c, near_fac, ptr, qidx):
    """Frequency-independent quasi-static near-pair integrals (analytic inner, 7-pt outer). CSR by obs triangle.

    lay (Nt,) metal layer of each triangle, pid[la, lb] the layer-pair index into the image lists of the vector
    potential a_d/a_c (npair, MA, a_n[pair] valid) and of the scalar potential q_d/q_c (npair, M, q_n[pair] valid).
    Images far from the source triangle (distance > 2 diameters) use a 7-point rule, beyond 8 diameters the centroid.
    """
    Nt = P.shape[0]; npairs = qidx.shape[0]
    PAo = np.zeros((npairs, 3, 3), np.complex128); PQo = np.zeros(npairs, np.complex128)
    for p in nb.prange(Nt):
        for c in range(ptr[p], ptr[p + 1]):
            q = qidx[c]; pr = pid[lay[p], lay[q]]
            for k in range(7):
                x0 = q7[k, 0] * P[p, 0, 0] + q7[k, 1] * P[p, 1, 0] + q7[k, 2] * P[p, 2, 0]
                y0 = q7[k, 0] * P[p, 0, 1] + q7[k, 1] * P[p, 1, 1] + q7[k, 2] * P[p, 2, 1]
                I0A = 0.0 + 0.0j; IxA = 0.0 + 0.0j; IyA = 0.0 + 0.0j; I0q = 0.0 + 0.0j
                for m in range(a_n[pr]):
                    dm = a_d[pr, m]; cm = a_c[pr, m]
                    if m >= 2 and dm > 2.0 * diam[q]:            # direct term and first image always analytic
                        # smooth kernel: I0 = int 1/R, Ix/Iy = int x'/R, y'/R by quadrature
                        s0 = 0.0; sx = 0.0; sy = 0.0
                        for kk in range(7):
                            xs = q7[kk, 0] * P[q, 0, 0] + q7[kk, 1] * P[q, 1, 0] + q7[kk, 2] * P[q, 2, 0]
                            ys = q7[kk, 0] * P[q, 0, 1] + q7[kk, 1] * P[q, 1, 1] + q7[kk, 2] * P[q, 2, 1]
                            g = w7[kk] / np.sqrt((x0 - xs) ** 2 + (y0 - ys) ** 2 + dm * dm)
                            s0 += g; sx += g * xs; sy += g * ys
                        I0A += cm * area[q] * s0; IxA += cm * area[q] * sx; IyA += cm * area[q] * sy
                    else:
                        I0, Ix, Iy = tri_pot(P[q], x0, y0, dm)
                        I0A += cm * I0; IxA += cm * (Ix + x0 * I0); IyA += cm * (Iy + y0 * I0)
                # distant images: the 1/R kernel is smooth over the source triangle -> 6-point rule
                for m in range(q_n[pr]):
                    dm = q_d[pr, m]; cm = q_c[pr, m]
                    if dm > 2.0 * diam[q]:
                        dx = x0 - cent[q, 0]; dy = y0 - cent[q, 1]
                        if dm > 8.0 * diam[q]:
                            I0q += cm * area[q] / np.sqrt(dx * dx + dy * dy + dm * dm)
                        else:
                            acc = 0.0
                            for kk in range(7):
                                xs = q7[kk, 0] * P[q, 0, 0] + q7[kk, 1] * P[q, 1, 0] + q7[kk, 2] * P[q, 2, 0]
                                ys = q7[kk, 0] * P[q, 0, 1] + q7[kk, 1] * P[q, 1, 1] + q7[kk, 2] * P[q, 2, 1]
                                acc += w7[kk] / np.sqrt((x0 - xs) ** 2 + (y0 - ys) ** 2 + dm * dm)
                            I0q += cm * area[q] * acc
                    else:
                        I0, Ix, Iy = tri_pot(P[q], x0, y0, dm)
                        I0q += cm * I0
                wk = w7[k] * area[p]
                PQo[c] += wk * I0q
                for i in range(3):
                    ax = x0 - P[p, i, 0]; ay = y0 - P[p, i, 1]
                    for j in range(3):
                        PAo[c, i, j] += wk * (ax * (IxA - P[q, j, 0] * I0A) + ay * (IyA - P[q, j, 1] * I0A))
    return PAo, PQo


def symmetric_near(ptr, qidx, PA, PQ):
    """Average of the near integrals of (p, q) and (q, p): the outer integral is a quadrature, the inner one exact, so
    the two differ by the quadrature error; the average makes the Galerkin matrix exactly symmetric."""
    from scipy.sparse import csr_matrix
    n = len(ptr) - 1
    T = csr_matrix((np.arange(len(qidx)), qidx, ptr), shape=(n, n)).T.tocsr(); T.sort_indices()
    if not (np.array_equal(T.indptr, ptr) and np.array_equal(T.indices, qidx)):
        raise ValueError('near pairs are not symmetric')
    k = T.data
    return 0.5 * (PA + PA[k].transpose(0, 2, 1)), 0.5 * (PQ + PQ[k])


def color_triangles(tedge, Ne, threads):
    """Triangles in groups without a common edge, so the triangles of a group fill different matrix rows and can run
    in parallel. Returns (order, start of every group); a group is dealt out over the threads like cards, because the
    work of triangle p (pairs q >= p) falls with p."""
    Nt = len(tedge); color = np.zeros(Nt, np.int64); used = [0] * Ne
    for t in range(Nt):
        es = [e for e in tedge[t].tolist() if e >= 0]
        mask = 0
        for e in es: mask |= used[e]
        c = 0
        while mask >> c & 1: c += 1
        color[t] = c
        for e in es: used[e] |= 1 << c
    order, start = [], [0]
    for c in range(color.max() + 1):
        g = np.where(color == c)[0]
        order += [g[k::threads] for k in range(threads)]; start.append(start[-1] + len(g))
    return np.concatenate(order).astype(np.int64), np.array(start, np.int64)


@nb.njit(cache=True)
def _lookup(tab, grid, ntab, r2, zero, g):
    """g[0] (vector) and g[1] (scalar potential) at every frequency at the distance sqrt(r2): tab (ntab, nf, 2), linear
    between the distances of greens.table_grid. grid: log of the first distance, logarithmic step, number of
    logarithmic distances, the last of them, even step beyond it."""
    lr0, dlr, nlog, rs, dr = grid
    if r2 > rs * rs and nlog < ntab:
        x = nlog - 1 + (np.sqrt(r2) - rs) / dr
    else:
        x = (0.5 * np.log(r2) - lr0) / dlr if r2 > 0 else -1.0
    if x <= 0:
        for f in range(g.shape[1]):
            g[0, f] = zero[f, 0]; g[1, f] = zero[f, 1]
        return
    i = min(int(x), ntab - 2); b = x - i; a = 1 - b
    for f in range(g.shape[1]):
        g[0, f] = a * tab[i, f, 0] + b * tab[i + 1, f, 0]
        g[1, f] = a * tab[i, f, 1] + b * tab[i + 1, f, 1]


@nb.njit(parallel=True, cache=True)
def fill_many(P, area, cent, diam, tedge, tsign, elen, Ne, q7, w7, q3, w3, ptr, qidx, PAn, PQn, lay, pid,
              grid, rem, rem0, tot, cA, cq, far_fac, order, start):
    """Z at nf frequencies in one pass over the triangle pairs p <= q (nf, Ne, Ne), exactly symmetric.

    The geometry of a pair (distances, table positions, test and basis functions) is the same at every frequency, so
    it is evaluated once. rem, tot: remainder and total Green's functions (npair, ntab, nf, 2), [.., 0] vector and
    [.., 1] scalar potential; rem0 (npair, nf, 2): the remainder at rho = 0; cA, cq (nf,): j w / 4 and 1 / (j w)."""
    nf = len(cA); ntab = tot.shape[1]
    Z = np.empty((nf, Ne, Ne), np.complex128)
    for m in nb.prange(Ne):
        Z[:, m, :] = 0
    none = np.zeros((nf, 2), np.complex128)
    for col in range(len(start) - 1):
        for kp in nb.prange(start[col], start[col + 1]):
            p = order[kp]
            rp7 = np.zeros((7, 2)); rp3 = np.zeros((3, 2)); rq7 = np.zeros((7, 2)); rq3 = np.zeros((3, 2))
            for k in range(7):
                for d in range(2):
                    rp7[k, d] = q7[k, 0] * P[p, 0, d] + q7[k, 1] * P[p, 1, d] + q7[k, 2] * P[p, 2, d]
            for k in range(3):
                for d in range(2):
                    rp3[k, d] = q3[k, 0] * P[p, 0, d] + q3[k, 1] * P[p, 1, d] + q3[k, 2] * P[p, 2, d]
            PA = np.zeros((3, 3, nf), np.complex128); PQ = np.zeros(nf, np.complex128); g = np.zeros((2, nf), np.complex128)
            c = ptr[p]
            while c < ptr[p + 1] and qidx[c] < p:
                c += 1
            for q in range(p, P.shape[0]):
                pr = pid[lay[p], lay[q]]
                if c < ptr[p + 1] and qidx[c] == q:
                    for i in range(3):
                        for j in range(3):
                            PA[i, j, :] = PAn[c, i, j]
                    PQ[:] = PQn[c]
                    c += 1
                    for l in range(7):
                        for d in range(2):
                            rq7[l, d] = q7[l, 0] * P[q, 0, d] + q7[l, 1] * P[q, 1, d] + q7[l, 2] * P[q, 2, d]
                    n1 = 7; n2 = 7; pp = rp7; pq = rq7; wq = w7; tab = rem[pr]; zero = rem0[pr]
                else:
                    dx = cent[p, 0] - cent[q, 0]; dy = cent[p, 1] - cent[q, 1]; dc = dx * dx + dy * dy
                    s = far_fac * max(diam[p], diam[q])
                    if dc > s * s:
                        # centroid rule: one distance for the whole pair
                        _lookup(tot[pr], grid, ntab, dc, none, g)
                        for i in range(3):
                            mm = tedge[p, i]
                            if mm < 0:
                                continue
                            ax = cent[p, 0] - P[p, i, 0]; ay = cent[p, 1] - P[p, i, 1]; fm = tsign[p, i] * elen[mm]
                            for j in range(3):
                                nn = tedge[q, j]
                                if nn < 0:
                                    continue
                                fac = fm * tsign[q, j] * elen[nn]
                                ab = fac * (ax * (cent[q, 0] - P[q, j, 0]) + ay * (cent[q, 1] - P[q, j, 1]))
                                for f in range(nf):
                                    Z[f, mm, nn] += cA[f] * g[0, f] * ab + cq[f] * g[1, f] * fac
                        continue
                    PA[:] = 0; PQ[:] = 0
                    for l in range(3):
                        for d in range(2):
                            rq3[l, d] = q3[l, 0] * P[q, 0, d] + q3[l, 1] * P[q, 1, d] + q3[l, 2] * P[q, 2, d]
                    n1 = 3; n2 = 3; pp = rp3; pq = rq3; wq = w3; tab = tot[pr]; zero = none
                for k in range(n1):
                    for l in range(n2):
                        dx = pp[k, 0] - pq[l, 0]; dy = pp[k, 1] - pq[l, 1]
                        _lookup(tab, grid, ntab, dx * dx + dy * dy, zero, g)
                        ww = wq[k] * wq[l] * area[p] * area[q]
                        for f in range(nf):
                            PQ[f] += ww * g[1, f]
                        for i in range(3):
                            ax = pp[k, 0] - P[p, i, 0]; ay = pp[k, 1] - P[p, i, 1]
                            for j in range(3):
                                ab = ww * (ax * (pq[l, 0] - P[q, j, 0]) + ay * (pq[l, 1] - P[q, j, 1]))
                                for f in range(nf):
                                    PA[i, j, f] += ab * g[0, f]
                h = (0.5 if p == q else 1.0) / (area[p] * area[q])            # Z = T + T^T below
                for i in range(3):
                    mm = tedge[p, i]
                    if mm < 0:
                        continue
                    for j in range(3):
                        nn = tedge[q, j]
                        if nn < 0:
                            continue
                        fac = h * tsign[p, i] * tsign[q, j] * elen[mm] * elen[nn]
                        for f in range(nf):
                            Z[f, mm, nn] += fac * (cA[f] * PA[i, j, f] + cq[f] * PQ[f])
    # Z = T + T^T in place, by blocks (every block pair touches its own entries)
    B = 64; nb_ = (Ne + B - 1) // B
    for ib in nb.prange(nb_):
        i0 = ib * B; i1 = min(i0 + B, Ne)
        for f in range(nf):
            for j0 in range(i0, Ne, B):
                for i in range(i0, i1):
                    for j in range(max(i, j0), min(j0 + B, Ne)):
                        v = Z[f, i, j] + Z[f, j, i]
                        Z[f, i, j] = v; Z[f, j, i] = v
    return Z


@nb.njit(cache=True, error_model='numpy')
def _between(tab, grid, ntab, r2, zero, g):
    """As _lookup for tables of real numbers (ntab, 2, m): g (2, m)."""
    lr0, dlr, nlog, rs, dr = grid
    if r2 > rs * rs and nlog < ntab:
        x = nlog - 1 + (np.sqrt(r2) - rs) / dr
    else:
        x = (0.5 * np.log(r2) - lr0) / dlr if r2 > 0 else -1.0
    if x <= 0:
        for d in range(2):
            for f in range(g.shape[1]): g[d, f] = zero[d, f]
        return
    i = min(int(x), ntab - 2); b = x - i; a = 1 - b
    for d in range(2):
        for f in range(g.shape[1]): g[d, f] = a * tab[i, d, f] + b * tab[i + 1, d, f]


@nb.njit(parallel=True, cache=True, error_model='numpy')
def fill_series(Z0, Z1, P, area, cent, diam, tedge, slen, q7, w7, q3, w3, ptr, qidx, PAn, PQn, lay, pid, grid, rem, rem0,
                tot, near_A, near_q, far_fac, order, start):
    """The sums of fill_many for tables that already hold the wanted combinations of frequencies, in real numbers.

    rem, tot (npair, ntab, 2, m) and rem0 (npair, 2, m): [.., 0, :] vector and [.., 1, :] scalar potential, m numbers:
    the real and the imaginary part of the first combination, the real parts of the others, their imaginary parts.
    near_A, near_q (m, 2): factors of the real and imaginary part of the static near integrals PAn, PQn in them.
    Results: Z0 (Ne, Ne, 2) in double and Z1 (Ne, Ne, m - 2) in single precision; slen: sign times length of the edges."""
    Ne = Z0.shape[0]; ntab = tot.shape[1]; m = tot.shape[3]
    for i in nb.prange(Ne):
        Z0[i] = 0; Z1[i] = 0
    none = np.zeros((2, m))
    for col in range(len(start) - 1):
        for kp in nb.prange(start[col], start[col + 1]):
            p = order[kp]; g = np.empty((2, m)); M = np.empty((6, m)); PQ = np.empty(m); v = np.empty(m)
            rp7 = np.empty((7, 2)); rp3 = np.empty((3, 2)); rq = np.empty((7, 2)); u = np.empty((3, 2))
            cx = cent[p, 0]; cy = cent[p, 1]
            for d in range(2):                                      # points relative to the centroid of p
                for k in range(7):
                    rp7[k, d] = q7[k, 0] * P[p, 0, d] + q7[k, 1] * P[p, 1, d] + q7[k, 2] * P[p, 2, d] - cent[p, d]
                for k in range(3):
                    rp3[k, d] = q3[k, 0] * P[p, 0, d] + q3[k, 1] * P[p, 1, d] + q3[k, 2] * P[p, 2, d] - cent[p, d]
                    u[k, d] = P[p, k, d] - cent[p, d]
            c = ptr[p]
            while c < ptr[p + 1] and qidx[c] < p:
                c += 1
            for q in range(p, P.shape[0]):
                pr = pid[lay[p], lay[q]]; near = c < ptr[p + 1] and qidx[c] == q
                dx = cent[q, 0] - cx; dy = cent[q, 1] - cy; dc = dx * dx + dy * dy; s = far_fac * max(diam[p], diam[q])
                if not near and dc > s * s:                         # centroid rule: one distance for the whole pair
                    _between(tot[pr], grid, ntab, dc, none, g)
                    for i in range(3):
                        mm = tedge[p, i]
                        if mm < 0: continue
                        for j in range(3):
                            nn = tedge[q, j]
                            if nn < 0: continue
                            fac = slen[p, i] * slen[q, j]
                            ab = -fac * (u[i, 0] * (cent[q, 0] - P[q, j, 0]) + u[i, 1] * (cent[q, 1] - P[q, j, 1]))
                            Z0[mm, nn, 0] += g[0, 0] * ab + g[1, 0] * fac; Z0[mm, nn, 1] += g[0, 1] * ab + g[1, 1] * fac
                            for f in range(m - 2): Z1[mm, nn, f] += g[0, f + 2] * ab + g[1, f + 2] * fac
                    continue
                n = 7 if near else 3; rp = rp7 if near else rp3; w = w7 if near else w3; qr = q7 if near else q3
                tab = rem[pr] if near else tot[pr]; zero = rem0[pr] if near else none
                for l in range(n):
                    rq[l, 0] = qr[l, 0] * P[q, 0, 0] + qr[l, 1] * P[q, 1, 0] + qr[l, 2] * P[q, 2, 0] - cx
                    rq[l, 1] = qr[l, 0] * P[q, 0, 1] + qr[l, 1] * P[q, 1, 1] + qr[l, 2] * P[q, 2, 1] - cy
                M[:] = 0; PQ[:] = 0
                for k in range(n):
                    for l in range(n):
                        ax = rp[k, 0] - rq[l, 0]; ay = rp[k, 1] - rq[l, 1]
                        _between(tab, grid, ntab, ax * ax + ay * ay, zero, g)
                        ww = w[k] * w[l]; dot = ww * (rp[k, 0] * rq[l, 0] + rp[k, 1] * rq[l, 1])
                        ax = ww * rp[k, 0]; ay = ww * rp[k, 1]; bx = ww * rq[l, 0]; by = ww * rq[l, 1]
                        for f in range(m):
                            z = g[0, f]
                            M[0, f] += ww * z; M[1, f] += ax * z; M[2, f] += ay * z; M[3, f] += bx * z; M[4, f] += by * z
                            M[5, f] += dot * z; PQ[f] += ww * g[1, f]
                h = 0.5 if p == q else 1.0; a = 1 / (area[p] * area[q])                 # Z = T + T^T below
                if near:
                    for f in range(m): PQ[f] += a * (near_q[f, 0] * PQn[c].real + near_q[f, 1] * PQn[c].imag)
                for i in range(3):
                    mm = tedge[p, i]
                    if mm < 0: continue
                    for j in range(3):
                        nn = tedge[q, j]
                        if nn < 0: continue
                        fac = h * slen[p, i] * slen[q, j]; ax = u[i, 0]; ay = u[i, 1]; bx = P[q, j, 0] - cx; by = P[q, j, 1] - cy
                        for f in range(m):                          # (r - P_i) . (r' - P_j), summed over the points
                            v[f] = M[5, f] - bx * M[1, f] - by * M[2, f] - ax * M[3, f] - ay * M[4, f] + (ax * bx + ay * by) * M[0, f] + PQ[f]
                        if near:
                            x = a * PAn[c, i, j].real; y = a * PAn[c, i, j].imag
                            for f in range(m): v[f] += near_A[f, 0] * x + near_A[f, 1] * y
                        Z0[mm, nn, 0] += fac * v[0]; Z0[mm, nn, 1] += fac * v[1]
                        for f in range(m - 2): Z1[mm, nn, f] += fac * v[f + 2]
                if near: c += 1
    # Z = T + T^T in place, by blocks (every block pair touches its own entries)
    B = 64; nb_ = (Ne + B - 1) // B
    for ib in nb.prange(nb_):
        i0 = ib * B; i1 = min(i0 + B, Ne)
        for j0 in range(i0, Ne, B):
            for i in range(i0, i1):
                for j in range(max(i, j0), min(j0 + B, Ne)):
                    for f in range(2):
                        x = Z0[i, j, f] + Z0[j, i, f]; Z0[i, j, f] = x; Z0[j, i, f] = x
                    for f in range(m - 2):
                        t = Z1[i, j, f] + Z1[j, i, f]; Z1[i, j, f] = t; Z1[j, i, f] = t


def combine(Ws, c):
    """sum_l c[l] Ws[l] of equal matrices."""
    out = np.empty_like(Ws[0])
    for l, W in enumerate(Ws):
        _axpy(W, float(c[l]), out, l == 0)
    return out


@nb.njit(parallel=True, cache=True)
def _axpy(A, c, out, first):
    for i in nb.prange(A.shape[0]):
        if first:
            for j in range(A.shape[1]): out[i, j] = c * A[i, j]
        else:
            for j in range(A.shape[1]): out[i, j] += c * A[i, j]


def near_pairs(cent, diam, near_fac):
    """Triangles closer than near_fac times the larger of the two diameters: those of triangle p are q[ptr[p]:ptr[p + 1]],
    itself among them, in increasing order."""
    from scipy.spatial import cKDTree
    n = len(cent); i, j = cKDTree(cent).query_pairs(near_fac * diam.max() * 1.0001, output_type='ndarray').T
    ok = np.hypot(*(cent[i] - cent[j]).T) <= near_fac * np.maximum(diam[i], diam[j]); i, j = i[ok], j[ok]
    p, q = np.r_[i, j, np.arange(n)], np.r_[j, i, np.arange(n)]
    return np.r_[0, np.cumsum(np.bincount(p, minlength=n))].astype(np.int64), q[np.lexsort((q, p))].astype(np.int64)
