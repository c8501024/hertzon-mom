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


@nb.njit(cache=True)
def interp(tab_re, tab_im, lr0, dlr, n, r, v0re, v0im):
    if r <= np.exp(lr0):
        return complex(v0re, v0im)
    x = (np.log(r) - lr0) / dlr
    i = int(x)
    if i >= n - 1:
        i = n - 2
    f = x - i
    return complex(tab_re[i] * (1 - f) + tab_re[i + 1] * f, tab_im[i] * (1 - f) + tab_im[i + 1] * f)


@nb.njit(parallel=True, cache=True)
def fill(P, area, cent, diam, tedge, tsign, elen, Ne, q7, w7, q3, w3,
         a_d, a_c, q_d, q_c, lr0, dlr, ntab, rA_re, rA_im, rq_re, rq_im, tA_re, tA_im, tq_re, tq_im,
         r0A, r0q, omega, near_fac):
    Nt = P.shape[0]
    Zp = np.zeros((Ne, Ne), np.complex128); Zm = np.zeros((Ne, Ne), np.complex128)
    jw = 1j * omega
    for p in nb.prange(Nt):
        rk7 = np.zeros((7, 2)); rk3 = np.zeros((3, 2))
        for k in range(7):
            rk7[k, 0] = q7[k, 0] * P[p, 0, 0] + q7[k, 1] * P[p, 1, 0] + q7[k, 2] * P[p, 2, 0]
            rk7[k, 1] = q7[k, 0] * P[p, 0, 1] + q7[k, 1] * P[p, 1, 1] + q7[k, 2] * P[p, 2, 1]
        for k in range(3):
            rk3[k, 0] = q3[k, 0] * P[p, 0, 0] + q3[k, 1] * P[p, 1, 0] + q3[k, 2] * P[p, 2, 0]
            rk3[k, 1] = q3[k, 0] * P[p, 0, 1] + q3[k, 1] * P[p, 1, 1] + q3[k, 2] * P[p, 2, 1]
        PA = np.zeros((3, 3), np.complex128)
        rl7 = np.zeros((7, 2)); rl3 = np.zeros((3, 2))
        for q in range(Nt):
            dc = np.sqrt((cent[p, 0] - cent[q, 0]) ** 2 + (cent[p, 1] - cent[q, 1]) ** 2)
            s = max(diam[p], diam[q])
            for i in range(3):
                for j in range(3):
                    PA[i, j] = 0.0
            PQ = 0.0 + 0.0j
            if dc > near_fac * s:
                for l in range(3):
                    rl3[l, 0] = q3[l, 0] * P[q, 0, 0] + q3[l, 1] * P[q, 1, 0] + q3[l, 2] * P[q, 2, 0]
                    rl3[l, 1] = q3[l, 0] * P[q, 0, 1] + q3[l, 1] * P[q, 1, 1] + q3[l, 2] * P[q, 2, 1]
                for k in range(3):
                    for l in range(3):
                        r = np.sqrt((rk3[k, 0] - rl3[l, 0]) ** 2 + (rk3[k, 1] - rl3[l, 1]) ** 2)
                        ww = w3[k] * w3[l] * area[p] * area[q]
                        gA = interp(tA_re, tA_im, lr0, dlr, ntab, r, 0.0, 0.0)
                        gq = interp(tq_re, tq_im, lr0, dlr, ntab, r, 0.0, 0.0)
                        PQ += ww * gq
                        for i in range(3):
                            ax = rk3[k, 0] - P[p, i, 0]; ay = rk3[k, 1] - P[p, i, 1]
                            for j in range(3):
                                bx = rl3[l, 0] - P[q, j, 0]; by = rl3[l, 1] - P[q, j, 1]
                                PA[i, j] += ww * gA * (ax * bx + ay * by)
            else:
                for l in range(7):
                    rl7[l, 0] = q7[l, 0] * P[q, 0, 0] + q7[l, 1] * P[q, 1, 0] + q7[l, 2] * P[q, 2, 0]
                    rl7[l, 1] = q7[l, 0] * P[q, 0, 1] + q7[l, 1] * P[q, 1, 1] + q7[l, 2] * P[q, 2, 1]
                for k in range(7):
                    x0 = rk7[k, 0]; y0 = rk7[k, 1]
                    I0A = 0.0 + 0.0j; IxA = 0.0 + 0.0j; IyA = 0.0 + 0.0j; I0q = 0.0 + 0.0j
                    for m in range(a_d.shape[0]):
                        I0, Ix, Iy = tri_pot(P[q], x0, y0, a_d[m])
                        I0A += a_c[m] * I0; IxA += a_c[m] * (Ix + x0 * I0); IyA += a_c[m] * (Iy + y0 * I0)
                    for m in range(q_d.shape[0]):
                        I0, Ix, Iy = tri_pot(P[q], x0, y0, q_d[m])
                        I0q += q_c[m] * I0
                    for l in range(7):
                        r = np.sqrt((x0 - rl7[l, 0]) ** 2 + (y0 - rl7[l, 1]) ** 2)
                        ww = w7[l] * area[q]
                        gA = interp(rA_re, rA_im, lr0, dlr, ntab, r, r0A.real, r0A.imag)
                        gq = interp(rq_re, rq_im, lr0, dlr, ntab, r, r0q.real, r0q.imag)
                        I0A += ww * gA; IxA += ww * gA * rl7[l, 0]; IyA += ww * gA * rl7[l, 1]
                        I0q += ww * gq
                    wk = w7[k] * area[p]
                    PQ += wk * I0q
                    for i in range(3):
                        ax = x0 - P[p, i, 0]; ay = y0 - P[p, i, 1]
                        for j in range(3):
                            PA[i, j] += wk * (ax * (IxA - P[q, j, 0] * I0A) + ay * (IyA - P[q, j, 1] * I0A))
            for i in range(3):
                mm = tedge[p, i]
                if mm < 0:
                    continue
                sm = tsign[p, i]
                for j in range(3):
                    nn = tedge[q, j]
                    if nn < 0:
                        continue
                    sn = tsign[q, j]
                    fac = sm * sn * elen[mm] * elen[nn] / (area[p] * area[q])
                    val = jw * fac / 4 * PA[i, j] + fac * PQ / jw
                    if sm > 0:
                        Zp[mm, nn] += val
                    else:
                        Zm[mm, nn] += val
    Zp += Zm
    return Zp


def gram(mesh):
    """G_mn = int f_m . f_n dS (for surface impedance)."""
    Ne = mesh.Ne; G = np.zeros((Ne, Ne))
    P = mesh.nodes[mesh.tris]
    for k in range(7):
        r = Q7[k] @ P  # (Nt,2)
        for i in range(3):
            for j in range(3):
                m = mesh.tedge[:, i]; n = mesh.tedge[:, j]; ok = (m >= 0) & (n >= 0)
                fi = (mesh.tsign[:, i] * mesh.elen[np.maximum(m, 0)] / (2 * mesh.area))[:, None] * (r - P[:, i])
                fj = (mesh.tsign[:, j] * mesh.elen[np.maximum(n, 0)] / (2 * mesh.area))[:, None] * (r - P[:, j])
                v = W7[k] * mesh.area * np.sum(fi * fj, 1)
                np.add.at(G, (m[ok], n[ok]), v[ok])
    return G


@nb.njit(parallel=True, cache=True)
def near_qs(P, area, cent, diam, q7, w7, a_d, a_c, q_d, q_c, near_fac, ptr, qidx):
    """Frequency-independent quasi-static near-pair integrals (analytic inner, 7-pt outer). CSR by obs triangle."""
    Nt = P.shape[0]; npairs = qidx.shape[0]
    PAo = np.zeros((npairs, 3, 3), np.complex128); PQo = np.zeros(npairs, np.complex128)
    for p in nb.prange(Nt):
        for c in range(ptr[p], ptr[p + 1]):
            q = qidx[c]
            for k in range(7):
                x0 = q7[k, 0] * P[p, 0, 0] + q7[k, 1] * P[p, 1, 0] + q7[k, 2] * P[p, 2, 0]
                y0 = q7[k, 0] * P[p, 0, 1] + q7[k, 1] * P[p, 1, 1] + q7[k, 2] * P[p, 2, 1]
                I0A = 0.0 + 0.0j; IxA = 0.0 + 0.0j; IyA = 0.0 + 0.0j; I0q = 0.0 + 0.0j
                for m in range(a_d.shape[0]):
                    I0, Ix, Iy = tri_pot(P[q], x0, y0, a_d[m])
                    I0A += a_c[m] * I0; IxA += a_c[m] * (Ix + x0 * I0); IyA += a_c[m] * (Iy + y0 * I0)
                # distant images: the 1/R kernel is smooth over the source triangle -> 6-point rule
                for m in range(q_d.shape[0]):
                    if q_d[m] > 2.0 * diam[q]:
                        dx = x0 - cent[q, 0]; dy = y0 - cent[q, 1]
                        if q_d[m] > 8.0 * diam[q]:
                            I0q += q_c[m] * area[q] / np.sqrt(dx * dx + dy * dy + q_d[m] * q_d[m])
                        else:
                            acc = 0.0
                            for kk in range(7):
                                xs = q7[kk, 0] * P[q, 0, 0] + q7[kk, 1] * P[q, 1, 0] + q7[kk, 2] * P[q, 2, 0]
                                ys = q7[kk, 0] * P[q, 0, 1] + q7[kk, 1] * P[q, 1, 1] + q7[kk, 2] * P[q, 2, 1]
                                acc += w7[kk] / np.sqrt((x0 - xs) ** 2 + (y0 - ys) ** 2 + q_d[m] * q_d[m])
                            I0q += q_c[m] * area[q] * acc
                    else:
                        I0, Ix, Iy = tri_pot(P[q], x0, y0, q_d[m])
                        I0q += q_c[m] * I0
                wk = w7[k] * area[p]
                PQo[c] += wk * I0q
                for i in range(3):
                    ax = x0 - P[p, i, 0]; ay = y0 - P[p, i, 1]
                    for j in range(3):
                        PAo[c, i, j] += wk * (ax * (IxA - P[q, j, 0] * I0A) + ay * (IyA - P[q, j, 1] * I0A))
    return PAo, PQo


@nb.njit(parallel=True, cache=True)
def fill_f(P, area, cent, diam, tedge, tsign, elen, Ne, q7, w7, q3, w3, ptr, qidx, PAn, PQn,
           lr0, dlr, ntab, rA_re, rA_im, rq_re, rq_im, tA_re, tA_im, tq_re, tq_im, r0A, r0q, omega, far_fac):
    Nt = P.shape[0]
    Zp = np.zeros((Ne, Ne), np.complex128); Zm = np.zeros((Ne, Ne), np.complex128)
    jw = 1j * omega
    for p in nb.prange(Nt):
        rk7 = np.zeros((7, 2)); rk3 = np.zeros((3, 2)); rl7 = np.zeros((7, 2)); rl3 = np.zeros((3, 2))
        for k in range(7):
            rk7[k, 0] = q7[k, 0] * P[p, 0, 0] + q7[k, 1] * P[p, 1, 0] + q7[k, 2] * P[p, 2, 0]
            rk7[k, 1] = q7[k, 0] * P[p, 0, 1] + q7[k, 1] * P[p, 1, 1] + q7[k, 2] * P[p, 2, 1]
        for k in range(3):
            rk3[k, 0] = q3[k, 0] * P[p, 0, 0] + q3[k, 1] * P[p, 1, 0] + q3[k, 2] * P[p, 2, 0]
            rk3[k, 1] = q3[k, 0] * P[p, 0, 1] + q3[k, 1] * P[p, 1, 1] + q3[k, 2] * P[p, 2, 1]
        PA = np.zeros((3, 3), np.complex128)
        c = ptr[p]
        for q in range(Nt):
            for i in range(3):
                for j in range(3):
                    PA[i, j] = 0.0
            PQ = 0.0 + 0.0j
            if c < ptr[p + 1] and qidx[c] == q:
                for i in range(3):
                    for j in range(3):
                        PA[i, j] = PAn[c, i, j]
                PQ = PQn[c]
                c += 1
                for l in range(7):
                    rl7[l, 0] = q7[l, 0] * P[q, 0, 0] + q7[l, 1] * P[q, 1, 0] + q7[l, 2] * P[q, 2, 0]
                    rl7[l, 1] = q7[l, 0] * P[q, 0, 1] + q7[l, 1] * P[q, 1, 1] + q7[l, 2] * P[q, 2, 1]
                for k in range(7):
                    x0 = rk7[k, 0]; y0 = rk7[k, 1]
                    I0A = 0.0 + 0.0j; IxA = 0.0 + 0.0j; IyA = 0.0 + 0.0j; I0q = 0.0 + 0.0j
                    for l in range(7):
                        r = np.sqrt((x0 - rl7[l, 0]) ** 2 + (y0 - rl7[l, 1]) ** 2)
                        ww = w7[l] * area[q]
                        gA = interp(rA_re, rA_im, lr0, dlr, ntab, r, r0A.real, r0A.imag)
                        gq = interp(rq_re, rq_im, lr0, dlr, ntab, r, r0q.real, r0q.imag)
                        I0A += ww * gA; IxA += ww * gA * rl7[l, 0]; IyA += ww * gA * rl7[l, 1]; I0q += ww * gq
                    wk = w7[k] * area[p]
                    PQ += wk * I0q
                    for i in range(3):
                        ax = x0 - P[p, i, 0]; ay = y0 - P[p, i, 1]
                        for j in range(3):
                            PA[i, j] += wk * (ax * (IxA - P[q, j, 0] * I0A) + ay * (IyA - P[q, j, 1] * I0A))
            else:
                dc = np.sqrt((cent[p, 0] - cent[q, 0]) ** 2 + (cent[p, 1] - cent[q, 1]) ** 2)
                s = max(diam[p], diam[q])
                if dc > far_fac * s:
                    ww = area[p] * area[q]
                    gA = interp(tA_re, tA_im, lr0, dlr, ntab, dc, 0.0, 0.0)
                    gq = interp(tq_re, tq_im, lr0, dlr, ntab, dc, 0.0, 0.0)
                    PQ = ww * gq
                    for i in range(3):
                        ax = cent[p, 0] - P[p, i, 0]; ay = cent[p, 1] - P[p, i, 1]
                        for j in range(3):
                            bx = cent[q, 0] - P[q, j, 0]; by = cent[q, 1] - P[q, j, 1]
                            PA[i, j] = ww * gA * (ax * bx + ay * by)
                else:
                    for l in range(3):
                        rl3[l, 0] = q3[l, 0] * P[q, 0, 0] + q3[l, 1] * P[q, 1, 0] + q3[l, 2] * P[q, 2, 0]
                        rl3[l, 1] = q3[l, 0] * P[q, 0, 1] + q3[l, 1] * P[q, 1, 1] + q3[l, 2] * P[q, 2, 1]
                    for k in range(3):
                        for l in range(3):
                            r = np.sqrt((rk3[k, 0] - rl3[l, 0]) ** 2 + (rk3[k, 1] - rl3[l, 1]) ** 2)
                            ww = w3[k] * w3[l] * area[p] * area[q]
                            gA = interp(tA_re, tA_im, lr0, dlr, ntab, r, 0.0, 0.0)
                            gq = interp(tq_re, tq_im, lr0, dlr, ntab, r, 0.0, 0.0)
                            PQ += ww * gq
                            for i in range(3):
                                ax = rk3[k, 0] - P[p, i, 0]; ay = rk3[k, 1] - P[p, i, 1]
                                for j in range(3):
                                    bx = rl3[l, 0] - P[q, j, 0]; by = rl3[l, 1] - P[q, j, 1]
                                    PA[i, j] += ww * gA * (ax * bx + ay * by)
            for i in range(3):
                mm = tedge[p, i]
                if mm < 0:
                    continue
                sm = tsign[p, i]
                for j in range(3):
                    nn = tedge[q, j]
                    if nn < 0:
                        continue
                    sn = tsign[q, j]
                    fac = sm * sn * elen[mm] * elen[nn] / (area[p] * area[q])
                    val = jw * fac / 4 * PA[i, j] + fac * PQ / jw
                    if sm > 0:
                        Zp[mm, nn] += val
                    else:
                        Zm[mm, nn] += val
    Zp += Zm
    return Zp


def near_pairs(cent, diam, near_fac):
    from scipy.spatial import cKDTree
    tr = cKDTree(cent); s = diam.max()
    lists = tr.query_ball_point(cent, near_fac * s * 1.0001)
    ptr = [0]; q = []
    for p, L in enumerate(lists):
        L = np.array(sorted(L), int)
        ok = np.hypot(*(cent[L] - cent[p]).T) <= near_fac * np.maximum(diam[L], diam[p])
        q.extend(L[ok]); ptr.append(len(q))
    return np.array(ptr, np.int64), np.array(q, np.int64)
