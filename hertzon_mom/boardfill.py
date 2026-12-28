"""Matrix of the board solver (board.py): all pairs of triangles, up to three kernels at three frequencies in one pass.

An entry of the matrix Y is six floats: the real parts at the three frequencies, then the imaginary parts. A kernel
table holds value, slope and curvature at equidistant distances, 16 floats each: eight (six used) for the vector part of
the coupling, eight for the charge part. Blocks with vertical currents have a second table entry for them.

The elements of all parts lie one after the other in the arrays of E, see board.Elements. Every thread calls work with
the same arguments and takes chunks of triangles until none is left; rows of the matrix are added under a lock.
"""
import math

import numba as nb
import numpy as np

from .simd import D8, F8, F16, add_packed, double, high, load8, load16, log8, low, pick, pointer, shift, single, \
    splat8, sqrt8, store, swap, take, total, whole

CHUNK = 8                                        # triangles per chunk
OPTIONS = dict(nogil=True, fastmath=True, error_model='numpy')
jit = nb.njit(cache=True, **OPTIONS)
inline = nb.njit(forceinline=True, **OPTIONS)


@inline
def angle(y, x):
    """Angle of x + i y in [0, 2 pi), rational approximation of the arc tangent from Cephes."""
    zero = x * 0.0
    a, b = pick(y < 0.0, zero - y, y), pick(x < 0.0, zero - x, x)
    s = a > b
    t = pick(s, b, a) / pick(s, a, b)
    m = t > 0.41421356237309503
    t = pick(m, (t - 1.0) / (t + 1.0), t)
    z = t * t
    p = (((z * -8.750608600031904e-1 - 1.615753718733365e1) * z - 7.500855792314705e1) * z - 1.2288666844901362e2) * z
    p = (p - 6.485021904942025e1) * z
    q = (((z + 2.485846490142306e1) * z + 1.6502700983169885e2) * z + 4.3288106049129027e2) * z + 4.8539039963591370e2
    t = t + t * p / (q * z + 1.9455065714826140e2)
    t = pick(m, t + 0.7853981633974483, t)
    t = pick(s, 1.5707963267948966 - t, t)
    t = pick(x < 0.0, 3.141592653589793 - t, t)
    t = pick(y < 0.0, zero - t, t)
    return pick(t < -1e-9, t + 6.283185307179586, t)


@inline
def side(ax, ay, bx, by, Ra, Rb, z, X, Y):
    """What the side from a to b adds to the potential: height times log term, the two parts of the moment, and the
    factors of the solid angle."""
    sx, sy = bx - ax, by - ay
    L = math.sqrt(sx * sx + sy * sy)
    sx /= L
    sy /= L
    dx, dy = ax - X, ay - Y
    l1 = dx * sx + dy * sy
    l2 = l1 + L
    h = dx * sy - dy * sx
    h2 = h * h + z * z
    one = h2 * 0.0 + 1.0
    h2 = pick(h2 > 1e-24 * L * L, h2, one * (1e-24 * L * L))
    n1, p2 = l1 < 0.0, l2 > 0.0
    A1, A2 = Ra + pick(n1, 0.0 - l1, l1), Rb + pick(p2, l2, 0.0 - l2)
    F = log8(pick(n1, A1, one) * pick(p2, A2, one) / (pick(n1, one, A1) * pick(p2, one, A2) * pick(n1 & p2, h2, one)))
    k = 0.5 * (h2 * F + l2 * Rb - l1 * Ra)
    x1, x2, y1, y2 = h2 + z * Ra, h2 + z * Rb, h * l1, h * l2
    return h * F, k * sy, 0.0 - k * sx, x1 * x2 + y1 * y2, x1 * y2 - x2 * y1, x1 * x2


@inline
def potential(v0, v1, v2, v3, v4, v5, X, Y, z):
    """Integrals of 1 / R and (r' - r) / R over the triangle (v0, v1), (v2, v3), (v4, v5) at eight points X, Y that lie z
    above its plane."""
    zz = z * z
    a, b = v0 - X, v1 - Y
    R0 = sqrt8(a * a + b * b + zz)
    a, b = v2 - X, v3 - Y
    R1 = sqrt8(a * a + b * b + zz)
    a, b = v4 - X, v5 - Y
    R2 = sqrt8(a * a + b * b + zz)
    a0, bx0, by0, u0, w0, f0 = side(v0, v1, v2, v3, R0, R1, z, X, Y)
    a1, bx1, by1, u1, w1, f1 = side(v2, v3, v4, v5, R1, R2, z, X, Y)
    a2, bx2, by2, u2, w2, f2 = side(v4, v5, v0, v1, R2, R0, z, X, Y)
    a = a0 + a1 + a2
    if z > 0:                                    # solid angle: product of the six factors, their angles add
        re, im = (u0 * u1 - w0 * w1) / (f0 * f1), (u0 * w1 + w0 * u1) / (f0 * f1)
        a = a - z * angle((re * w2 + im * u2) / f2, (re * u2 - im * w2) / f2)
    return a, bx0 + bx1 + bx2, by0 + by1 + by2


@inline
def close_pair(ci, di, Hi, Pi, si, li, wi, cj, dj, Hj, Pj, sj, lj, wj, z):
    """Moments (1, d, d', d.d') of 1 / R over two triangles close to each other in planes at distance z: exact over one, a
    rule on the one with the smaller height, 28 points, or 7 where the distance has smoothed the potential. c centroid,
    d longest side, P corners, s and l points of the rules with 7 and 28 points, w their weights."""
    swapped = Hj[0] < Hi[0]                      # then the rule lies on j and the exact integral on i
    if swapped:
        cw, Pw, co, do, so, lo, wo = ci, Pi, cj, dj, sj, lj, wj
    else:
        cw, Pw, co, do, so, lo, wo = cj, Pj, ci, di, si, li, wi
    v0, v1, v2, v3, v4, v5 = (Pw[0] - cw[0], Pw[1] - cw[1], Pw[2] - cw[0], Pw[3] - cw[1], Pw[4] - cw[0], Pw[5] - cw[1])
    A = 2 / abs((v2 - v0) * (v5 - v1) - (v3 - v1) * (v4 - v0))
    X, Y = co[0] - cw[0], co[1] - cw[1]
    few = z > 0.3 * do[0]
    s = double(splat8(np.float32(0)))
    ox, oy, wx, wy, dd = s, s, s, s, s
    for o in range(0, 8 if few else 32, 8):
        if few:
            rx, ry, t = double(load8(so, 0)), double(load8(so, 8)), double(load8(wo, 0))
        else:
            rx, ry, t = load8(lo, o), load8(lo, 32 + o), double(load8(wo, 8 + o))
        x, y = X + rx, Y + ry
        I0, Ix, Iy = potential(v0, v1, v2, v3, v4, v5, x, y, z)
        t = t * A
        g, gx, gy = t * I0, t * (Ix + x * I0), t * (Iy + y * I0)
        s += g
        ox += rx * g
        oy += ry * g
        wx += gx
        wy += gy
        dd += rx * gx + ry * gy
    if swapped:
        return total(s), total(wx), total(wy), total(ox), total(oy), total(dd)
    return total(s), total(ox), total(oy), total(wx), total(wy), total(dd)


@inline
def distant(tab, cc, dx, dy, idu, du, Sp, Sq, nv, singular):
    """Moments of the kernels over a pair with some distance: expansion to second order about the centroids."""
    R = math.sqrt(dx * dx + dy * dy)
    ir = 1 / R
    ux, uy, s = dx * ir, dy * ir, R * idu
    k = int(s + 0.5)
    t = (s - k) * du
    pxx, pxy, pyy, qxx, qxy, qyy = Sp[0], Sp[1], Sp[2], Sq[0], Sq[1], Sq[2]
    px, py, qx, qy = pxx * ux + pxy * uy, pxy * ux + pyy * uy, qxx * ux + qxy * uy, qxy * ux + qyy * uy
    P = ux * (px + qx) + uy * (py + qy)
    Q, m = (pxx + pyy + qxx + qyy - P) * ir, px * qx + py * qy
    l = (pxx * qxx + 2 * pxy * qxy + pyy * qyy - m) * ir
    n = shift(tab, 48 * nv * k)
    n1, g2 = load16(n, 16), load16(n, 32)
    g0, g1 = load16(n, 0) + t * (n1 + (0.5 * t) * g2), n1 + t * g2
    if singular:
        c = load16(cc, 0) * ir
        g0 += c
        c = c * ir
        g1 = g1 - c
        g2 += (2 * ir) * c
    g = g0 + 0.5 * (P * g2 + Q * g1)
    a1, a2 = low(g1), low(g2)
    z = a1 * 0.0
    if nv == 2:
        n = shift(n, 48)
        n1, z2 = load8(n, 16), load8(n, 32)
        z0, z1 = load8(n, 0) + t * (n1 + (0.5 * t) * z2), n1 + t * z2
        if singular:
            c8 = load8(cc, 16) * ir
            z0 += c8
            c8 = c8 * ir
            z1 = z1 - c8
            z2 += (2 * ir) * c8
        z = z0 + 0.5 * (P * z2 + Q * z1)
    return g, px * a1, py * a1, -qx * a1, -qy * a1, -m * a2 - l * a1, z


@inline
def rule(tab, cc, cx, cy, idu, du, p, wp, np_, sp, q, wq, nq, sq, nv, full, room, index):
    """The same with np_ points on p and nq points on q (x..., then y... after sp and sq numbers); full: with the c / R
    part. room, index: space for 16 floats and 8 integers per vector of points."""
    zero = low(load16(cc, 0)) * 0.0
    g, px, py, qx, qy, dd, z = load16(cc, 0) * 0.0, zero, zero, zero, zero, zero, zero
    for a in range(np_):
        X, Y = cx + p[a], cy + p[sp + a]
        for j in range(0, nq, 8):
            u, v = X - load8(q, j), Y - load8(q, sq + j)
            R = sqrt8(u * u + v * v)
            s = R * idu
            k = whole(s + 0.5)
            store(index, j, k)
            store(room, j, (s - single(k)) * du)
            store(room, 32 + j, 1.0 / R)
        s0, sx, sy, z0 = g * 0.0, zero, zero, zero
        for j in range(nq):
            n = shift(tab, 48 * nv * index[j])
            t, w = room[j], wq[j]
            h = load16(n, 0) + t * (load16(n, 16) + (0.5 * t) * load16(n, 32))
            if full:
                h += load16(cc, 0) * room[32 + j]
            h = h * w
            s0 += h
            v8 = low(h)
            sx += v8 * q[j]
            sy += v8 * q[sq + j]
            if nv == 2:
                v8 = load8(n, 48) + t * (load8(n, 64) + (0.5 * t) * load8(n, 80))
                if full:
                    v8 += load8(cc, 16) * room[32 + j]
                z0 += w * v8
        w, x, y = wp[a], p[a], p[sp + a]
        v8 = low(s0)
        g += w * s0
        px += (w * x) * v8
        py += (w * y) * v8
        qx += w * sx
        qy += w * sy
        dd += w * (x * sx + y * sy)
        z += w * z0
    return g, px, py, qx, qy, dd, z


@jit
def work(Y, N, lock, counter, chunks, parts, blocks, c_, d_, H_, P_, S_, s_, l_, l2_, f_, g_, w_, tables, heights, idu,
         near, mid, big, wide_):
    """One thread of the fill. parts: first element, elements, functions, matrix row of the first function and of the
    first vertical pulse. blocks: the parts p and q, symmetric, vertical currents (0 none, 1 charge of p over pulses of
    q, 2 pulses over pulses), images and where in `tables` the tables, the factors c of the c / rho parts, the tables
    without the images and the factors of the images start, and where in `heights` the heights of the images. Pairs
    further than near (mid) times their longest side are expanded (take 7 x 7 points). s_, l_: points of the rules with 7
    and 28 points about the centroids, l2_ the same as doubles, w_: their weights, per part 8 + 32 numbers."""
    buf_, map_ = np.empty(8 * big, np.float32), np.full(wide_, -1, np.int32)
    room_, index_ = np.empty(64, np.float32), np.empty(32, np.int32)
    buf, map, room, index = pointer(buf_), pointer(map_), pointer(room_), pointer(index_)
    ax, ay, gk, base = np.empty(3), np.empty(3), np.empty(3), np.empty(3, np.int64)
    bx, by, gl = np.empty(3), np.empty(3), np.empty(3)
    rows, loc = np.empty(3 * CHUNK, np.int64), np.empty((CHUNK, 3), np.int64)
    C, D, H, P, S, s7, s28, d28, F, G, W = (pointer(c_), pointer(d_), pointer(H_), pointer(P_), pointer(S_), pointer(s_),
                                            pointer(l_), pointer(l2_), pointer(f_), pointer(g_), pointer(w_))
    L, T, mat = pointer(lock), pointer(tables), pointer(Y)
    du = 1 / idu
    while True:
        n = take(pointer(counter), 1)
        if n >= len(chunks):
            break
        b, i0, i1 = chunks[n, 0], chunks[n, 1], chunks[n, 2]
        ip, iq, sym, Z, images = blocks[b, 0], blocks[b, 1], blocks[b, 2], blocks[b, 3], blocks[b, 4]
        o_tab, o_c, o_rest, o_cs, o_h = blocks[b, 5], blocks[b, 6], blocks[b, 7], blocks[b, 8], blocks[b, 9]
        p0, pn, p_first, p_pulse = parts[ip, 0], parts[ip, 2], parts[ip, 3], parts[ip, 4]
        q0, qt, qn, q_first, q_pulse = parts[iq, 0], parts[iq, 1], parts[iq, 2], parts[iq, 3], parts[iq, 4]
        nv = 1 if Z == 0 else 2
        tab, cc, rest = shift(T, o_tab), shift(T, o_c), shift(T, o_rest)
        singular = False
        for m in range(16 * nv):
            singular |= cc[m] != 0
        wp7, wq7 = shift(W, 40 * ip), shift(W, 40 * iq)
        wp28, wq28 = shift(W, 40 * ip + 8), shift(W, 40 * iq + 8)
        nc = qn + 1
        wide = nc + (qt if Z else 0)
        nr = 0
        for i in range(i0, i1):
            for k in range(3):
                r = F[3 * (p0 + i) + k]
                if r < pn:
                    if map[r] < 0:
                        map[r] = nr
                        rows[nr] = r
                        nr += 1
                    loc[i - i0, k] = map[r]
                else:
                    loc[i - i0, k] = -1
        for r in range(nr):
            map[rows[r]] = -1
        vert = (nr + 1) * wide                   # row nr takes what belongs to no function
        buf_[:8 * (vert + ((i1 - i0) * qt if Z == 2 else 0))] = 0
        for i in range(i0, i1):
            e = p0 + i
            cx, cy, di = C[2 * e], C[2 * e + 1], D[e]
            for k in range(3):
                l = loc[i - i0, k]
                base[k] = (nr if l < 0 else l) * wide
                ax[k], ay[k], gk[k] = cx - P[6 * e + 2 * k], cy - P[6 * e + 2 * k + 1], G[3 * e + k] / 4
            for j in range(i if sym else 0, qt):
                o = q0 + j
                dx, dy, dm = cx - C[2 * o], cy - C[2 * o + 1], max(di, D[o])
                far = (dx * dx + dy * dy) / (dm * dm)
                if far > near * near:
                    g, px, py, qx, qy, dd, z = distant(tab, cc, dx, dy, idu, du, shift(S, 3 * e), shift(S, 3 * o), nv,
                                                       singular)
                elif far > mid * mid:
                    g, px, py, qx, qy, dd, z = rule(tab, cc, dx, dy, idu, du, shift(s7, 16 * e), wp7, 7, 8,
                                                    shift(s7, 16 * o), wq7, 7, 8, nv, singular, room, index)
                else:
                    # what is left in one plane or between the two is smooth; the kernels of the ring are as steep as
                    # log(R)
                    if nv == 1 and images:
                        g, px, py, qx, qy, dd, z = rule(rest, cc, dx, dy, idu, du, shift(s7, 16 * e), wp7, 7, 8,
                                                        shift(s28, 64 * o), wq28, 28, 32, nv, False, room, index)
                    else:
                        g, px, py, qx, qy, dd, z = rule(rest, cc, dx, dy, idu, du, shift(s28, 64 * e), wp28, 28, 32,
                                                        shift(s28, 64 * o), wq28, 28, 32, nv, False, room, index)
                    for t in range(images):
                        cs = shift(T, o_cs + 16 * nv * t)
                        m0, m1, m2, m3, m4, m5 = close_pair(
                            shift(C, 2 * e), shift(D, e), shift(H, e), shift(P, 6 * e), shift(s7, 16 * e),
                            shift(d28, 64 * e), wp7, shift(C, 2 * o), shift(D, o), shift(H, o), shift(P, 6 * o),
                            shift(s7, 16 * o), shift(d28, 64 * o), wq7, heights[o_h + t])
                        c16 = load16(cs, 0)
                        c8 = low(c16)
                        g += m0 * c16
                        px += m1 * c8
                        py += m2 * c8
                        qx += m3 * c8
                        qy += m4 * c8
                        dd += m5 * c8
                        if nv == 2:
                            z += m0 * load8(cs, 16)
                half = 0.5 if sym and i == j else 1.0
                a, e0 = low(g), 4.0 * high(g) + dd
                for l in range(3):
                    bx[l], by[l] = C[2 * o] - P[6 * o + 2 * l], C[2 * o + 1] - P[6 * o + 2 * l + 1]
                    gl[l] = G[3 * o + l] * half
                for k in range(3):
                    w = gk[k]
                    E = w * (e0 + ax[k] * qx + ay[k] * qy)
                    Ex, Ey = w * (ax[k] * a + px), w * (ay[k] * a + py)
                    for l in range(3):
                        to = 8 * (base[k] + F[3 * o + l])
                        store(buf, to, load8(buf, to) + gl[l] * (E + bx[l] * Ex + by[l] * Ey))
                    if Z == 1:
                        to = 8 * (base[k] + nc + j)
                        store(buf, to, load8(buf, to) + (4 * w) * z)
                if Z == 2:
                    to = 8 * (vert + (i - i0) * qt + j)
                    store(buf, to, load8(buf, to) + half * z)
        # add the rows to the matrix: eight floats per entry here, six there
        for r in range(nr + (i1 - i0 if Z == 2 else 0)):
            row = p_first + rows[r] if r < nr else p_pulse + i0 + r - nr
            while swap(shift(L, row), 1):
                pass
            if r < nr:
                add_row(shift(mat, 6 * (row * N + q_first)), shift(buf, 8 * r * wide), qn)
                if Z == 1:
                    add_row(shift(mat, 6 * (row * N + q_pulse)), shift(buf, 8 * (r * wide + nc)), qt)
            else:
                add_row(shift(mat, 6 * (row * N + q_pulse)), shift(buf, 8 * (vert + (r - nr) * qt)), qt)
            swap(shift(L, row), 0)
    return buf_.size + map_.size + room_.size + index_.size  # numba frees arrays after their last use, pointers or not


@inline
def add_row(dst, src, n):
    m = 0
    while m + 8 <= n:
        add_packed(shift(dst, 6 * m), shift(src, 8 * m))
        m += 8
    for m in range(m, n):
        for k in range(6):
            dst[6 * m + k] += src[8 * m + k]


@jit
def mirror(Y, N, counter, mid, M, scale):
    """Y + Y^T in place, tile by tile, and its middle frequency for the first M unknowns as a complex matrix, rows and
    columns times scale. Every thread calls it with the same arguments."""
    B = 48
    T = (N + B - 1) // B
    while True:
        k = take(pointer(counter), 1)
        if k >= T * (T + 1) // 2:
            break
        I = 0
        while k >= T - I:
            k -= T - I
            I += 1
        i0 = I * B
        j0 = i0 + k * B
        for i in range(i0, min(i0 + B, N)):
            for j in range(max(j0, i), min(j0 + B, N)):
                a, b = 6 * (i * N + j), 6 * (j * N + i)
                for m in range(6):
                    Y[a + m] = Y[b + m] = Y[a + m] + Y[b + m]
                if j < M:
                    w = scale[i] * scale[j]
                    mid[i, j] = mid[j, i] = complex(w * Y[a + 1], w * Y[a + 4])


@jit
def product(Y, N, counter, M, x, y):
    """y = Y x for the three frequencies and the first M unknowns, sums in double precision; x (M), y (M, 3)."""
    p = pointer(Y)
    while True:
        i0 = 16 * take(pointer(counter), 1)
        if i0 >= M:
            break
        for i in range(i0, min(i0 + 16, M)):
            r = shift(p, 6 * i * N)
            a = double(load8(r, 0)) * 0.0
            b = a
            for j in range(M):                   # the last entry reads two floats of the next one
                v = double(load8(r, 6 * j))
                a += v * x[j].real
                b += v * x[j].imag
            s = np.empty(8)
            t = np.empty(8)
            store(pointer(s), 0, a)
            store(pointer(t), 0, b)
            for k in range(3):
                y[i, k] = complex(s[k] - t[k + 3], t[k] + s[k + 3])


@jit
def facing(X, P, fn, g, h, counter, A):
    """Matrix A, x and y of every point as rows: twice the tangential magnetic field that the functions on the triangles P
    make at the points X, h away from their plane. This is their current averaged with the weight h / (2 pi R^3)."""
    while True:
        i0 = 16 * take(pointer(counter), 1)
        if i0 >= len(X):
            break
        for i in range(i0, min(i0 + 16, len(X))):
            x, y = X[i, 0], X[i, 1]
            for t in range(len(P)):
                (ax, ay), (bx, by), (cx, cy) = P[t]
                mx, my = (ax + bx + cx) / 3 - x, (ay + by + cy) / 3 - y
                area = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
                size = max((ax - x - mx) ** 2 + (ay - y - my) ** 2, (bx - x - mx) ** 2 + (by - y - my) ** 2,
                           (cx - x - mx) ** 2 + (cy - y - my) ** 2)
                d = mx * mx + my * my + h * h
                if d > 25 * size:                # far away: all at the centroid
                    w = h * area / (d * math.sqrt(d))
                    sx, sy = mx * w, my * w
                else:                            # exact: solid angle, and the logarithms of the sides
                    w = sx = sy = 0.0
                    for k in range(3):
                        px, py = P[t, k, 0] - x, P[t, k, 1] - y
                        ux, uy = P[t, (k + 1) % 3, 0] - x - px, P[t, (k + 1) % 3, 1] - y - py
                        L = math.sqrt(ux * ux + uy * uy)
                        ux, uy = ux / L, uy / L
                        l1, q = px * ux + py * uy, px * uy - py * ux
                        l2, z = l1 + L, q * q + h * h
                        R1, R2 = math.sqrt(l1 * l1 + z), math.sqrt(l2 * l2 + z)
                        F = math.log((R2 + l2) / (R1 + l1)) if l1 > 0 else math.log((R1 - l1) * (R2 + l2) / z) if l2 > 0 \
                            else math.log((R1 - l1) / (R2 - l2))
                        sx -= h * uy * F
                        sy += h * ux * F
                        w += math.atan2(q * l2, z + h * R2) - math.atan2(q * l1, z + h * R1)
                for j in range(3):
                    f = fn[t, j]
                    if f < A.shape[1]:
                        a = g[t, j] / (4 * np.pi * area)
                        A[2 * i, f] += a * ((x - P[t, j, 0]) * w + sx)
                        A[2 * i + 1, f] += a * ((y - P[t, j, 1]) * w + sy)


@jit
def clear(Y, counter, n):
    """The first n floats of Y to zero."""
    B = 1 << 18
    while True:
        k = B * take(pointer(counter), 1)
        if k >= n:
            break
        Y[k:min(k + B, n)] = 0
