"""Matrix of the board solver (board.py): all pairs of triangles, up to three kernels at four frequencies in one pass.

An entry of the matrix Y is eight floats: the real parts at the four frequencies, then the imaginary parts. A kernel
table holds value, slope and curvature at a row of distances (node), 16 floats each: eight for the vector part of the
coupling, eight for the charge part. Blocks with vertical currents have a second table entry for them.

The matrix is symmetric, and little more than its upper half is stored: row a from column low[a] on, the entry (a, b)
at 8 * (start[a] + b). Rows and columns are the unknowns of the board; an edge function of a triangle may belong to several
of them, or to a part (T in Board.number).

The elements of all parts lie one after the other in the arrays of E, see board.Elements. Every thread calls work with
the same arguments and takes chunks of triangles until none is left; rows of the matrix are added under a lock.
"""
import math

import numba as nb
import numpy as np

from .boardkernels import COARSER, LEVEL
from .simd import D8, F8, F16, double, high, load8, load16, log8, low, pick, pointer, shift, single, splat8, sqrt8, \
    store, swap, take, total, turn, whole

CHUNK = 8                                        # triangles per chunk
SMOOTH, AWAY = 0.3, 0.9                          # close pairs: 7 points are enough this far above the plane of the other
                                                 # triangle, or away from its sides, over their own triangle's longest side
HALF = 0.5                                       # and for the smooth rest on a triangle shorter than this times the other
BLOCK = 4                                        # vectors that product takes at once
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
    factors of the solid angle; then the log term alone and the direction of the side."""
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
    return h * F, k * sy, 0.0 - k * sx, x1 * x2 + y1 * y2, x1 * y2 - x2 * y1, x1 * x2, F, sx, sy


@inline
def solid(u0, w0, f0, u1, w1, f1, u2, w2, f2):
    """Solid angle of a triangle from the factors of its sides: their angles add."""
    re, im = (u0 * u1 - w0 * w1) / (f0 * f1), (u0 * w1 + w0 * u1) / (f0 * f1)
    return angle((re * w2 + im * u2) / f2, (re * u2 - im * w2) / f2)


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
    a0, bx0, by0, u0, w0, f0, _, _, _ = side(v0, v1, v2, v3, R0, R1, z, X, Y)
    a1, bx1, by1, u1, w1, f1, _, _, _ = side(v2, v3, v4, v5, R1, R2, z, X, Y)
    a2, bx2, by2, u2, w2, f2, _, _, _ = side(v4, v5, v0, v1, R2, R0, z, X, Y)
    a = a0 + a1 + a2
    if z > 0:
        a = a - z * solid(u0, w0, f0, u1, w1, f1, u2, w2, f2)
    return a, bx0 + bx1 + bx2, by0 + by1 + by2


@inline
def beside(v0, v1, v2, v3, v4, v5, X, Y):
    """Square of the distance of a point from the sides of a triangle."""
    out = 1e300
    for ax, ay, bx, by in ((v0, v1, v2, v3), (v2, v3, v4, v5), (v4, v5, v0, v1)):
        sx, sy, dx, dy = bx - ax, by - ay, X - ax, Y - ay
        t = min(max((dx * sx + dy * sy) / (sx * sx + sy * sy), 0.0), 1.0)
        dx, dy = dx - t * sx, dy - t * sy
        out = min(out, dx * dx + dy * dy)
    return out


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
    few = z > SMOOTH * do[0] or beside(v0, v1, v2, v3, v4, v5, X, Y) > (AWAY * do[0]) ** 2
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
def node(s):
    """Number of the node of a kernel table next to a distance of s steps, and how many steps it is away (Kernels)."""
    if s < LEVEL:
        k = int(s + 0.5)
        return k, s - k
    if s < LEVEL * COARSER:
        k = int(s / COARSER + 0.5)
        return LEVEL + 1 + k, s - COARSER * k
    k = int(s / COARSER ** 2 + 0.5)
    return 2 * (LEVEL + 1) + k, s - COARSER ** 2 * k


@inline
def distant(tab, cc, dx, dy, idu, du, Sp, Sq, nv, singular):
    """Moments of the kernels over a pair with some distance: expansion to second order about the centroids."""
    R = math.sqrt(dx * dx + dy * dy)
    r = 1 / R
    ux, uy, ir = np.float32(dx * r), np.float32(dy * r), np.float32(r)
    k, t = node(R * idu)
    t, two, half = splat8(np.float32(t * du)), np.float32(2), np.float32(0.5)
    pxx, pxy, pyy, qxx, qxy, qyy = Sp[0], Sp[1], Sp[2], Sq[0], Sq[1], Sq[2]
    px, py, qx, qy = pxx * ux + pxy * uy, pxy * ux + pyy * uy, qxx * ux + qxy * uy, qxy * ux + qyy * uy
    P = ux * (px + qx) + uy * (py + qy)
    Q, m = (pxx + pyy + qxx + qyy - P) * ir, px * qx + py * qy
    l = (pxx * qxx + two * pxy * qxy + pyy * qyy - m) * ir
    n = shift(tab, 48 * nv * k)
    a1, a2, b1, b2 = load8(n, 16), load8(n, 32), load8(n, 24), load8(n, 40)
    a0, b0 = load8(n, 0) + t * (a1 + (half * t) * a2), load8(n, 8) + t * (b1 + (half * t) * b2)
    a1, b1 = a1 + t * a2, b1 + t * b2
    i8, p8, q8 = splat8(ir), splat8(half * P), splat8(half * Q)
    if singular:
        c, d = load8(cc, 0) * i8, load8(cc, 8) * i8
        a0, b0 = a0 + c, b0 + d
        c, d = c * i8, d * i8
        a1, b1 = a1 - c, b1 - d
        a2, b2 = a2 + (two * i8) * c, b2 + (two * i8) * d
    a0, b0 = a0 + p8 * a2 + q8 * a1, b0 + p8 * b2 + q8 * b1
    z = a1 * 0.0
    if nv == 2:
        n = shift(n, 48)
        n1, z2 = load8(n, 16), load8(n, 32)
        z0, z1 = load8(n, 0) + t * (n1 + (half * t) * z2), n1 + t * z2
        if singular:
            c = load8(cc, 16) * i8
            z0 = z0 + c
            c = c * i8
            z1 = z1 - c
            z2 = z2 + (two * i8) * c
        z = z0 + p8 * z2 + q8 * z1
    return a0, b0, px * a1, py * a1, -qx * a1, -qy * a1, -m * a2 - l * a1, z


@inline
def rule(tab, cc, cx, cy, idu, du, p, wp, np_, sp, q, wq, nq, sq, nv, full, room, index):
    """The same with np_ points on p and nq points on q (x..., then y... after sp and sq numbers); full: with the c / R
    part. room, index: space for 16 floats and 8 integers per vector of points."""
    zero = low(load16(cc, 0)) * 0.0
    unit, near1, near2, near3, near4 = zero + 1.0, LEVEL, LEVEL * COARSER, 1 / COARSER ** 2, 1 / COARSER
    g, px, py, qx, qy, dd, z = load16(cc, 0) * 0.0, zero, zero, zero, zero, zero, zero
    for a in range(np_):
        X, Y = cx + p[a], cy + p[sp + a]
        for j in range(0, nq, 8):
            u, v = X - load8(q, j), Y - load8(q, sq + j)
            R = sqrt8(u * u + v * v)
            s = R * idu                          # as in node
            one, two = s > near1, s > near2
            f = pick(two, unit * near3, pick(one, unit * near4, unit))
            k = single(whole(s * f + 0.5))
            store(index, j, whole(k + pick(two, unit * 2.0 * (LEVEL + 1), pick(one, unit * (LEVEL + 1), zero))))
            store(room, j, (s - k / f) * du)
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
    return low(g), high(g), px, py, qx, qy, dd, z


@jit
def work(Y, start, lowest, to, unknown, share, at_, others, lock, counter, chunks, parts, blocks, c_, d_, H_, P_, S_, s_, l_,
         l2_, f_, x_, w_, tables, heights, idu, near, mid, wide_):
    """One thread of the fill. parts: first element, elements, functions, those that are unknowns of their own (the first
    ones), row in T of the first function and of the first vertical pulse, pulses that are unknowns of their own, first
    place in `others` of the unknowns that the rest of the functions and pulses belong to, and their number. T (to,
    unknown, share: a sparse matrix by rows): the unknowns that a function or pulse belongs to, at_: their places among
    those of the part in `others`. blocks: the parts p and q, symmetric, vertical currents (0 none, 1 charge of p over
    pulses of q, 2 pulses over pulses), images and where in `tables` the tables, the factors c of the c / rho parts, the
    tables without the images and the factors of the images start, and where in `heights` the heights of the images. Pairs
    further apart than near (mid) times their size, 0.7 of the longer and 0.3 of the shorter of their longest sides, are
    expanded (take 7 x 7 points). s_, l_: points of the rules with 7 and 28 points about the centroids, l2_ the same as
    doubles, w_: their weights, per part 8 + 32 numbers. x_: for every corner the vector from there to the centroid and half
    of the charge of the function. wide_: functions and elements that a part has at most."""
    buf_, map_ = np.empty(8 * (4 * CHUNK + 1) * wide_, np.float32), np.full(wide_, -1, np.int32)
    room_, index_ = np.empty(64, np.float32), np.empty(32, np.int32)
    buf, map, room, index = pointer(buf_), pointer(map_), pointer(room_), pointer(index_)
    base, two = np.empty(3, np.int64), np.float32(2)
    rows, loc = np.empty(3 * CHUNK, np.int64), np.empty((CHUNK, 3), np.int64)
    sums_ = np.empty(8 * 3 * CHUNK * (max(parts[:, 8].max(), 1) + 1), np.float32)
    sums, place = pointer(sums_), np.full(len(start), -1, np.int32)
    most = 3 * CHUNK * np.diff(to).max()         # unknowns that the functions of a chunk belong to
    found, count = np.empty(most, np.int64), np.empty(most, np.int64)
    which, times = np.empty((most, 3 * CHUNK), np.int64), np.empty((most, 3 * CHUNK), np.float32)
    C, D, H, P, S, s7, s28, d28, F, X, W = (pointer(c_), pointer(d_), pointer(H_), pointer(P_), pointer(S_), pointer(s_),
                                            pointer(l_), pointer(l2_), pointer(f_), pointer(x_), pointer(w_))
    L, T, mat = pointer(lock), pointer(tables), pointer(Y)
    du = 1 / idu
    while True:
        n = take(pointer(counter), 1)
        if n >= len(chunks):
            break
        block, i0, i1 = chunks[n, 0], chunks[n, 1], chunks[n, 2]
        ip, iq, sym, Z, images = blocks[block, 0], blocks[block, 1], blocks[block, 2], blocks[block, 3], blocks[block, 4]
        o_tab, o_c, o_rest, o_cs, o_h = blocks[block, 5], blocks[block, 6], blocks[block, 7], blocks[block, 8], blocks[block, 9]
        p0, pn, p_first, p_pulse = parts[ip, 0], parts[ip, 2], parts[ip, 4], parts[ip, 5]
        q0, qt, qn, q_own, q_first, q_pulse, q_up = (parts[iq, 0], parts[iq, 1], parts[iq, 2], parts[iq, 3], parts[iq, 4],
                                                     parts[iq, 5], parts[iq, 6])
        nv = 1 if Z == 0 else 2
        tab, cc, rest = shift(T, o_tab), shift(T, o_c), shift(T, o_rest)
        singular = False
        for m in range(16 * nv):
            singular |= cc[m] != 0
        wp7, wq7 = shift(W, 40 * ip), shift(W, 40 * iq)
        more, first_more = parts[iq, 8], parts[iq, 7]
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
            v = shift(X, 9 * e)
            for j in range(i if sym else 0, qt):
                o = q0 + j
                dx, dy, dm = cx - C[2 * o], cy - C[2 * o + 1], 0.7 * max(di, D[o]) + 0.3 * min(di, D[o])
                far = (dx * dx + dy * dy) / (dm * dm)
                if far > near * near:
                    a, b, px, py, qx, qy, dd, z = distant(tab, cc, dx, dy, idu, du, shift(S, 3 * e), shift(S, 3 * o), nv,
                                                       singular)
                elif far > mid * mid:
                    a, b, px, py, qx, qy, dd, z = rule(tab, cc, dx, dy, idu, du, shift(s7, 16 * e), wp7, 7, 8,
                                                    shift(s7, 16 * o), wq7, 7, 8, nv, singular, room, index)
                else:
                    # what is left in one plane or between the two is smooth; the kernels of the ring are as steep as
                    # log(R)
                    if D[o] >= di and (nv == 1 and images or di < HALF * D[o]):
                        a, b, px, py, qx, qy, dd, z = rule(rest, cc, dx, dy, idu, du, shift(s7, 16 * e), wp7, 7, 8,
                                                        shift(s28, 64 * o), wq28, 28, 32, nv, False, room, index)
                    elif D[o] < di and (nv == 1 and images or D[o] < HALF * di):
                        a, b, qx, qy, px, py, dd, z = rule(rest, cc, 0.0 - dx, 0.0 - dy, idu, du, shift(s7, 16 * o), wq7, 7, 8,
                                                        shift(s28, 64 * e), wp28, 28, 32, nv, False, room, index)
                    else:
                        a, b, px, py, qx, qy, dd, z = rule(rest, cc, dx, dy, idu, du, shift(s28, 64 * e), wp28, 28, 32,
                                                        shift(s28, 64 * o), wq28, 28, 32, nv, False, room, index)
                    for t in range(images):
                        cs = shift(T, o_cs + 16 * nv * t)
                        m0, m1, m2, m3, m4, m5 = close_pair(
                            shift(C, 2 * e), shift(D, e), shift(H, e), shift(P, 6 * e), shift(s7, 16 * e),
                            shift(d28, 64 * e), wp7, shift(C, 2 * o), shift(D, o), shift(H, o), shift(P, 6 * o),
                            shift(s7, 16 * o), shift(d28, 64 * o), wq7, heights[o_h + t])
                        c8 = load8(cs, 0)
                        a += m0 * c8
                        b += m0 * load8(cs, 8)
                        px += m1 * c8
                        py += m2 * c8
                        qx += m3 * c8
                        qy += m4 * c8
                        dd += m5 * c8
                        if nv == 2:
                            z += m0 * load8(cs, 16)
                if sym and i == j:
                    a, b, px, py, qx, qy, dd, z = 0.5 * a, 0.5 * b, 0.5 * px, 0.5 * py, 0.5 * qx, 0.5 * qy, 0.5 * dd, 0.5 * z
                b = 4.0 * b + dd
                r, f = shift(X, 9 * o), shift(F, 3 * o)
                for k in range(3):
                    w, x, y = splat8(v[3 * k + 2]), splat8(v[3 * k]), splat8(v[3 * k + 1])
                    E, Ex, Ey = w * (b + x * qx + y * qy), w * (x * a + px), w * (y * a + py)
                    for l in range(3):
                        at = 8 * (base[k] + f[l])
                        store(buf, at, load8(buf, at) + splat8(r[3 * l + 2]) * (E + splat8(r[3 * l]) * Ex + splat8(r[3 * l + 1]) * Ey))
                    if Z == 1:
                        at = 8 * (base[k] + nc + j)
                        store(buf, at, load8(buf, at) + (two * w) * z)
                if Z == 2:
                    at = 8 * (vert + (i - i0) * qt + j)
                    store(buf, at, load8(buf, at) + z)
        # every unknown gets the rows of the functions, then of the pulses that it has a share in
        for up in range(2 if Z == 2 else 1):
            nu = 0
            for r in range(i1 - i0 if up else nr):
                row = p_pulse + i0 + r if up else p_first + rows[r]
                if more:
                    src, dst = shift(buf, 8 * (vert + r * qt if up else r * wide)), shift(sums, 8 * r * more)
                    sums_[8 * r * more:8 * (r + 1) * more] = 0
                    if not up:
                        gather(dst, src, to, at_, share, q_first, q_own, qn)
                    if Z:
                        gather(dst, src if up else shift(src, 8 * nc), to, at_, share, q_pulse, q_up, qt)
                for e in range(to[row], to[row + 1]):
                    u = unknown[e]
                    if place[u] < 0:
                        place[u] = nu
                        found[nu], count[nu] = u, 0
                        nu += 1
                    k = place[u]
                    which[k, count[k]], times[k, count[k]] = r, share[e]
                    count[k] += 1
            for k in range(nu):
                u = found[k]
                place[u] = -1
                dst, least = shift(mat, 8 * start[u]), lowest[u]
                while swap(shift(L, u), 1):
                    pass
                for c in range(0, count[k], 4):
                    m, r0, w0 = count[k] - c, which[k, c], times[k, c]
                    r1, w1 = (which[k, c + 1], times[k, c + 1]) if m > 1 else (r0, two * 0)
                    r2, w2 = (which[k, c + 2], times[k, c + 2]) if m > 2 else (r0, two * 0)
                    r3, w3 = (which[k, c + 3], times[k, c + 3]) if m > 3 else (r0, two * 0)
                    if q_own and not up:
                        f = unknown[to[q_first]]
                        add4(shift(dst, 8 * f), max(least - f, 0), q_own, buf, wide, r0, r1, r2, r3, w0, w1, w2, w3, m)
                    if q_up and Z:
                        f = unknown[to[q_pulse]]
                        add4(shift(dst, 8 * f), max(least - f, 0), q_up, shift(buf, 8 * (vert if up else nc)),
                             qt if up else wide, r0, r1, r2, r3, w0, w1, w2, w3, m)
                    if more:
                        s0, s1, s2, s3 = (shift(sums, 8 * r0 * more), shift(sums, 8 * r1 * more), shift(sums, 8 * r2 * more),
                                          shift(sums, 8 * r3 * more))
                        for j in range(more):
                            f = others[first_more + j]
                            if f >= least:
                                store(dst, 8 * f, load8(dst, 8 * f) + w0 * load8(s0, 8 * j) + w1 * load8(s1, 8 * j)
                                      + w2 * load8(s2, 8 * j) + w3 * load8(s3, 8 * j))
                swap(shift(L, u), 0)
    return buf_.size + map_.size + room_.size + index_.size + sums_.size  # numba frees arrays after their last use, pointers or not


@inline
def gather(dst, src, to, at, share, first, m0, m1):
    """Adds the columns m0 to m1 of a row, functions or pulses with the rows first + m of T, to those of their unknowns."""
    for m in range(m0, m1):
        v = load8(src, 8 * m)
        for e in range(to[first + m], to[first + m + 1]):
            store(dst, 8 * at[e], load8(dst, 8 * at[e]) + share[e] * v)


@inline
def add4(dst, m0, m1, src, wide, r0, r1, r2, r3, w0, w1, w2, w3, count):
    """dst += the rows r0 to r3 of src, each times its w, the columns m0 to m1."""
    s0, s1, s2, s3 = shift(src, 8 * r0 * wide), shift(src, 8 * r1 * wide), shift(src, 8 * r2 * wide), shift(src, 8 * r3 * wide)
    if count == 1:
        for m in range(8 * m0, 8 * m1, 8):
            store(dst, m, load8(dst, m) + w0 * load8(s0, m))
    else:
        for m in range(8 * m0, 8 * m1, 8):
            store(dst, m, load8(dst, m) + w0 * load8(s0, m) + w1 * load8(s1, m) + w2 * load8(s2, m) + w3 * load8(s3, m))


@jit
def fold(Y, start, lowest, counter):
    """Y + Y^T: adds what the fill has put below the diagonal to the upper half, and doubles the diagonal."""
    B, n, mat = 64, len(lowest), pointer(Y)
    while True:
        j0 = B * take(pointer(counter), 1)       # columns, which are the rows below the diagonal
        if j0 >= n:
            break
        for i0 in range(0, j0 + 1, B):
            for j in range(j0, min(j0 + B, n)):
                r = shift(mat, 8 * start[j])
                for i in range(max(i0, lowest[j]), min(i0 + B, j + 1)):
                    k = 8 * (start[i] + j)
                    store(mat, k, load8(mat, k) + load8(r, 8 * i))
    return Y.size


@jit
def middle(Y, start, counter, weights, scale, out):
    """Upper half of the matrix at the frequency with these weights of the four, rows and columns times scale."""
    n, mat = len(out), pointer(Y)
    while True:
        i0 = 16 * take(pointer(counter), 1)
        if i0 >= n:
            break
        for i in range(i0, min(i0 + 16, n)):
            r = shift(mat, 8 * start[i])
            for j in range(i, n):
                x = y = np.float32(0)
                for k in range(4):
                    x += weights[k] * r[8 * j + k]
                    y += weights[k] * r[8 * j + 4 + k]
                w = scale[i] * scale[j]
                out[i, j] = complex(w * x, w * y)
    return Y.size


@jit
def product(Y, start, counter, N, x_, y_):
    """y += Y x for the upper half Y of the symmetric matrix, the first N unknowns and BLOCK vectors: x (N, 2, BLOCK) real
    and imaginary parts, y (N, BLOCK, 8) the four frequencies as in Y, one per thread. Sums in double precision."""
    B, C, mat, x, y = 16, 256, pointer(Y), pointer(x_), pointer(y_)
    while True:
        i0 = B * take(pointer(counter), 1)
        if i0 >= N:
            break
        for j0 in range(i0, N, C):
            for i in range(i0, min(i0 + B, N)):
                r, xi, yi = shift(mat, 8 * start[i]), shift(x, 8 * i), shift(y, 32 * i)
                p0, p1, p2, p3, q0, q1, q2, q3 = xi[0], xi[1], xi[2], xi[3], xi[4], xi[5], xi[6], xi[7]
                a0, a1, a2, a3 = load8(yi, 0), load8(yi, 8), load8(yi, 16), load8(yi, 24)
                if j0 <= i:                      # the diagonal
                    v = double(load8(r, 8 * i))
                    t = turn(v)
                    a0 += p0 * v + q0 * t
                    a1 += p1 * v + q1 * t
                    a2 += p2 * v + q2 * t
                    a3 += p3 * v + q3 * t
                for j in range(max(j0, i + 1), min(j0 + C, N)):
                    v = double(load8(r, 8 * j))
                    t = turn(v)
                    xj, yj = shift(x, 8 * j), shift(y, 32 * j)
                    a0 += xj[0] * v + xj[4] * t
                    a1 += xj[1] * v + xj[5] * t
                    a2 += xj[2] * v + xj[6] * t
                    a3 += xj[3] * v + xj[7] * t
                    store(yj, 0, load8(yj, 0) + p0 * v + q0 * t)
                    store(yj, 8, load8(yj, 8) + p1 * v + q1 * t)
                    store(yj, 16, load8(yj, 16) + p2 * v + q2 * t)
                    store(yj, 24, load8(yj, 24) + p3 * v + q3 * t)
                store(yi, 0, a0)
                store(yi, 8, a1)
                store(yi, 16, a2)
                store(yi, 24, a3)
    return Y.size + x_.size + y_.size


@jit
def facing(X, weight, P, fn, g, h, m, to, unknown, share, counter, A):
    """Matrix A, x and y of every point as rows, times the weight of the point: twice the tangential magnetic field that
    the m functions fn on the triangles P make at the points X, h away from their plane, added to the columns of the
    unknowns that the functions belong to (to, unknown, share: a sparse matrix by rows). This is their current averaged with
    the weight h / (2 pi R^3): exact, from the solid angle of the triangle and the logarithms of its sides, for eight
    points at once."""
    n, wide = len(X), A.shape[1]
    x_, y_, f_, u_ = np.empty(8), np.empty(8), np.empty(16 * m + 16), np.empty(16 * wide)
    x, y, f, u = pointer(x_), pointer(y_), pointer(f_), pointer(u_)
    while True:
        i0 = 8 * take(pointer(counter), 1)
        if i0 >= n:
            break
        for k in range(8):
            x[k], y[k] = X[min(i0 + k, n - 1), 0], X[min(i0 + k, n - 1), 1]
        x8, y8 = load8(x, 0), load8(y, 0)
        f_[:], u_[:] = 0, 0
        for t in range(len(P)):
            ax, ay, bx, by, cx, cy = P[t, 0, 0], P[t, 0, 1], P[t, 1, 0], P[t, 1, 1], P[t, 2, 0], P[t, 2, 1]
            area = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
            v, w = ax - x8, ay - y8
            Ra = sqrt8(v * v + w * w + h * h)
            v, w = bx - x8, by - y8
            Rb = sqrt8(v * v + w * w + h * h)
            v, w = cx - x8, cy - y8
            Rc = sqrt8(v * v + w * w + h * h)
            _, _, _, u0, w0, f0, F0, x0, y0 = side(ax, ay, bx, by, Ra, Rb, h, x8, y8)
            _, _, _, u1, w1, f1, F1, x1, y1 = side(bx, by, cx, cy, Rb, Rc, h, x8, y8)
            _, _, _, u2, w2, f2, F2, x2, y2 = side(cx, cy, ax, ay, Rc, Ra, h, x8, y8)
            w = solid(u0, w0, f0, u1, w1, f1, u2, w2, f2)
            sx, sy = x8 * w - h * (y0 * F0 + y1 * F1 + y2 * F2), y8 * w + h * (x0 * F0 + x1 * F1 + x2 * F2)
            for j in range(3):
                a, k = g[t, j] / (4 * np.pi * area), 16 * fn[t, j]
                store(f, k, load8(f, k) + a * (sx - P[t, j, 0] * w))
                store(f, k + 8, load8(f, k + 8) + a * (sy - P[t, j, 1] * w))
        for j in range(m):
            for e in range(to[j], to[j + 1]):
                k, a = 16 * unknown[e], share[e]
                store(u, k, load8(u, k) + a * load8(f, 16 * j))
                store(u, k + 8, load8(u, k + 8) + a * load8(f, 16 * j + 8))
        for k in range(min(8, n - i0)):
            for j in range(wide):
                A[2 * (i0 + k), j] += weight[i0 + k] * u[16 * j + k]
                A[2 * (i0 + k) + 1, j] += weight[i0 + k] * u[16 * j + 8 + k]
    return x_.size + y_.size + f_.size + u_.size


@jit
def squared(A, counter, x_, y_):
    """y += A^T A x for a matrix with a multiple of four rows and BLOCK complex vectors, x and y (columns of A, 2, BLOCK)."""
    n, x, y, mat = A.shape[1], pointer(x_), pointer(y_), pointer(A)
    while True:
        i = 4 * take(pointer(counter), 1)
        if i >= len(A):
            break
        r0, r1, r2, r3 = shift(mat, i * n), shift(mat, (i + 1) * n), shift(mat, (i + 2) * n), shift(mat, (i + 3) * n)
        h0 = splat8(np.float32(0))
        h1, h2, h3 = h0, h0, h0
        for j in range(n):
            v = load8(x, 8 * j)
            h0 += r0[j] * v
            h1 += r1[j] * v
            h2 += r2[j] * v
            h3 += r3[j] * v
        for j in range(n):
            store(y, 8 * j, load8(y, 8 * j) + r0[j] * h0 + r1[j] * h1 + r2[j] * h2 + r3[j] * h3)
    return A.size + x_.size + y_.size


@jit
def clear(Y, counter, n):
    """The first n floats of Y to zero."""
    B = 1 << 18
    while True:
        k = B * take(pointer(counter), 1)
        if k >= n:
            break
        Y[k:min(k + B, n)] = 0
