"""Electric and magnetic fields of the surface currents in and above the layered board (spectral domain, FFT).

The horizontal current density of every metal layer is spread onto a regular grid (cloud in cell from the
quadrature points of the RWG solution, feed lines included so that no current ends at a port plane), transformed
with an FFT and multiplied by the spectral Green's functions of the stack; an inverse FFT gives the fields on
planes z = const. In spectral coordinates (u along k_rho, v across it) a current J_u drives the TM line and J_v
the TE line of the stack as a shunt current source -J at its interface (Michalski-Mosig); J_u is taken from the
exact charge of the RWG functions (k_rho J_u = -j F[div J]). With the line voltage
V and current I at height z (true units, unit source):

    E_u = -V_e J_u,  E_v = -V_h J_v,  H_u = I_h J_v,  H_v = -I_e J_u,
    E_z = k_rho I_e J_u / (w eps0 eps_r(z)),  H_z = -k_rho V_h J_v / (w mu0).

Fields are e^{jwt} phasors in V/m and A/m. The grid is periodic: it is padded to twice the window and the
dielectric gets a small extra loss (``min_tand``) so that surface waves of the periodic copies fade; the fields
are meant for display, accurate to a few per cent away from the metal edges, where the grid resolution limits
them. Vertical currents (vias) are not included.
"""
import numpy as np

from .integrals import Q7, W7
from .stack import MU0, EPS0, Stack


def current_samples(model, x, board_only=False):
    """Quadrature points (M,2), weights (M,), current density (M,2) and divergence of the current (M,) of the RWG
    coefficients x per metal layer: [(interface, pts, w, J, divJ)]. board_only drops the feed-line extensions
    outside the board."""
    from shapely import contains_xy
    m = model.mesh; P = m.nodes[m.tris]
    pts = np.einsum('qk,tkd->tqd', Q7, P)
    J = np.zeros(pts.shape, complex); div = np.zeros(len(m.tris), complex)
    for i in range(3):
        e = m.tedge[:, i]; ok = e >= 0
        c = np.where(ok, m.tsign[:, i] * m.elen[np.maximum(e, 0)] / (2 * m.area) * x[np.maximum(e, 0)], 0)
        J += c[:, None, None] * (pts - P[:, None, i, :])
        div += 2 * c                                   # div (r - P_i) = 2 in the plane
    w = W7[None, :] * m.area[:, None]
    pts = pts.reshape(-1, 2); J = J.reshape(-1, 2); w = w.reshape(-1); lay = np.repeat(m.lay, 7)
    div = np.repeat(div, 7)
    out = []
    for li, s_if in enumerate(model.layer_if):
        on = lay == li
        if board_only:
            on &= contains_xy(model.board_layers[li].buffer(1e-9), pts[:, 0], pts[:, 1])
        if on.any():
            out.append((int(s_if), pts[on], w[on], J[on], div[on]))
    return out


def tl_profile(stack, kr, k0, s, z, mode, min_tand=0.0):
    """Line voltage V and current I (true units) at height z for a unit shunt current source at interface s.
    mode 'h' (TE) or 'e' (TM). kr: array. At an interface the layer above is taken (the side of z + 0)."""
    eps = stack.er * (1 - 1j * np.maximum(stack.tand, min_tand))
    u = [np.sqrt(kr * kr - k0 * k0 * e) for e in eps]
    u0 = np.sqrt(kr * kr - k0 * k0)
    ex = [np.exp(-2 * ui * ti) for ui, ti in zip(u, stack.t)]
    half = [np.exp(-ui * ti) for ui, ti in zip(u, stack.t)]
    ops = (lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a: 1.0 / a, lambda c: c)
    Yc = [ui if mode == 'h' else e / ui for ui, e in zip(u, eps)]
    Ya = u0 if mode == 'h' else 1.0 / u0
    w = k0 / np.sqrt(MU0 * EPS0) if k0 else 1.0

    def vint(o):
        v = stack._tl(o, s, Yc, Ya, ex, half, ops)
        return 0 if v is None else v
    zi = stack.z
    zero = np.zeros_like(kr)
    if z < -1e-15:
        return zero, zero
    lo, hi = stack.compartment(s)
    if z >= zi[-1] - 1e-15:                           # air above the top (none under a top ground plane)
        if hi is not None:
            return zero, zero
        v = vint(stack.N) * np.exp(-u0 * max(z - zi[-1], 0.0)); dv = -u0 * v; ur, er = u0, 1.0
    else:
        j = int(np.searchsorted(zi, z, side='right') - 1)
        j = min(max(j, 0), stack.N - 1)
        if j < lo or (hi is not None and j >= hi):
            return zero, zero
        a, b = vint(j), vint(j + 1)
        t = stack.t[j]; uj = u[j]; p = z - zi[j]; q = t - p
        D = 1 - ex[j]
        e1, e2 = np.exp(-uj * p), np.exp(-uj * (2 * t - p))
        e3, e4 = np.exp(-uj * q), np.exp(-uj * (t + p))
        v = (a * (e1 - e2) + b * (e3 - e4)) / D
        dv = uj * (a * (-e1 - e2) + b * (e3 + e4)) / D
        ur, er = uj, eps[j]
    if mode == 'h':                                   # V = j w mu0 v, I = -(1 / (j w mu0)) dV/dz
        return 1j * w * MU0 * v, -dv
    return v / (1j * w * EPS0), -(er / (ur * ur)) * dv   # V = v / (j w eps0), I = -(j w eps0 eps / u^2) dV/dz


def _deposit(pts, wJ, x0, y0, dx, n):
    """Cloud-in-cell deposit of point currents (A*m) onto an n x n grid (index [iy, ix]); returns A/m."""
    g = np.zeros((n, n), complex)
    fx = (pts[:, 0] - x0) / dx; fy = (pts[:, 1] - y0) / dx
    ix = np.floor(fx).astype(int); iy = np.floor(fy).astype(int)
    tx = fx - ix; ty = fy - iy
    for ddx, wx in ((0, 1 - tx), (1, tx)):
        for ddy, wy in ((0, 1 - ty), (1, ty)):
            jx = (ix + ddx) % n; jy = (iy + ddy) % n
            np.add.at(g, (jy, jx), wJ * wx * wy)
    return g / (dx * dx)


def near_fields(model, x, f, z, bounds=None, n=None, cell=None, pad=2.0, min_tand=2e-3):
    """E and H (complex, V/m and A/m) of the RWG coefficients x at frequency f on the planes z (m, list).

    bounds: (xmin, ymin, xmax, ymax) of the window (default: the metal with a margin); the grid has n x n
    cells over the padded window (default from ``cell``, else 1/60 of the window, at most 512).
    Returns dict x (nx,), y (ny,), z (nz,), E (3, nz, ny, nx), H (3, nz, ny, nx), the window only.
    """
    st = model.stack
    smp = current_samples(model, x)
    allp = np.concatenate([p[1] for p in smp])
    if bounds is None:
        lo, hi = allp.min(0), allp.max(0); mg = 0.1 * (hi - lo).max()
        bounds = (lo[0] - mg, lo[1] - mg, hi[0] + mg, hi[1] + mg)
    x0, y0, x1, y1 = bounds
    L = max(x1 - x0, y1 - y0)
    if cell is None:
        cell = L / 60
    Lp = max(pad * L, (allp.max(0) - allp.min(0)).max() + L)
    n = n or int(min(1024, 2 ** np.ceil(np.log2(Lp / cell))))
    dx = Lp / n
    # the window starts at grid index 0; the padding follows (the grid is periodic)
    gx0 = x0 - (Lp - (x1 - x0)) / 2; gy0 = y0 - (Lp - (y1 - y0)) / 2
    kx = -2 * np.pi * np.fft.fftfreq(n, dx); KX, KY = np.meshgrid(kx, kx)
    kr = np.hypot(KX, KY); kr[0, 0] = 1e-9 * (2 * np.pi / Lp)
    c, s = KX / kr, KY / kr
    kr_u, inv = np.unique(kr, return_inverse=True)
    w = 2 * np.pi * f; k0 = w * np.sqrt(MU0 * EPS0)
    zs = np.atleast_1d(np.asarray(z, float))
    E = np.zeros((3, len(zs), n, n), complex); H = np.zeros_like(E)
    eps_z = st.er * (1 - 1j * np.maximum(st.tand, min_tand))
    for s_if, pts, wq, J, dJ in smp:
        Jx = np.fft.fft2(_deposit(pts, wq * J[:, 0], gx0, gy0, dx, n))
        Jy = np.fft.fft2(_deposit(pts, wq * J[:, 1], gx0, gy0, dx, n))
        Jv = -s * Jx + c * Jy
        # the TM part from the charge (k . J = -j div J in the spectrum): the exact RWG charge per triangle keeps
        # the grid deposit free of spurious charge, which would dominate the field near the metal
        D = np.fft.fft2(_deposit(pts, wq * dJ, gx0, gy0, dx, n))
        Ju = 1j * D / kr
        Ju[0, 0] = 0.0
        for iz, zz in enumerate(zs):
            # the line quantities depend on |k| only: computed once per distinct |k| (~1/8 of the grid)
            Vh, Ih, Ve, Ie = (q[inv].reshape(kr.shape) for q in
                              tl_profile(st, kr_u + 0j, k0, s_if, zz, 'h', min_tand)
                              + tl_profile(st, kr_u + 0j, k0, s_if, zz, 'e', min_tand))
            j = int(np.searchsorted(st.z, zz, side='right') - 1)
            er = 1.0 if j >= st.N else eps_z[max(j, 0)]
            Eu, Ev = -Ve * Ju, -Vh * Jv
            Hu, Hv = Ih * Jv, -Ie * Ju
            Ez = kr * Ie * Ju / (w * EPS0 * er); Hz = -kr * Vh * Jv / (w * MU0)
            for F, (fu, fv, fz) in ((E, (Eu, Ev, Ez)), (H, (Hu, Hv, Hz))):
                F[0, iz] += np.fft.ifft2(c * fu - s * fv)
                F[1, iz] += np.fft.ifft2(s * fu + c * fv)
                F[2, iz] += np.fft.ifft2(fz)
    gx = gx0 + dx * np.arange(n); gy = gy0 + dx * np.arange(n)
    ix = np.where((gx >= x0 - 1e-12) & (gx <= x1 + 1e-12))[0]
    iy = np.where((gy >= y0 - 1e-12) & (gy <= y1 + 1e-12))[0]
    sl = (slice(None), slice(None), slice(iy[0], iy[-1] + 1), slice(ix[0], ix[-1] + 1))
    return {'x': gx[ix], 'y': gy[iy], 'z': zs, 'E': E[sl], 'H': H[sl], 'cell': dx}


def drive(model, X, port=0, power=1.0):
    """RWG coefficients for ``power`` W incident at ``port``, the other ports matched (as currents.surface_currents)."""
    xp, b, zc = model.port_drive(X, port)
    return xp * np.sqrt(2 * power / zc[port])


__all__ = ['near_fields', 'current_samples', 'tl_profile', 'drive', 'Stack']
