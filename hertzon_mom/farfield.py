"""Far field of the surface currents on a grounded slab (upper half space), gain, directivity and efficiency.

The current sheet sits on top of a substrate of height h on an infinite ground plane. In the spectral domain each
plane-wave component sees a transmission line: free space above (TM: eta0*cos(theta), TE: eta0/cos(theta)) in
parallel with the short-circuited substrate below (j*Z1*tan(k1z*h)). The tangential field in the top plane is
E_t = -Z_par * J_t for the TM (along k_rho) and TE (across) parts, and its plane-wave spectrum gives the far field

    E_theta = j k0 e^{-j k0 r} / (2 pi r) * E_u,     E_phi = j k0 cos(theta) e^{-j k0 r} / (2 pi r) * E_v.

Only currents on the board are taken, not those on the feed-line extensions that the port model adds outside
the board edge. The accepted power is taken from the port waves at the reference plane, so gain = 4 pi U / P_acc
includes conductor, dielectric and surface-wave loss.
"""
import numpy as np
from shapely import contains_xy
from .greens import MU0, EPS0
from .integrals import Q7, W7

C0 = 1 / np.sqrt(MU0 * EPS0); ETA0 = np.sqrt(MU0 / EPS0)


def plane_waves(pts, q, k):
    """sum_m q[m] exp(j k . pts[m]) for wave vectors k (G, 2) and every column of q (M, C): (G, C).

    The sum is a smooth function of k, all the smoother the smaller the board: it is computed on a grid of few
    Chebyshev nodes in kx and ky, where it is a product of two matrices, and interpolated (error below 1e-10)."""
    q = np.asarray(q, complex)
    if not len(k) or not len(pts):
        return np.zeros((len(k), q.shape[1]), complex)
    mid = (pts.min(0) + pts.max(0)) / 2; r = pts - mid
    top = abs(k).max(0); z = top * abs(r).max(0); n = (z + 5 * np.cbrt(z)).astype(int) + 9
    if 30 * len(k) < n.sum() + n.prod() / 30:                       # few directions: one by one
        nodes, L = [k[:, 0], k[:, 1]], None
    else:
        t = [np.cos(np.pi * (np.arange(i) + 0.5) / i) for i in n]; nodes = [a * b for a, b in zip(top, t)]
        # Lagrange polynomials of the nodes at k, by their Chebyshev series
        L = [np.polynomial.chebyshev.chebvander(k[:, d] / max(top[d], 1e-300), n[d] - 1)
             @ (np.polynomial.chebyshev.chebvander(t[d], n[d] - 1).T * np.r_[1, np.full(n[d] - 1, 2.0)][:, None] / n[d])
             for d in (0, 1)]
    out = np.zeros((len(k), q.shape[1]), complex)
    for a in range(0, len(r), 32768):
        s = slice(a, a + 32768); ex, ey = (np.exp(1j * np.outer(nodes[d], r[s, d])) for d in (0, 1))
        for c in range(q.shape[1]):
            out[:, c] += (ex * ey) @ q[s, c] if L is None else ((L[0] @ ((ex * q[s, c]) @ ey.T)) * L[1]).sum(1)
    return out * np.exp(1j * (k @ mid))[:, None]


def _current_samples(model, X, layer=0):
    """Quadrature points (M,2), weights (M,) and current density (M,2) of the RWG solution X (Ne,) on the board
    of metal layer ``layer``."""
    m = model.mesh; P = m.nodes[m.tris]                                   # (Nt,3,2)
    pts = np.einsum('qk,tkd->tqd', Q7, P)                                 # (Nt,7,2)
    J = np.zeros(pts.shape, complex)
    for i in range(3):
        e = m.tedge[:, i]; ok = e >= 0
        c = np.where(ok, m.tsign[:, i] * m.elen[np.maximum(e, 0)] / (2 * m.area) * X[np.maximum(e, 0)], 0)
        J += c[:, None, None] * (pts - P[:, None, i, :])
    w = (W7[None, :] * m.area[:, None])
    pts = pts.reshape(-1, 2); J = J.reshape(-1, 2); w = w.reshape(-1)
    on = contains_xy(model.board_layers[layer].buffer(1e-9), pts[:, 0], pts[:, 1]) & np.repeat(m.lay == layer, 7)
    return pts[on], w[on], J[on]


def far_field(model, f, X, theta, phi):
    """E_theta, E_phi times r*e^{j k0 r} on the grid theta (rad, 0..pi/2) x phi (rad). Shapes (len(theta), len(phi))."""
    if model.legacy:
        pts, w, J = _current_samples(model, X)
        return far_field_from_currents(pts, w, J, f, model.er, model.tand, model.h, theta, phi)
    T, Fp = np.meshgrid(theta, phi, indexing='ij')
    Eth, Eph = far_field_from_samples(model.stack, far_field_samples(model, X), f, T.ravel(), Fp.ravel())
    return Eth.reshape(T.shape), Eph.reshape(T.shape)


def far_field_samples(model, X):
    """The radiating currents of the RWG solution X (Ne,) on the board, per metal layer: a list of dicts with
    quadrature points 'pts' (M,2), weights 'w' (M,), current density 'J' (M,2) and the stack 'interface' of the
    layer. Together with the stack (``Stack(geometry['stack'], planes)``) this is all the far field needs, so a
    program can store it and evaluate any pattern later (far_field_from_samples) without the model."""
    out = []
    for li, s_if in enumerate(model.layer_if):
        pts, w, J = _current_samples(model, X, li)
        if len(w):
            out.append({'pts': pts, 'w': w, 'J': J, 'interface': int(s_if)})
    return out


def far_field_from_samples(stack, samples, f, theta, phi):
    """E_theta, E_phi times r*e^{j k0 r} in the directions theta, phi (rad, arrays of one shape) of the current
    samples (far_field_samples) on the layered stack. Directions below the ground plane (theta > pi/2) get 0."""
    if stack.covered:
        raise ValueError('the stack has a top ground plane: nothing radiates')
    theta = np.asarray(theta, float); phi = np.asarray(phi, float); shape = theta.shape
    th, ph = theta.ravel(), phi.ravel()
    up = th <= np.pi / 2 + 1e-12
    k0 = 2 * np.pi * f / C0; w_ = 2 * np.pi * f
    st_, ct = np.sin(th[up]), np.cos(th[up]); cp, sp = np.cos(ph[up]), np.sin(ph[up])
    kx, ky = k0 * st_ * cp, k0 * st_ * sp
    Eth = np.zeros(th.shape, complex); Eph = np.zeros(th.shape, complex)
    et = np.zeros(kx.shape, complex); ep = np.zeros(kx.shape, complex)
    for smp in samples:
        pts, w, J = smp['pts'], smp['w'], smp['J']
        Jx, Jy = plane_waves(pts, w[:, None] * J, np.c_[kx, ky]).T
        Ju = Jx * cp + Jy * sp; Jv = -Jx * sp + Jy * cp
        with np.errstate(divide='ignore', invalid='ignore'):
            vh, ve = stack.tl_voltages(k0 * st_ + 0j, k0, stack.N, smp['interface'])
        Ztm = np.nan_to_num(ve / (1j * w_ * EPS0)); Zte = np.nan_to_num(1j * w_ * MU0 * vh)
        et += 1j * k0 / (2 * np.pi) * (-Ztm * Ju); ep += 1j * k0 * ct / (2 * np.pi) * (-Zte * Jv)
    Eth[up], Eph[up] = et, ep
    return Eth.reshape(shape), Eph.reshape(shape)


def far_field_from_currents(pts, w, J, f, eps_r, tand, h, theta, phi):
    """Far field of point currents J (M,2) with weights w at pts (M,2) on top of a grounded slab."""
    k0 = 2 * np.pi * f / C0; er = eps_r * (1 - 1j * tand)
    T, F = np.meshgrid(theta, phi, indexing='ij')
    kx = (k0 * np.sin(T) * np.cos(F)).ravel(); ky = (k0 * np.sin(T) * np.sin(F)).ravel()
    Jx, Jy = plane_waves(pts, w[:, None] * J, np.c_[kx, ky]).T
    st, ct = np.sin(T).ravel(), np.cos(T).ravel(); cp, sp = np.cos(F).ravel(), np.sin(F).ravel()
    Ju = Jx * cp + Jy * sp; Jv = -Jx * sp + Jy * cp
    k0z = k0 * ct; k1z = k0 * np.sqrt(er - st ** 2 + 0j); w_ = 2 * np.pi * f
    tl = 1j * np.tan(k1z * h)
    Z0tm = k0z / (w_ * EPS0); Z1tm = k1z / (w_ * EPS0 * er)
    Z0te = w_ * MU0 / np.maximum(k0z, 1e-30); Z1te = w_ * MU0 / k1z
    Ztm = 1 / (1 / np.maximum(Z0tm, 1e-30) + 1 / (Z1tm * tl))
    Zte = 1 / (1 / Z0te + 1 / (Z1te * tl))
    Eth = 1j * k0 / (2 * np.pi) * (-Ztm * Ju); Eph = 1j * k0 * ct / (2 * np.pi) * (-Zte * Jv)
    return Eth.reshape(T.shape), Eph.reshape(T.shape)


def antenna_parameters(model, f, port=0, ntheta=46, nphi=73):
    """Solve at f with port `port` driven and return a dict with the pattern and the scalar antenna figures.

    gain/directivity are dBi on the theta x phi grid; 'realized_gain' includes the 50-ohm mismatch.
    """
    from .solver import zc_hj, renorm
    S, gam, _, X = model.solve(f)
    x, b, zcs = model.port_drive(X, port)          # other ports matched
    zc = zcs[port]
    p_acc = 0.5 * (zc - np.sum(zcs * abs(b) ** 2))
    th = np.linspace(0, np.pi / 2, ntheta); ph = np.linspace(0, 2 * np.pi, nphi)
    Et, Ep = far_field(model, f, x, th, ph)
    U = (abs(Et) ** 2 + abs(Ep) ** 2) / (2 * ETA0)
    wt = np.trapezoid(np.trapezoid(U * np.sin(th)[:, None], ph, axis=1), th)
    p_rad = wt
    D = 4 * np.pi * U / p_rad; G = 4 * np.pi * U / p_acc
    S50 = renorm(S, zc)
    mis = 1 - abs(S50[port, port]) ** 2
    i = np.unravel_index(np.argmax(G), G.shape)
    return {'f': f, 'theta': th, 'phi': ph, 'E_theta': Et, 'E_phi': Ep,
            'directivity_dBi': 10 * np.log10(D), 'gain_dBi': 10 * np.log10(G),
            'max_directivity_dBi': float(10 * np.log10(D.max())), 'max_gain_dBi': float(10 * np.log10(G.max())),
            'max_realized_gain_dBi': float(10 * np.log10(G.max() * mis)),
            'radiation_efficiency': float(p_rad / p_acc), 'P_accepted': float(p_acc), 'P_radiated': float(p_rad),
            'S11_50ohm': complex(S50[port, port]), 'max_direction_deg': (float(np.degrees(th[i[0]])), float(np.degrees(ph[i[1]])))}
