"""Mixed-potential Green's functions of a grounded dielectric slab, source and observer on the top interface.

Time convention e^{jwt}. G_A (xx component, includes mu0) and G_q (scalar potential, includes 1/eps0).
G = quasi-static image series (closed form) + smooth dynamic remainder (Sommerfeld integral, tabulated over rho).
"""
import numpy as np
from scipy.special import jv
def j0(z): return jv(0, z)
from numpy.polynomial.legendre import leggauss

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
C0 = 1 / np.sqrt(MU0 * EPS0)


def sommerfeld(spec, rho, k0, ke, kmin, kglob, ntab=3000):
    """int_0^inf (RA, Rq)(k) J0(k rho) k dk for every rho; spec(k) -> (RA, Rq), smooth remainders that decay faster
    than 1/k (quasi-static part removed).

    0..ke (branch points and poles) runs on an elliptic detour in the upper half plane, whose height b(rho) keeps
    J0 bounded; the spectrum is evaluated once per distinct b. The real axis beyond ke runs up to K(rho) =
    max(kmin, 3000 / rho), at most kglob (beyond it the oscillating integrand cancels). There the spectrum is smooth
    in log k: it is evaluated once at ntab points and splined, not again for every rho.
    """
    from scipy.interpolate import CubicSpline
    from scipy.special import j0 as j0r
    rho = np.asarray(rho, float)
    out = np.zeros((2, len(rho)), complex)
    xg, wg = leggauss(300)
    t = (xg + 1) * np.pi / 2; wt = wg * np.pi / 2
    A = ke / 2
    bs, ib = np.unique(np.minimum(0.3 * k0, 1.0 / np.maximum(rho, 1e-9)), return_inverse=True)
    kr = A * (1 - np.cos(t))[None, :] + 1j * bs[:, None] * np.sin(t)[None, :]
    dk = A * np.sin(t)[None, :] + 1j * bs[:, None] * np.cos(t)[None, :]
    R = np.array(spec(kr)) * (kr * dk * wt[None, :])
    out += np.einsum('cij,ij->ci', R[:, ib], jv(0, kr[ib] * rho[:, None]))
    if kglob <= ke:
        return out[0], out[1]
    # k^3 R is slowly varying: splined over log k
    u = np.linspace(np.log(ke), np.log(kglob), ntab); k = np.exp(u)
    spl = CubicSpline(u, np.stack(spec(k + 0j), 1) * (k ** 3)[:, None])
    xg8, wg8 = leggauss(8)
    for i, r in enumerate(rho):
        Ke = min(kglob, max(kmin, 3000 / max(r, 1e-12)))
        if Ke <= ke:
            continue
        pw = min(np.pi / max(r, 1e-12), (Ke - ke) / 40)
        npan = int(np.ceil((Ke - ke) / pw))
        e = ke + (Ke - ke) * np.linspace(0, 1, npan + 1) ** (2 if r * Ke < 50 else 1)
        lo, hi = e[:-1, None], e[1:, None]
        k = ((lo + hi) / 2 + (hi - lo) / 2 * xg8[None, :]).ravel(); w = ((hi - lo) / 2 * wg8[None, :]).ravel()
        out[:, i] += (j0r(k * r) * w / (k * k)) @ spl(np.log(k))
    return out[0], out[1]


def sommerfeld_far(spec, rho, k0, k1):
    """The integral of sommerfeld() for distances of many wavelengths (k1 rho > FAR, k1: largest wavenumber of the stack).

    sommerfeld() has two weaknesses there: its detour has a fixed number of points, too few for the oscillation of
    J0 and for poles as close as b = 1 / rho, and its tail is cut off at K, which leaves a ripple ~cos(K rho) that
    does not decay with rho as fast as the remainder itself. Here the number of points grows with rho and the tail
    ends in a smooth taper, whose error is exponentially small in K rho.
    """
    from scipy.special import j0 as j0r
    rho = np.asarray(rho, float)
    out = np.zeros((2, len(rho)), complex)
    ke, K = 1.2 * k1 + 0.5 * k0, 9 * k1
    (xg8, wg8), (xg20, wg20) = leggauss(8), leggauss(20)
    level = np.floor(np.log2(rho / rho.min())).astype(int)
    for l in np.unique(level):                       # one contour and one tail grid per octave of rho
        ids = np.flatnonzero(level == l); r = rho[ids]; top = r.max()
        npan = int((300 + 5 * top * ke) / 20) + 1; d = np.pi / npan
        t = (d * np.arange(npan)[:, None] + d * (xg20 + 1) / 2).ravel(); w = np.tile(wg20 * d / 2, npan)
        b = min(0.3 * k0, 1 / top)
        kr = ke / 2 * (1 - np.cos(t)) + 1j * b * np.sin(t)
        dk = ke / 2 * np.sin(t) + 1j * b * np.cos(t)
        R = np.array(spec(kr)) * (kr * dk * w)
        npan = int((K - ke) * top / np.pi) + 20; d = (K - ke) / npan
        k = (ke + d * np.arange(npan)[:, None] + d * (xg8 + 1) / 2).ravel(); w = np.tile(wg8 * d / 2, npan)
        u = np.clip((k - ke) / (K - ke), 1e-9, 1 - 1e-9)
        w = w / (1 + np.exp(np.clip(1 / (1 - u) - 1 / u, -600, 600)))
        T = np.array(spec(k + 0j)) * (k * w)
        for i in range(0, len(ids), 64):
            j = slice(i, i + 64)
            out[:, ids[j]] = R @ jv(0, kr[:, None] * r[j]) + T @ j0r(k[:, None] * r[j])
    return out[0], out[1]


FAR = 15.0         # k1 rho beyond which sommerfeld_far takes over
STEP = 0.4         # rad: largest step k1 d(rho) between two integrated distances (cubic splines in between)
TABLE_STEP = 0.05  # rad: largest step k1 d(rho) of the final table (linear interpolation in the matrix fill)
RHO0, NLOG = 1e-7, 3000   # first distance (m) and logarithmic entries of the final table


def table_grid(k1, rho_max):
    """Distances of the final table and the number of logarithmic ones: NLOG logarithmic steps up to rho_max. On boards
    of many wavelengths these get too long for the phase exp(-j k1 rho); from there on the steps are even."""
    rho_max = rho_max * 1.05 + 1e-4
    r = np.geomspace(RHO0, rho_max, NLOG)
    n = int(np.searchsorted(np.diff(r) * k1, TABLE_STEP)) + 1
    if n >= NLOG:
        return r, NLOG
    m = int(np.ceil((rho_max - r[n - 1]) * k1 / TABLE_STEP)) + 1
    return np.concatenate([r[:n - 1], np.linspace(r[n - 1], rho_max, m)]), n


def tabulate(G, k1, rho_max, k_table=None):
    """Fill the tables of a Green's function object G (tab_rho, remA, remq, totA, totq) for distances up to rho_max.

    G provides _remainder(rho), _spec(kr), k0 and the quasi-static images a_d, a_c, q_d, q_c. k1: largest wavenumber
    of the stack. k_table: wavenumber that sets the table's distances (default k1); tables that are used together, of
    several frequencies, need the same."""
    from scipy.interpolate import CubicSpline
    grid, _ = table_grid(k_table or k1, rho_max)
    rho_max = grid[-1]
    rc = np.geomspace(1e-6, rho_max, 160)
    n = int(np.searchsorted(np.diff(rc) * k1, STEP))       # beyond rc[n] the logarithmic steps are too long: even ones
    if n < len(rc) - 1:
        rc = np.concatenate([rc[:n], np.linspace(rc[n], rho_max, int(np.ceil((rho_max - rc[n]) * k1 / STEP)) + 1)])
    rc = np.concatenate([[0.0], rc])
    far = rc * k1 > FAR
    RA, Rq = G._remainder(rc[~far])
    if far.any():
        A, q = sommerfeld_far(G._spec, rc[far], G.k0, k1)
        RA = np.concatenate([RA, A * MU0 / (2 * np.pi)]); Rq = np.concatenate([Rq, q / (2 * np.pi * EPS0)])
    G.tab_rho = np.concatenate([[0.0], grid])
    # the remainder is smooth: cubic splines between the integrated distances
    G.remA = CubicSpline(rc, RA)(G.tab_rho); G.remq = CubicSpline(rc, Rq)(G.tab_rho)
    r = G.tab_rho[:, None]
    G.totA = np.sum(G.a_c / np.sqrt(r ** 2 + G.a_d ** 2 + 1e-300), axis=1) + G.remA
    G.totq = np.sum(G.q_c / np.sqrt(r ** 2 + G.q_d ** 2 + 1e-300), axis=1) + G.remq
    G._rc, G._RA, G._Rq = rc, RA, Rq


class SlabGreens:
    def __init__(self, f, eps_r, tand, h, rho_max, n_img_tol=1e-7, k_table=None):
        self.f, self.h = f, h
        self.w = 2 * np.pi * f
        self.k0 = self.w / C0
        self.er = eps_r * (1 - 1j * tand)
        self.k1 = self.k0 * np.sqrt(self.er)
        # quasi-static image series coefficients
        er = self.er
        K = (1 - er) / (1 + er)
        cq = 2 / (er + 1) / (4 * np.pi * EPS0)
        n = 1
        d, c = [0.0], [cq]
        while abs(K) ** (n - 1) > n_img_tol and n < 400:
            d.append(2 * n * h); c.append(cq * (K - 1) * K ** (n - 1)); n += 1
        self.q_d = np.array(d); self.q_c = np.array(c, complex)
        self.a_d = np.array([0.0, 2 * h]); self.a_c = np.array([1, -1], complex) * MU0 / (4 * np.pi)
        self._tabulate(rho_max, k_table)

    # spectral functions
    def _spec(self, kr):
        k0, k1, h, er = self.k0, self.k1, self.h, self.er
        u0 = np.sqrt(kr * kr - k0 * k0)
        u1 = np.sqrt(kr * kr - k1 * k1)
        x = u1 * h
        t = np.tanh(x)
        dte = u0 + u1 / t
        dtm = er * u0 + u1 * t
        FA = 1 / dte
        Fq = (u0 + u1 * t) / (dte * dtm)
        # quasi-static (k -> 0) counterparts
        e = np.exp(-2 * kr * h)
        FAqs = (1 - e) / (2 * kr)
        K = (1 - er) / (1 + er)
        Fqqs = (1 - e) / ((er + 1) * (1 - K * e)) / kr
        return FA - FAqs, Fq - Fqqs

    def _remainder(self, rho):
        """R_A(rho) = 1/(2pi) int (FA-FAqs) J0 kr dkr (times mu0), same for q (times 1/eps0)."""
        kr1 = abs(self.k1.real)
        A, q = sommerfeld(self._spec, rho, self.k0, 1.2 * kr1 + 0.5 * self.k0, 60 * kr1, 3000 * kr1 + 60 / self.h)
        return A * MU0 / (2 * np.pi), q / (2 * np.pi * EPS0)

    def _tabulate(self, rho_max, k_table=None):
        tabulate(self, abs(self.k1.real), rho_max, k_table)
        self.totA[0] = self.remA[0]; self.totq[0] = self.remq[0]  # rho=0 total is singular; never used

    def total(self, rho):
        r = np.asarray(rho)
        qsA = np.sum(self.a_c / np.sqrt(r[..., None] ** 2 + self.a_d ** 2), axis=-1)
        qsq = np.sum(self.q_c / np.sqrt(r[..., None] ** 2 + self.q_d ** 2), axis=-1)
        rA = np.interp(r, self.tab_rho, self.remA.real) + 1j * np.interp(r, self.tab_rho, self.remA.imag)
        rq = np.interp(r, self.tab_rho, self.remq.real) + 1j * np.interp(r, self.tab_rho, self.remq.imag)
        return qsA + rA, qsq + rq
