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


class SlabGreens:
    def __init__(self, f, eps_r, tand, h, rho_max, n_img_tol=1e-7):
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
        self._tabulate(rho_max)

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

    def _tabulate(self, rho_max):
        rho_max = rho_max * 1.05 + 1e-4
        rc = np.concatenate([[0.0], np.geomspace(1e-6, rho_max, 160)])
        RA, Rq = self._remainder(rc)
        self.tab_rho = np.concatenate([[0.0], np.geomspace(1e-7, rho_max, 3000)])
        # remainder is smooth: interpolate in rho with cubic on the coarse grid
        from scipy.interpolate import CubicSpline
        sA = CubicSpline(rc, RA); sq = CubicSpline(rc, Rq)
        self.remA = sA(self.tab_rho); self.remq = sq(self.tab_rho)
        r = self.tab_rho[:, None]
        qsA = np.sum(self.a_c / np.sqrt(r ** 2 + self.a_d ** 2 + 1e-300), axis=1)
        qsq = np.sum(self.q_c / np.sqrt(r ** 2 + self.q_d ** 2 + 1e-300), axis=1)
        self.totA = qsA + self.remA; self.totq = qsq + self.remq
        self.totA[0] = self.remA[0]; self.totq[0] = self.remq[0]  # rho=0 total is singular; never used
        self._rc, self._RA, self._Rq = rc, RA, Rq

    def total(self, rho):
        r = np.asarray(rho)
        qsA = np.sum(self.a_c / np.sqrt(r[..., None] ** 2 + self.a_d ** 2), axis=-1)
        qsq = np.sum(self.q_c / np.sqrt(r[..., None] ** 2 + self.q_d ** 2), axis=-1)
        rA = np.interp(r, self.tab_rho, self.remA.real) + 1j * np.interp(r, self.tab_rho, self.remA.imag)
        rq = np.interp(r, self.tab_rho, self.remq.real) + 1j * np.interp(r, self.tab_rho, self.remq.imag)
        return qsA + rA, qsq + rq
