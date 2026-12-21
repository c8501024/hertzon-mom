"""Mixed-potential Green's functions of a layered stack over a ground plane, for horizontal currents on any interface.

Stack: ground plane at z = 0, dielectric layers bottom-up (thickness, eps_r, tan delta), air half-space on top.
Metal may sit on any interface above the ground (interface i is the top of layer i, i = 1..N).

Spectral domain: transmission-line Green's functions (Michalski-Zheng formulation C). With u_i = sqrt(kr^2 - k_i^2),
TE admittances are proportional to u_i, TM admittances to eps_i / u_i. For a unit shunt current at interface s,
v_h and v_e are the normalised voltages at interface o, and

    G_A^xx~ = mu0 * v_h,      eps0 * G_phi~ = (v_e + k0^2 v_h) / kr^2.

Quasi-static parts are removed in closed form:
  A:   exactly the direct term and the ground image (uniform mu), mu0/(4 pi) (1/R(|z-z'|) - 1/R(z+z')).
  phi: the static spectral function is expanded in powers of exp(-kr t_i) (a multivariate image series); every
       image with distance below d_max is extracted, sum c_n / (4 pi eps0 R(d_n)).
The smooth dynamic remainder is integrated numerically (Sommerfeld integral) and tabulated over rho.
For a single layer this reproduces greens.SlabGreens.
"""
import numpy as np
from scipy.special import jv
from numpy.polynomial.legendre import leggauss

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
C0 = 1 / np.sqrt(MU0 * EPS0)


class Stack:
    def __init__(self, layers):
        """layers: list of dicts {'h': thickness (m), 'er': eps_r, 'tand': loss tangent}, bottom (on ground) to top."""
        self.t = np.array([float(l['h']) for l in layers])
        self.er = np.array([float(l['er']) for l in layers])
        self.tand = np.array([float(l.get('tand', 0.0)) for l in layers])
        self.z = np.concatenate([[0.0], np.cumsum(self.t)])       # interface heights, z[0] = ground
        self.N = len(layers)

    @property
    def eps(self):
        return self.er * (1 - 1j * self.tand)

    @classmethod
    def single(cls, h, er, tand):
        return cls([{'h': h, 'er': er, 'tand': tand}])

    def interface(self, z, tol=1e-12):
        i = int(np.argmin(abs(self.z - z)))
        if abs(self.z[i] - z) > tol + 1e-9 * self.z[-1] or i == 0:
            raise ValueError(f'z = {z} is not a metal interface of the stack')
        return i

    # ---------------------------------------------------------------- spectral transmission-line Green's functions
    def tl_voltages(self, kr, k0, o, s):
        """Normalised (v_h, v_e) at interface o for a unit shunt current at interface s; kr array (complex ok).

        Normalisation: TE admittance u_i, TM admittance eps_i/u_i, so v_h has units 1/u and v_e units u.
        """
        kr = np.asarray(kr, complex)
        eps = self.eps
        u = [np.sqrt(kr * kr - k0 * k0 * e) for e in eps]                         # layers
        u0 = np.sqrt(kr * kr - k0 * k0)                                            # air
        out = []
        for mode in ('h', 'e'):
            Yc = [ui if mode == 'h' else e / ui for ui, e in zip(u, eps)]
            Ya = u0 if mode == 'h' else 1.0 / u0
            ex = [np.exp(-2 * ui * ti) for ui, ti in zip(u, self.t)]
            # admittance looking down from each interface (ground short)
            Yd = [None] * (self.N + 1)
            for i in range(1, self.N + 1):
                c, e2 = Yc[i - 1], ex[i - 1]
                if i == 1:
                    Yd[i] = c * (1 + e2) / (1 - e2)
                else:
                    G = (c - Yd[i - 1]) / (c + Yd[i - 1])
                    Yd[i] = c * (1 - G * e2) / (1 + G * e2)
            # admittance looking up from each interface (air on top)
            Yu = [None] * (self.N + 1)
            Yu[self.N] = Ya
            for i in range(self.N - 1, 0, -1):
                c, e2 = Yc[i], ex[i]                     # layer i+1 sits between interfaces i and i+1
                G = (c - Yu[i + 1]) / (c + Yu[i + 1])
                Yu[i] = c * (1 - G * e2) / (1 + G * e2)
            v = 1.0 / (Yu[s] + Yd[s])
            if o > s:
                for i in range(s + 1, o + 1):            # through layer i, from interface i-1 up to i
                    r = Yu[i] / Yc[i - 1]
                    v = v * 2 * np.exp(-u[i - 1] * self.t[i - 1]) / ((1 + r) + (1 - r) * ex[i - 1])
            elif o < s:
                for i in range(s, o, -1):                # through layer i, from interface i down to i-1
                    r = Yd[i - 1] / Yc[i - 1]
                    v = v * 2 * np.exp(-u[i - 1] * self.t[i - 1]) / ((1 + r) + (1 - r) * ex[i - 1])
            out.append(v)
        return out[0], out[1]

    # ---------------------------------------------------------------- static image series for the scalar potential
    def static_images(self, o, s, d_max=None, tol=1e-9, max_terms=400):
        """Static eps0*G_phi~ * kr = sum_n c_n exp(-kr d_n); returns (d_n, c_n) with d_n <= d_max.

        Series are kept as {distance: coefficient}: products of exp(-kr d) only add distances, so equal distances
        merge at every step and the expansion stays small.
        """
        if d_max is None:
            d_max = 8 * self.z[-1]
        t = self.t; eps = self.er * (1 - 1j * self.tand)
        nv = self.N; lim = d_max * 1.001; q = 1e-12

        def key(d):
            return round(d / q) * q

        def mul(a, b):
            r = {}
            for da, va in a.items():
                for db, vb in b.items():
                    d = da + db
                    if d > lim:
                        continue
                    k = key(d); r[k] = r.get(k, 0) + va * vb
            m = max((abs(v) for v in r.values()), default=0)
            return {k: v for k, v in r.items() if abs(v) > tol * 1e-3 * m}

        def add(a, b, sb=1.0):
            r = dict(a)
            for k, v in b.items():
                r[k] = r.get(k, 0) + sb * v
            return r

        def const(c):
            return {0.0: complex(c)}

        def mono(i, p, c=1.0):
            return {key(p * t[i]): complex(c)}

        def inv(a):
            c0 = a.get(0.0, 0)
            rest = {k: -v / c0 for k, v in a.items() if k != 0.0}
            out = const(1 / c0); term = const(1 / c0)
            for _ in range(int(d_max / t.min()) + 2):
                term = mul(term, rest)
                if not term:
                    break
                out = add(out, term)
            return out

        def lin(c, Y, e2):
            """c (1 - G e2) / (1 + G e2) with G = (c - Y) / (c + Y): input admittance of a line on load Y."""
            G = mul(add(c, Y, -1), inv(add(c, Y)))
            return mul(mul(c, add(const(1), mul(G, e2), -1)), inv(add(const(1), mul(G, e2))))

        # static TM: all u = kr, admittances eps_i (times 1/kr)
        Yc = [const(e) for e in eps]
        Yd = [None] * (nv + 1); Yu = [None] * (nv + 1)
        Yd[1] = mul(mul(Yc[0], add(const(1), mono(0, 2))), inv(add(const(1), mono(0, 2), -1)))
        for i in range(2, nv + 1):
            Yd[i] = lin(Yc[i - 1], Yd[i - 1], mono(i - 1, 2))
        Yu[nv] = const(1.0)
        for i in range(nv - 1, 0, -1):
            Yu[i] = lin(Yc[i], Yu[i + 1], mono(i, 2))
        v = inv(add(Yu[s], Yd[s]))
        steps = [(i, Yu[i]) for i in range(s + 1, o + 1)] if o > s else [(i, Yd[i - 1]) for i in range(s, o, -1)]
        for i, YL in steps:
            r = mul(YL, const(1 / eps[i - 1]))
            v = mul(v, mul(mono(i - 1, 1, 2.0), inv(add(add(const(1), r), mul(add(const(1), r, -1), mono(i - 1, 2))))))
        d = np.array(sorted(v)); c = np.array([v[x] for x in d], complex)
        keep = (d <= d_max) & (abs(c) > tol * abs(c).max())
        d, c = d[keep], c[keep]
        if len(d) > max_terms:
            idx = np.sort(np.argsort(-abs(c))[:max_terms]); d, c = d[idx], c[idx]
        return d, c


class LayeredGreens:
    """Tabulated Green's functions for one pair of metal interfaces (observer o, source s) at frequency f."""

    def __init__(self, stack, f, o, s, rho_max, images=None):
        self.stack, self.f, self.o, self.s = stack, f, o, s
        self.w = 2 * np.pi * f; self.k0 = self.w / C0
        zo, zs = stack.z[o], stack.z[s]
        self.a_d = np.array([abs(zo - zs), zo + zs]); self.a_c = np.array([1, -1], complex) * MU0 / (4 * np.pi)
        sd, sc = images if images is not None else stack.static_images(o, s)
        self._sd, self._sc = sd, sc
        self.q_d = sd; self.q_c = 2 * sc / (4 * np.pi * EPS0)
        self.dz = abs(zo - zs)
        self._tabulate(rho_max)

    def _spec(self, kr):
        st = self.stack; k0 = self.k0
        vh, ve = st.tl_voltages(kr, k0, self.o, self.s)
        zo, zs = st.z[self.o], st.z[self.s]
        vh_qs = (np.exp(-kr * abs(zo - zs)) - np.exp(-kr * (zo + zs))) / (2 * kr)
        RA = vh - vh_qs
        Rq = (ve + k0 * k0 * vh) / (kr * kr) - (np.exp(-np.outer(kr.ravel(), self._sd)) @ self._sc).reshape(kr.shape) / kr
        return RA, Rq

    def _remainder(self, rho):
        from scipy.special import j0 as j0r
        st = self.stack; k0 = self.k0
        kmaxr = k0 * np.sqrt(st.er.max())
        kmax_e = 1.2 * kmaxr + 0.5 * k0
        rho = np.asarray(rho, float)
        xg, wg = leggauss(300)
        t = (xg + 1) * np.pi / 2; wt = wg * np.pi / 2
        A = kmax_e / 2
        b = np.minimum(0.3 * k0, 1.0 / np.maximum(rho, 1e-9))[:, None]
        kr = A * (1 - np.cos(t))[None, :] + 1j * b * np.sin(t)[None, :]
        dk = A * np.sin(t)[None, :] + 1j * b * np.cos(t)[None, :]
        RA, Rq = self._spec(kr)
        jj = jv(0, kr * rho[:, None]) * kr * dk * wt[None, :]
        out_A = np.sum(RA * jj, 1); out_q = np.sum(Rq * jj, 1)
        tmin = st.t.min()
        Kglob = 3000 * kmaxr + 60 / tmin
        if self.dz > 0:
            Kglob = min(Kglob, max(60 * kmaxr, 40 / self.dz))
        xg8, wg8 = leggauss(8)
        for i, r in enumerate(rho):
            Ke = min(Kglob, max(60 * kmaxr, 3000 / max(r, 1e-12)))
            if Ke <= kmax_e:
                continue
            pw = min(np.pi / max(r, 1e-12), (Ke - kmax_e) / 40)
            npan = int(np.ceil((Ke - kmax_e) / pw))
            e = kmax_e + (Ke - kmax_e) * np.linspace(0, 1, npan + 1) ** (2 if r * Ke < 50 else 1)
            lo, hi = e[:-1, None], e[1:, None]
            k = ((lo + hi) / 2 + (hi - lo) / 2 * xg8[None, :]).ravel(); w = ((hi - lo) / 2 * wg8[None, :]).ravel()
            RA, Rq = self._spec(k + 0j)
            J = j0r(k * r) * k * w
            out_A[i] += RA @ J; out_q[i] += Rq @ J
        return out_A * MU0 / (2 * np.pi), out_q / (2 * np.pi * EPS0)

    def _tabulate(self, rho_max):
        rho_max = rho_max * 1.05 + 1e-4
        rc = np.concatenate([[0.0], np.geomspace(1e-6, rho_max, 160)])
        RA, Rq = self._remainder(rc)
        self.tab_rho = np.concatenate([[0.0], np.geomspace(1e-7, rho_max, 3000)])
        from scipy.interpolate import CubicSpline
        self.remA = CubicSpline(rc, RA)(self.tab_rho); self.remq = CubicSpline(rc, Rq)(self.tab_rho)
        r = self.tab_rho[:, None]
        qsA = np.sum(self.a_c / np.sqrt(r ** 2 + self.a_d ** 2 + 1e-300), axis=1)
        qsq = np.sum(self.q_c / np.sqrt(r ** 2 + self.q_d ** 2 + 1e-300), axis=1)
        self.totA = qsA + self.remA; self.totq = qsq + self.remq
        if self.dz == 0:
            self.totA[0] = self.remA[0]; self.totq[0] = self.remq[0]
        self._rc, self._RA, self._Rq = rc, RA, Rq

    def total(self, rho):
        r = np.asarray(rho)
        qsA = np.sum(self.a_c / np.sqrt(r[..., None] ** 2 + self.a_d ** 2), axis=-1)
        qsq = np.sum(self.q_c / np.sqrt(r[..., None] ** 2 + self.q_d ** 2), axis=-1)
        rA = np.interp(r, self.tab_rho, self.remA.real) + 1j * np.interp(r, self.tab_rho, self.remA.imag)
        rq = np.interp(r, self.tab_rho, self.remq.real) + 1j * np.interp(r, self.tab_rho, self.remq.imag)
        return qsA + rA, qsq + rq
