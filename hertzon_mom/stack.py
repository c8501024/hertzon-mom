"""Mixed-potential Green's functions of a layered stack over a ground plane, for horizontal currents on any interface.

Stack: ground plane at z = 0, dielectric layers bottom-up (thickness, eps_r, tan delta), air half-space on top
or a top ground plane; further solid ground planes may sit on inner interfaces. Metal may sit on any other
interface (interface i is the top of layer i, i = 1..N).

Spectral domain: transmission-line Green's functions (Michalski-Zheng formulation C). With u_i = sqrt(kr^2 - k_i^2),
TE admittances are proportional to u_i, TM admittances to eps_i / u_i. For a unit shunt current at interface s,
v_h and v_e are the normalised voltages at interface o, and

    G_A^xx~ = mu0 * v_h,      eps0 * G_phi~ = (v_e + k0^2 v_h) / kr^2.

Quasi-static parts are removed in closed form: the static spectral functions of both potentials are expanded in
powers of exp(-kr t_i) (image series); every image with distance below d_max is extracted, sum c_n / R(d_n).
With only the bottom ground this is exactly the direct term and the ground image for A.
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
    def __init__(self, layers, planes=()):
        """layers: list of dicts {'h': thickness (m), 'er': eps_r, 'tand': loss tangent}, bottom (on ground) to top.
        planes: further interfaces that are solid, unbroken ground planes (infinite PEC), e.g. [N] for a top cover
        (stripline) or an inner reference plane. Interface 0 (z = 0) is always ground; above the top is air unless N
        is a plane. Metal on different sides of a plane does not couple."""
        self.t = np.array([float(l['h']) for l in layers])
        self.er = np.array([float(l['er']) for l in layers])
        self.tand = np.array([float(l.get('tand', 0.0)) for l in layers])
        self.z = np.concatenate([[0.0], np.cumsum(self.t)])       # interface heights, z[0] = ground
        self.N = len(layers)
        self.planes = sorted(set([0] + [int(p) for p in planes]))
        if any(p < 0 or p > self.N for p in self.planes):
            raise ValueError('ground planes must be on interfaces 0..N')
        self.covered = self.N in self.planes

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

    def compartment(self, s):
        """(lower plane, upper plane or None for air) enclosing metal interface s."""
        if s in self.planes:
            raise ValueError(f'interface {s} is a ground plane, not a metal layer')
        lo = max(p for p in self.planes if p < s)
        hi = [p for p in self.planes if p > s]
        return lo, (hi[0] if hi else None)

    def plane_below(self, s):
        return self.compartment(s)[0]

    # ---------------------------------------------------------------- transmission-line recursion (generic algebra)
    def _tl(self, o, s, Yc, Ya, ex, half, ops):
        """Voltage at interface o for a unit shunt current at s, in reflection-coefficient form (numerically stable
        also as an image series: every denominator is 1 - (something with reflection coefficients below 1)).

        Yc[j]: characteristic admittance of layer j (0-based, between interfaces j and j+1), Ya: air admittance,
        ex[j] = exp(-2 u_j t_j), half[j] = exp(-u_j t_j). ops = (add, sub, mul, inv, const). Reflections are in
        admittance form: Y = Yc (1 + R) / (1 - R); a ground plane has R = +1.
        """
        add, sub, mul, inv, const = ops
        lo, hi = self.compartment(s)
        if o <= lo or (hi is not None and o >= hi):
            return None                                           # separated by a ground plane
        top = self.N if hi is None else hi

        def kk(a, b):                                             # (a - b) / (a + b)
            return mul(sub(a, b), inv(add(a, b)))

        def refl(k, R):                                           # (k + R) / (1 + k R)
            return mul(add(k, R), inv(add(const(1), mul(k, R))))
        # looking down, at the bottom (rb) and at the top (Rd = rb * ex) of each layer j in the compartment
        rb, Rd = {}, {}
        for j in range(lo, top):
            rb[j] = const(1.0) if j == lo else refl(kk(Yc[j - 1], Yc[j]), Rd[j - 1])
            Rd[j] = mul(rb[j], ex[j])
        # looking up, at the top (rt) and at the bottom (Ru = rt * ex) of each layer j
        rt, Ru = {}, {}
        for j in range(top - 1, lo - 1, -1):
            if j == top - 1:
                rt[j] = const(1.0) if hi is not None else kk(Ya, Yc[j])
            else:
                rt[j] = refl(kk(Yc[j + 1], Yc[j]), Ru[j + 1])
            Ru[j] = mul(rt[j], ex[j])
        a, R_d = Yc[s - 1], Rd[s - 1]
        if s == top:                                              # air directly above (hi is None here)
            b, R_u = Ya, const(0.0)
        else:
            b, R_u = Yc[s], Ru[s]
        K = kk(a, b)
        X = sub(mul(R_d, R_u), mul(K, sub(R_d, R_u)))
        v = mul(mul(sub(const(1), R_d), sub(const(1), R_u)), inv(mul(add(a, b), sub(const(1), X))))
        if o > s:
            for j in range(s, o):                                 # up through layer j
                v = mul(v, mul(mul(half[j], sub(const(1), rt[j])), inv(sub(const(1), Ru[j]))))
        elif o < s:
            for j in range(s - 1, o - 1, -1):                     # down through layer j
                v = mul(v, mul(mul(half[j], sub(const(1), rb[j])), inv(sub(const(1), Rd[j]))))
        return v

    def tl_voltages(self, kr, k0, o, s):
        """Normalised (v_h, v_e) at interface o for a unit shunt current at interface s; kr array (complex ok).

        Normalisation: TE admittance u_i, TM admittance eps_i/u_i, so v_h has units 1/u and v_e units u.
        Zero if a ground plane separates o and s.
        """
        kr = np.asarray(kr, complex)
        eps = self.eps
        u = [np.sqrt(kr * kr - k0 * k0 * e) for e in eps]
        u0 = np.sqrt(kr * kr - k0 * k0)
        ex = [np.exp(-2 * ui * ti) for ui, ti in zip(u, self.t)]
        half = [np.exp(-ui * ti) for ui, ti in zip(u, self.t)]
        ops = (lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a: 1.0 / a, lambda c: c)
        out = []
        for mode in ('h', 'e'):
            Yc = [ui if mode == 'h' else e / ui for ui, e in zip(u, eps)]
            Ya = u0 if mode == 'h' else 1.0 / u0
            v = self._tl(o, s, Yc, Ya, ex, half, ops)
            out.append(np.zeros_like(kr) if v is None else v)
        return out[0], out[1]

    # ---------------------------------------------------------------- static image series (both potentials)
    def static_images(self, o, s, mode='e', d_max=None, tol=1e-9, max_terms=400):
        """Static spectral function times kr as an image series sum_n c_n exp(-kr d_n), d_n <= d_max.

        mode 'e': eps0 * G_phi~ * kr (scalar potential); mode 'h': G_A~ * kr / mu0 (vector potential).
        Series are kept as {distance: coefficient}: products of exp(-kr d) only add distances, so equal distances
        merge at every step and the expansion stays small.
        """
        if d_max is None:
            d_max = 40 * self.z[-1]
        t = self.t; eps = self.eps
        lim = d_max * 1.001; q = 1e-12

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
            return {k: v for k, v in r.items() if abs(v) > 1e-14}

        def add(a, b, sb=1.0):
            r = dict(a)
            for k, v in b.items():
                r[k] = r.get(k, 0) + sb * v
            return r

        def const(c):
            return {0.0: complex(c)}

        def inv(a):
            c0 = a.get(0.0, 0)
            rest = {k: -v / c0 for k, v in a.items() if k != 0.0 and abs(v) > 1e-14}
            out = const(1 / c0); term = const(1 / c0)
            for _ in range(int(d_max / t.min()) + 2):
                term = mul(term, rest)
                if not term:
                    break
                out = add(out, term)
            return out
        ops = (add, lambda a, b: add(a, b, -1.0), mul, inv, const)
        ex = [{key(2 * ti): 1.0 + 0j} for ti in t]; half = [{key(ti): 1.0 + 0j} for ti in t]
        Yc = [const(1.0) if mode == 'h' else const(e) for e in eps]
        v = self._tl(o, s, Yc, const(1.0), ex, half, ops)
        if v is None:
            return np.zeros(0), np.zeros(0, complex)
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
        if images is None:
            images = (stack.static_images(o, s, 'h'), stack.static_images(o, s, 'e'))
        (self._ad, self._ac), (self._sd, self._sc) = images
        self.a_d = self._ad; self.a_c = MU0 * 2 * self._ac / (4 * np.pi)
        self.q_d = self._sd; self.q_c = 2 * self._sc / (4 * np.pi * EPS0)
        self.dz = abs(zo - zs)
        self._tabulate(rho_max)

    def _spec(self, kr):
        st = self.stack; k0 = self.k0
        vh, ve = st.tl_voltages(kr, k0, self.o, self.s)
        vh_qs = (np.exp(-np.outer(kr.ravel(), self._ad)) @ self._ac).reshape(kr.shape) / kr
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


def _F2(u, a):
    """Second antiderivative of ln(u^2 + a^2) (even in u)."""
    u = np.abs(u)
    return 2 * a * u * np.arctan(u / a) - 1.5 * u * u + 0.5 * (u * u - a * a) * np.log(u * u + a * a)


def _G2(u):
    """Second antiderivative of ln(u^2) = 2 ln|u| (even in u)."""
    u = np.abs(u)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(u > 0, u * u * (np.log(np.where(u > 0, u, 1)) - 1.5), 0.0)


def _cells2(F, a1, b1, a2, b2):
    """int_{a1}^{b1} int_{a2}^{b2} f(x - x') dx' dx from the second antiderivative F of f."""
    return -(F(b1 - b2) - F(b1 - a2) - F(a1 - b2) + F(a1 - a2))


def strip_capacitance(stack, s, w, eps=None, n=60):
    """Static capacitance per unit length (F/m) of a zero-thickness strip of width w on interface s against the
    ground planes of its compartment, by a spectral-domain Galerkin solution with pulse charge cells (cosine-spaced
    towards the edges). eps: optional permittivities replacing the stack's (e.g. all ones for the air line)."""
    st = stack if eps is None else Stack([{'h': t, 'er': e} for t, e in zip(stack.t, eps)], planes=stack.planes[1:])
    xe = -w / 2 * np.cos(np.pi * np.arange(n + 1) / n); A, B = xe[:-1], xe[1:]
    lo, hi = st.compartment(s)
    ea = st.er[s - 1]; eb = 1.0 if s == st.N else st.er[s]
    cinf = 1.0 / (ea + eb)                           # eps0 * phi~ -> cinf / k for large k
    tmin = st.t[lo:(hi if hi is not None else st.N)].min()
    a = 2 * tmin
    # analytic part: cinf (1 - exp(-a k)) / k  <->  cinf / (2 pi) * ln(1 + a^2 / x^2)
    Ai, Bi, Aj, Bj = A[:, None], B[:, None], A[None, :], B[None, :]
    P = cinf / (2 * np.pi) * (_cells2(lambda u: _F2(u, a), Ai, Bi, Aj, Bj) - _cells2(_G2, Ai, Bi, Aj, Bj))
    # smooth spectral remainder, decays like exp(-a k)
    K = 60 / a; xg, wg = np.polynomial.legendre.leggauss(16)
    npan = int(np.ceil(K * w / np.pi)) + 40
    e = K * np.linspace(0, 1, npan + 1) ** 2
    k = ((e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * xg).ravel()
    wk = ((e[1:, None] - e[:-1, None]) / 2 * wg).ravel()
    _, ve = st.tl_voltages(k + 0j, 0.0, s, s)
    R = (ve / k ** 2).real - cinf * (1 - np.exp(-a * k)) / k
    Fk = (np.exp(-1j * np.outer(A, k)) - np.exp(-1j * np.outer(B, k))) / (1j * k)
    P += ((Fk * (R * wk)) @ Fk.conj().T).real / np.pi
    q = np.linalg.solve(P, B - A)                    # potential 1 V (times eps0) on every cell
    return EPS0 * np.sum(q * (B - A))


def line_params(stack, s, w):
    """Quasi-TEM parameters of a strip of width w on interface s: (Z_air, eps_eff_static, Zc_static)."""
    C = strip_capacitance(stack, s, w); C0 = strip_capacitance(stack, s, w, eps=np.ones(stack.N))
    z_air = np.sqrt(MU0 * EPS0) / C0                  # Z = 1 / (c0 C0) for the air-filled line
    return z_air, C / C0, z_air / np.sqrt(C / C0)
