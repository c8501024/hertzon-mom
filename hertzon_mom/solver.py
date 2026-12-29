"""Model set-up, port extraction and frequency sweeps: geometry JSON -> S-parameters at the port reference planes."""
import json, os, time
import numpy as np
import scipy.linalg as sla
from shapely.geometry import shape
from .greens import SlabGreens, table_grid, MU0, EPS0, C0
from .stack import Stack, LayeredGreens, line_params
from . import mesh as M
from . import integrals as F


def zc_hj(w, h, er):
    """Hammerstad-Jensen static microstrip impedance (zero thickness)."""
    u = w / h
    a = 1 + np.log((u**4 + (u / 52)**2) / (u**4 + 0.432)) / 49 + np.log(1 + (u / 18.1)**3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3))**0.053
    ee = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u)**(-a * b)
    fu = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u)**0.7528)
    z01 = 60 * np.log(fu / u + np.sqrt(1 + (2 / u)**2))
    return z01 / np.sqrt(ee), ee


def z_air(w, h):
    """Hammerstad-Jensen impedance of a zero-thickness strip of width w at height h over ground, in air."""
    u = w / h
    fu = 6 + (2 * np.pi - 6) * np.exp(-(30.666 / u)**0.7528)
    return 60 * np.log(fu / u + np.sqrt(1 + (2 / u)**2))


def _vseg(rho, a1, b1, a2, b2):
    """int_{a1}^{b1} int_{a2}^{b2} dz dz' / sqrt(rho^2 + (z - z')^2) for parallel vertical segments."""
    def P(u):
        return u * np.arcsinh(u / rho) - np.sqrt(u * u + rho * rho)
    return P(b1 - a2) + P(a1 - b2) - P(b1 - b2) - P(a1 - a2)


def via_wall_inductance(mesh, zr, ngauss=4, planes=None, nimg=20):
    """Partial inductance between the vertical via-wall strips (uniform current density 1 A/m along each strip).

    zr (nv, 2): bottom and top height of each strip (a scalar h means 0..h for all). planes: (z_low, z_high or None)
    of the ground planes around the vias; default the ground at z = 0 and air above. Vertical currents between
    ground planes: the source plus its images (same direction, mirrored in z; a periodic series with a top plane).
    The dielectrics do not change mu, and a uniform vertical current carries no charge along its length, so this is
    its only term; the coupling to horizontal currents is neglected.
    """
    ve = mesh.via_edges; a = mesh.nodes[mesh.edge_nodes[ve, 0]]; b = mesh.nodes[mesh.edge_nodes[ve, 1]]
    ell = np.linalg.norm(b - a, axis=1)
    if np.isscalar(zr):
        zr = np.tile([0.0, zr], (len(ve), 1))
    zl, zu = planes if planes is not None else (0.0, None)
    xg, wg = np.polynomial.legendre.leggauss(ngauss); t = (xg + 1) / 2; wg = wg / 2
    pts = a[:, None, :] + t[None, :, None] * (b - a)[:, None, :]          # (nv, ng, 2)
    wts = wg[None, :] * ell[:, None]
    d = pts[:, None, :, None, :] - pts[None, :, None, :, :]                 # (nv, nv, ng, ng, 2)
    rho = np.sqrt(np.sum(d ** 2, -1) + (ell[:, None, None, None] * ell[None, :, None, None]) / 16)
    lo1, hi1 = zr[:, 0][:, None, None, None], zr[:, 1][:, None, None, None]
    lo2, hi2 = zr[:, 0][None, :, None, None], zr[:, 1][None, :, None, None]
    shifts = [0.0] if zu is None else [2 * n * (zu - zl) for n in range(-nimg, nimg + 1)]
    K = 0
    for sh in shifts:
        K = K + _vseg(rho, lo1, hi1, lo2 + sh, hi2 + sh) + _vseg(rho, lo1, hi1, 2 * zl - hi2 + sh, 2 * zl - lo2 + sh)
    return MU0 / (4 * np.pi) * np.einsum('mk,nl,mnkl->mn', wts, wts, K)


def via_ppw_geometry(mesh, zr, stack, planes):
    """Between two ground planes a vertical current radiates into the parallel-plate (TM0) mode, which the static
    image series of via_wall_inductance leaves out. Its resistive part between via-wall strips m, n is
    omega mu0 he_m he_n / (4 b) J0(k rho_mn) per unit strip current, with he the strip height weighted by
    E_z ~ 1/eps_r (he = h in a homogeneous filling) and k = k0 sqrt(b / int dz/eps_r). Returns (c, rho, kfac):
    c_mn = mu0 he_m he_n l_m l_n / (4 b) (l: strip widths), so R_mn = omega c_mn J0(k0 kfac rho_mn)."""
    zl, zu = planes
    ve = mesh.via_edges; a = mesh.nodes[mesh.edge_nodes[ve, 0]]; b = mesh.nodes[mesh.edge_nodes[ve, 1]]
    ell = np.linalg.norm(b - a, axis=1); cen = (a + b) / 2

    def inv_eps(z0, z1):
        lo = np.clip(stack.z[:-1], z0, z1); hi = np.clip(stack.z[1:], z0, z1)
        return np.sum((hi - lo) / stack.er)
    bh = zu - zl; B = inv_eps(zl, zu)
    he = np.array([bh * inv_eps(z0, z1) / B for z0, z1 in zr])
    rho = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=-1)
    c = MU0 * np.outer(he * ell, he * ell) / (4 * bh)
    return c, rho, np.sqrt(bh / B)


class Model:
    """MoM model of planar metal on a grounded dielectric stack.

    Single layer: geo = {'h', 'polys', 'ports', ['vias']} with eps_r, tand given here.
    Multilayer: geo = {'stack': [{'h', 'er', 'tand'}, ...] (bottom-up on the ground plane),
                       'layers': [{'name', 'interface' (1 = top of the first dielectric, ...), 'polys'}],
                       'ports': [{..., 'layer': name}], 'vias': [{'x', 'y', 'r', 'n', 'from': name, 'to': name or 'ground'}]}
    """

    def __init__(self, geo, eps_r=None, tand=None, sigma=None, feed_len=None, edge_cell=None, max_cell=None, fmax=None, fmin=None,
                 gap_width=None, gap_cell=None, gap_growth=None, mesh_level='fast'):
        g = json.load(open(geo)) if isinstance(geo, str) else geo
        self.sigma = sigma; self.fmax = fmax
        self.ports = g['ports']
        if 'stack' in g:
            self.stack = Stack(g['stack'], planes=g.get('planes', ()))
            layers = g['layers']
            self.legacy = False
        else:
            h = g['h'] if 'h' in g else g['h_mm']
            self.stack = Stack.single(h, eps_r, tand)
            layers = [{'name': 'top', 'interface': 1, 'polys': g['polys']}]
            self.legacy = True
        st = self.stack
        self.layer_names = [l['name'] for l in layers]
        self.layer_if = np.array([int(l['interface']) if 'interface' in l else st.interface(l['z']) for l in layers])
        for li in self.layer_if:
            st.compartment(li)                     # raises if a metal layer sits on a ground plane
        if len(set(self.layer_if)) != len(self.layer_if):
            raise ValueError('two metal layers on the same interface')
        for p in self.ports:
            p['_layer'] = self.layer_names.index(p['layer']) if 'layer' in p else 0
        self._zc = None if self.legacy else np.array([line_params(st, self.layer_if[p['_layer']], p['width'])[2] for p in self.ports])
        # legacy attributes (single layer); for stacks: smallest dielectric thickness / largest eps for sizing
        # sizing: dielectric layers that touch a metal layer, and all layers of the compartments that hold metal
        near = set(); comp = set()
        for li in self.layer_if:
            lo, hi = st.compartment(li); near.add(li - 1)
            if li < st.N and li not in st.planes: near.add(li)
            comp.update(range(lo, hi if hi is not None else st.N))
        self.h = float(st.t[sorted(near)].min()); self._er_comp = float(st.er[sorted(comp)].max())
        if self.legacy:
            self.er, self.tand = eps_r, tand
        else:
            self.er, self.tand = self._er_comp, 0.0
        from shapely.ops import unary_union
        lay_polys = [[shape(p) for p in l['polys']] for l in layers]
        self.board_layers = [unary_union(lp) for lp in lay_polys]
        self.board = self.board_layers[0] if self.legacy else unary_union(self.board_layers)
        wmin = min(p['width'] for p in self.ports)
        er_max = self._er_comp
        lam_g = 3e8 / fmax / np.sqrt((er_max + 1) / 2)
        self.edge_cell = edge_cell or min(wmin / 3, 3 * self.h)
        self.max_cell = max_cell or lam_g / 15
        self.feed_len = feed_len or max(10 * wmin, 0.35 * 3e8 / (fmin or fmax) / np.sqrt(er_max))
        t = time.time()
        if mesh_level == 'accurate' and gap_width is None:
            # refine only along copper edges facing slots narrower than 3 h (measured: converged band edges at ~1/3 of
            # the unknowns of a global refinement)
            gap_width, gap_cell, gap_growth = 3 * self.h, 0.4 * self.edge_cell, 2 * self.edge_cell
        elif mesh_level not in ('fast', 'accurate'):
            raise ValueError("mesh_level must be 'fast' or 'accurate'")
        self.mesh_level = mesh_level
        # vias: (dict, upper layer index, lower layer index or -1)
        vias = []
        for v in g.get('vias') or []:
            a = self.layer_names.index(v['from']) if 'from' in v else 0
            b = v.get('to', 'ground'); b = -1 if b == 'ground' else self.layer_names.index(b)
            if b >= 0 and self.layer_if[b] > self.layer_if[a]:
                a, b = b, a
            if b >= 0 and st.compartment(self.layer_if[a]) != st.compartment(self.layer_if[b]):
                raise ValueError('a via cannot pass through a solid ground plane (use an antipad layer instead)')
            vias.append((v, a, b))
        meshes = []
        for li in range(len(layers)):
            pk = [k for k, p in enumerate(self.ports) if p['_layer'] == li]
            vl = [v for v, a, b in vias if li in (a, b)]
            mi = M.build(lay_polys[li], [self.ports[k] for k in pk], self.feed_len, 0.4 * wmin, self.edge_cell, self.max_cell,
                         gap_width=gap_width, gap_cell=gap_cell, gap_growth=gap_growth, vias=vl, attach=False)
            meshes.append((mi, pk))
        if len(meshes) == 1:
            m = meshes[0][0]
        else:
            m = M.merge([mi for mi, _ in meshes])
        # gaps back into global port order
        order = [k for _, pk in meshes for k in pk]
        m.gaps = [m.gaps[order.index(k)] for k in range(len(self.ports))]
        if vias:
            m.attach_vias([(M.via_polygon(v), a, b) for v, a, b in vias])
        self.mesh = m
        self.t_mesh = time.time() - t
        self.P = m.nodes[m.tris].astype(float)
        b = m.outline.bounds; self.rmax = np.hypot(b[2] - b[0], b[3] - b[1])
        self.gap = [m.gap_edges(k, layer=p['_layer']) for k, p in enumerate(self.ports)]
        self.G = F.gram(m) if sigma else None
        if len(m.via_edges):
            comp = set(st.compartment(self.layer_if[a]) for _, a, _ in vias)
            if len(comp) > 1:
                raise ValueError('vias in different ground-plane compartments are not supported yet')
            zl, zu = [st.z[c] if c is not None else None for c in comp.pop()]
            zt = st.z[self.layer_if[[vias[k][1] for k in m.via_of_edge]]]
            zb = np.array([st.z[self.layer_if[vias[k][2]]] if vias[k][2] >= 0 else zl for k in m.via_of_edge])
            self.Lv = via_wall_inductance(m, np.c_[zb, zt], planes=(zl, zu))
            self.Rv = via_ppw_geometry(m, np.c_[zb, zt], st, (zl, zu)) if zu is not None else None
        else:
            self.Lv = None; self.Rv = None
        t = time.time()
        # layer pairs (symmetric Green's functions): pid[la, lb]
        nl = len(layers); self.pairs = []; self.pid = np.zeros((nl, nl), np.int64)
        for la in range(nl):
            for lb in range(la, nl):
                self.pid[la, lb] = self.pid[lb, la] = len(self.pairs); self.pairs.append((la, lb))
        self._qs_consts()
        self.near_fac = 3.0
        self.ptr, self.qidx = F.near_pairs(m.cent, m.diam, self.near_fac)
        self.PAn, self.PQn = F.near_qs(self.P, m.area, m.cent, m.diam, F.Q7, F.W7, m.lay, self.pid, self.a_n, self.a_d, self.a_c,
                                       self.q_n, self.q_d, self.q_c, self.near_fac, self.ptr, self.qidx)
        self.PAn, self.PQn = F.symmetric_near(self.ptr, self.qidx, self.PAn, self.PQn)
        self._order, self._start = F.color_triangles(m.tedge, m.Ne, F.nb.get_num_threads())
        self.t_pre = time.time() - t
        self._sampling()

    def _qs_consts(self):
        """Quasi-static image terms per layer pair (closed-form series for one layer)."""
        st = self.stack; npair = len(self.pairs)
        ad, ac, qd, qc = [], [], [], []
        self._images = []
        for k, (la, lb) in enumerate(self.pairs):
            o, s_ = self.layer_if[la], self.layer_if[lb]
            if self.legacy:
                h = st.t[0]
                er = st.eps[0]; K = (1 - er) / (1 + er); cq = 2 / (er + 1) / (4 * np.pi * EPS0)
                d, c = [0.0], [cq]; n = 1
                while abs(K) ** (n - 1) > 1e-7 and n < 400:
                    d.append(2 * n * h); c.append(cq * (K - 1) * K ** (n - 1)); n += 1
                ad.append(np.array([0.0, 2 * h])); ac.append(np.array([1, -1], complex) * MU0 / (4 * np.pi))
                qd.append(np.array(d)); qc.append(np.array(c, complex))
                self._images.append(None)
            else:
                im = (st.static_images(o, s_, 'h'), st.static_images(o, s_, 'e'))
                self._images.append(im)
                ad.append(im[0][0]); ac.append(MU0 * 2 * im[0][1] / (4 * np.pi))
                qd.append(im[1][0]); qc.append(2 * im[1][1] / (4 * np.pi * EPS0))

        def pack(D, C):
            n = np.array([len(d) for d in D], np.int64); Mx = max(1, n.max())
            Dp = np.zeros((npair, Mx)); Cp = np.zeros((npair, Mx), complex)
            for k in range(npair):
                Dp[k, :n[k]] = D[k]; Cp[k, :n[k]] = C[k]
            return n, Dp, Cp
        self.a_n, self.a_d, self.a_c = pack(ad, ac)
        self.q_n, self.q_d, self.q_c = pack(qd, qc)

    def greens(self, f):
        """Tabulated Green's functions for every layer pair at f."""
        return [self._greens_pair(f, k) for k in range(len(self.pairs))]

    def _k_table(self, fmax):
        """Wavenumber that sets the distances of the Green's tables: at least that of the model's fmax, so that all
        fills of a sweep use the same ones."""
        return 2 * np.pi * max(fmax, self.fmax or 0) / C0 * np.sqrt(self.stack.er.max())

    def _greens_pair(self, f, k, k_table=None):
        k_table = k_table or self._k_table(f)
        la, lb = self.pairs[k]
        if self.legacy:
            return SlabGreens(f, self.er, self.tand, self.h, self.rmax, k_table=k_table)
        return LayeredGreens(self.stack, f, self.layer_if[la], self.layer_if[lb], self.rmax, images=self._images[k],
                             k_table=k_table)

    def port_zc(self, f, gam):
        """Line impedance of each port's feed line. Single layer: closed-form microstrip (frequency independent).
        Stack: static quasi-TEM Zc = 1 / (c0 sqrt(C C_air)) from a 2D solution of the line cross-section in the stack
        (microstrip, embedded line, stripline, line over an inner plane); equals the closed form for microstrip."""
        if self.legacy:
            return np.array([zc_hj(p['width'], self.h, self.er)[0] for p in self.ports])
        return self._zc.copy()

    def _sampling(self):
        """Sparse matrices that map RWG coefficients to the inward line current at the fit cuts of each port."""
        from scipy.sparse import csr_matrix
        m = self.mesh; self.samp = []
        for k, p in enumerate(self.ports):
            on = np.where(m.lay == p['_layer'])[0]; Pn = m.nodes[m.tris[on]]
            li = self.layer_if[p['_layer']]
            hp = self.stack.z[li] - self.stack.z[self.stack.plane_below(li)]
            w = p['width']; mg = max(3 * w, 6 * hp); sg = self.feed_len - 0.4 * w
            s = np.linspace(mg, sg - mg, 41); u = (np.arange(60) + 0.5) / 60 - 0.5
            rows, cols, vals = [], [], []
            for a, si in enumerate(s):
                pts = np.array(p['ref'])[None, :] + p['d'][None, :] * si + p['t'][None, :] * (u[:, None] * w)
                for r in pts:
                    d = Pn - r
                    c0 = d[:, 1, 0] * d[:, 2, 1] - d[:, 1, 1] * d[:, 2, 0]
                    c1 = d[:, 2, 0] * d[:, 0, 1] - d[:, 2, 1] * d[:, 0, 0]
                    c2 = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
                    tl = np.where((c0 >= -1e-18) & (c1 >= -1e-18) & (c2 >= -1e-18))[0][0]; t = on[tl]
                    for i in range(3):
                        e = m.tedge[t, i]
                        if e < 0: continue
                        fvec = m.tsign[t, i] * m.elen[e] / (2 * m.area[t]) * (r - Pn[tl, i])
                        rows.append(a); cols.append(e); vals.append(fvec @ (-p['d']) * w / 60)
            self.samp.append((-s, csr_matrix((vals, (rows, cols)), shape=(len(s), m.Ne))))

    def assemble(self, f, far_fac=8.0):
        """Full impedance matrix Z(f) (incl. surface impedance and via inductance), symmetric."""
        return self.assemble_many([f], far_fac)[0]

    def assemble_many(self, fs, far_fac=8.0):
        """Z at several frequencies, (len(fs), Ne, Ne): the pairs of triangles are visited once for all of them."""
        from concurrent.futures import ThreadPoolExecutor
        m = self.mesh; fs = [float(f) for f in fs]; nl = len(self.pairs)
        kt = self._k_table(max(fs)); jobs = [(f, k, kt) for f in fs for k in range(nl)]
        with ThreadPoolExecutor(max(1, min(len(jobs), F.nb.get_num_threads()))) as ex:
            gs = list(ex.map(lambda a: self._greens_pair(*a), jobs))
        r, n = table_grid(kt, self.rmax)
        grid = (np.log(r[0]), np.log(r[1] / r[0]), n, r[n - 1], r[-1] - r[-2])

        def table(A, q, sel):                                      # (npair, [ntab,] nf, 2)
            t = np.array([[[getattr(gs[i * nl + k], a)[sel] for a in (A, q)] for i in range(len(fs))] for k in range(nl)])
            return np.ascontiguousarray(np.moveaxis(t, -1, 1) if t.ndim == 4 else t)
        w = 2 * np.pi * np.array(fs)
        Z = F.fill_many(self.P, m.area, m.cent, m.diam, m.tedge, m.tsign.astype(float), m.elen, m.Ne,
                        F.Q7, F.W7, F.Q3, F.W3, self.ptr, self.qidx, self.PAn, self.PQn, m.lay, self.pid, grid,
                        table('remA', 'remq', slice(1, None)), table('remA', 'remq', 0),
                        table('totA', 'totq', slice(1, None)), 1j * w / 4, 1 / (1j * w), far_fac, self._order, self._start)
        for i in range(len(fs)):
            if self.sigma:
                G = self.surface_impedance(w[i]).tocoo()
                Z[i][G.row, G.col] += G.data
            if self.Lv is not None:
                Z[i][np.ix_(m.via_edges, m.via_edges)] += self.via_impedance(w[i])
        return Z

    def surface_impedance(self, w):
        """Conductor loss as a sparse part of the matrix (None without)."""
        return self.G * ((1 + 1j) * np.sqrt(w * MU0 / (2 * self.sigma))) if self.sigma else None

    def via_impedance(self, w):
        """Coupling of the via-wall strips among each other (len(via_edges) square, None without vias)."""
        if self.Lv is None:
            return None
        Z = 1j * w * self.Lv
        if self.Rv is not None:
            from scipy.special import j0
            c, rho, kf = self.Rv
            Z = Z + w * c * j0(w / C0 * kf * rho)
        return Z

    def excitation(self):
        m = self.mesh
        V = np.zeros((m.Ne, len(self.ports)), complex)
        for k, p in enumerate(self.ports):
            e = self.gap[k]
            V[e, k] = m.elen[e] * np.sign(m.enorm[e] @ (-p['d']))
        return V

    def choose_method(self, bytes_per_n2, method=None):
        """'dense' or 'cbfm' (compressed and iterative, see cbfm.py), unless given: 'cbfm' from CBFM_MIN unknowns and
        whenever the dense matrices, bytes_per_n2 * Ne^2, do not fit into the free memory."""
        if method in ('dense', 'cbfm'):
            return method
        if method is not None:
            raise ValueError("method must be 'dense', 'cbfm' or None")
        N = self.mesh.Ne; free = _free_memory()
        return 'cbfm' if N >= CBFM_MIN or (free and bytes_per_n2 * N * N > 0.9 * free) else 'dense'

    def solve(self, f, near_fac=3.0, far_fac=8.0, method=None):
        m = self.mesh; tm = {}
        if self.choose_method(24, method) == 'cbfm':
            from .cbfm import CBFM
            self._last_f = f; V = self.excitation()
            t = time.time(); c = CBFM(self, f); tm['fill'] = time.time() - t
            t = time.time(); X = c.solve(V); tm['solve'] = time.time() - t
            tm['iterations'] = c.iterations; tm['refine_res'] = c.residual; tm['method'] = 'cbfm'
            t = time.time(); S, gam = self.waves(X); tm['post'] = time.time() - t
            return S, gam, tm, X
        t = time.time(); Z = self.assemble(f, far_fac); tm['fill'] = time.time() - t
        self._last_f = f
        V = self.excitation()
        t = time.time(); X, _, _ = _solve_mixed(Z, V)
        tm['solve'] = time.time() - t
        t = time.time(); S, gam = self.waves(X); tm['post'] = time.time() - t
        return S, gam, tm, X

    def port_drive(self, X, k):
        """RWG coefficients with a unit incident current wave at port k and every other port matched (no incident wave).

        X is the delta-gap solution (Ne, P) of the last ``waves`` call. Returns (x, b, zc): x (Ne,), the outgoing
        current waves b (P,) at the reference planes and the line impedances zc (P,), so the incident power is
        zc[k] / 2 and the accepted power is (zc[k] - sum(zc * |b|^2)) / 2.
        """
        A, B = self._last_AB
        c = np.linalg.solve(A, np.eye(len(self.ports))[:, k])
        zc = self.port_zc(self._last_f, self._last_gams)
        return X @ c, B @ c, zc

    def line_current(self, X, k, s):
        """Current flowing inward (toward the circuit) through the cut at distance s from the reference plane."""
        p = self.ports[k]; m = self.mesh; w = p['width']
        u = (np.arange(60) + 0.5) / 60 - 0.5
        pts = np.array(p['ref'])[None, :] + p['d'][None, :] * s + p['t'][None, :] * (u[:, None] * w)
        J = m.current_density(X, pts, layer=p['_layer'])  # (60,2,K)
        Jn = np.einsum('mik,i->mk', J, -p['d'])
        return Jn.mean(0) * w

    def waves(self, X, fmin_window=None, gam_given=None, data=None, gam_start=None):
        from scipy.optimize import minimize
        npt = len(self.ports); A = np.zeros((npt, npt), complex); B = np.zeros((npt, npt), complex)
        if data is None: data = [(x, Mk @ X) for x, Mk in self.samp]
        def resid(gam, x, I):
            e1 = np.exp(-gam * x); e2 = 1.0 / e1
            E = np.stack([e1, e2], 1)
            a = np.vdot(e1, e1).real; b = np.vdot(e1, e2); d = np.vdot(e2, e2).real
            r1 = e1.conj() @ I; r2 = e2.conj() @ I; det = a * d - abs(b) ** 2
            coef = np.stack([(d * r1 - b * r2) / det, (a * r2 - b.conjugate() * r1) / det])
            return E, coef, np.linalg.norm(I - E @ coef) ** 2 / np.linalg.norm(I) ** 2
        # Prony starts (all ports pooled), then joint variable-projection fit of one gamma per port width. Neighbouring
        # samples alone are misleading at low frequency, where the current hardly changes over one step and the
        # mesh noise decides: wider steps are tried as well, the fit starts at the best of them.
        dx = data[0][0][1] - data[0][0][0]; starts = []
        for n in (1, 2, 5, 10):
            lhs = np.concatenate([d[1][n:-n].ravel() for d in data])
            rhs = np.concatenate([(d[1][2 * n:] + d[1][:-2 * n]).ravel() for d in data])
            c = np.vdot(lhs, rhs) / np.vdot(lhs, lhs); z = c / 2 + np.sqrt(c * c / 4 - 1 + 0j)
            g = np.log(z) / (n * dx); starts.append(-g if g.imag < 0 else g)
        wkey = lambda p: (round(p['width'], 9), p['_layer'])
        widths = sorted(set(wkey(p) for p in self.ports)); gam_w = {}
        if gam_given is not None:
            gam_w = gam_given; widths = []
        for wv in widths:
            ks = [k for k, p in enumerate(self.ports) if wkey(p) == wv]
            fun = lambda v: sum(resid(v[0] + 1j * v[1], *data[k])[2] for k in ks)
            if gam_start is None:
                g0 = min(starts, key=lambda g: fun([abs(g.real), g.imag]))
                r = minimize(fun, [abs(g0.real), g0.imag], method='Nelder-Mead', options={'xatol': 1e-6, 'fatol': 1e-14, 'maxiter': 400})
            else:
                # warm start: Levenberg-Marquardt on the projected residual vector
                from scipy.optimize import least_squares
                def vec(v):
                    out = []
                    for k in ks:
                        E, coef, _ = resid(v[0] + 1j * v[1], *data[k]); I = data[k][1]
                        rr = ((I - E @ coef) / np.linalg.norm(I)).ravel(); out += [rr.real, rr.imag]
                    return np.concatenate(out)
                r = least_squares(vec, [gam_start[wv].real, gam_start[wv].imag], method='lm', xtol=1e-12, ftol=1e-14)
            gam_w[wv] = r.x[0] + 1j * r.x[1]
        gams = []
        for k, p in enumerate(self.ports):
            gam = gam_w[wkey(p)]; gams.append(gam)
            E, coef, _ = resid(gam, *data[k])
            A[k] = coef[0]; B[k] = -coef[1]
        S = B @ np.linalg.inv(A)
        self._last_gam_w = gam_w; self._last_AB = (A, B); self._last_gams = np.array(gams)
        return S, np.array(gams)


CBFM_MIN = 16000   # unknowns from which the compressed solver is used even when the dense matrices fit: about where a
                   # narrow filter, its worst case, takes equally long both ways (4 cores)


def renorm(S, zc, z0=50.0):
    """S of the solver (waves of the current on lines of the impedances zc, one per port) -> S of power waves referred to
    z0 (scalar or one per port, real): |S21|^2 is the power out of port 2 over the power into port 1, also when the ports
    have different impedances. z0=None refers every port to its own line."""
    n = S.shape[0]; I = np.eye(n)
    r = np.sqrt(np.broadcast_to(np.asarray(zc, complex), (n,)))
    S = r[:, None] * S / r
    S = (S + S.T) / 2                # a board is reciprocal; lines of different widths fit their zc within 2 to 3 %
    if z0 is None:
        return S
    r = r / np.sqrt(np.broadcast_to(np.asarray(z0, float), (n,)))
    Z = r[:, None] * ((I + S) @ np.linalg.inv(I - S)) * r
    return (Z - I) @ np.linalg.inv(Z + I)


def aaa(z, F, tol=1e-10, mmax=None):
    """Set-valued AAA. z (M,), F (M, E) -> callable r(zz) -> (len(zz), E)."""
    M, E = F.shape; mmax = mmax or M // 2
    J = []; R = np.tile(F.mean(0), (M, 1)); scale = np.abs(F).max()
    for _ in range(mmax):
        err = np.abs(F - R).max(1); err[J] = -1
        j = int(np.argmax(err)); J.append(j)
        I = np.setdiff1d(np.arange(M), J)
        C = 1 / (z[I, None] - z[None, J])
        A = np.vstack([(F[I, e][:, None] - F[J, e][None, :]) * C for e in range(E)])
        _, _, Vh = np.linalg.svd(A, full_matrices=False); w = Vh[-1].conj()
        N = C @ (w[:, None] * F[J]); D = C @ w
        R = F.copy(); R[I] = N / D[:, None]
        if np.abs(F - R).max() <= tol * scale: break
    zJ, FJ = z[J], F[J]
    def r(zz):
        zz = np.asarray(zz, float); C = 1 / (zz[:, None] - zJ[None, :])
        out = (C @ (w[:, None] * FJ)) / (C @ w)[:, None]
        hit = np.isinf(C).any(1)
        for i in np.where(hit)[0]: out[i] = FJ[np.argmin(abs(zJ - zz[i]))]
        return out
    return r


def adaptive_sweep(model, fmin, fmax, n0=5, tol=2e-3, nmax=40, ngrid=201, log=print):
    fs, Ss, t_sol = [], [], 0.0
    def run(f):
        nonlocal t_sol
        t = time.time(); S, gam, tm, X = model.solve(f); t_sol += time.time() - t
        fs.append(f); Ss.append(renorm(S, model.port_zc(f, gam)))
    for f in np.linspace(fmin, fmax, n0): run(f)
    grid = np.linspace(fmin, fmax, ngrid); prev = None; ok = 0
    while len(fs) < nmax:
        z = (np.array(fs) - fmin) / (fmax - fmin); o = np.argsort(z)
        F = np.array(Ss)[o].reshape(len(fs), -1)
        r = aaa(z[o], F); cur = r((grid - fmin) / (fmax - fmin))
        if prev is not None:
            d = np.abs(cur - prev).max(1)
            far = np.min(np.abs(grid[:, None] - np.array(fs)[None, :]), 1) > (fmax - fmin) / (4 * ngrid)
            d[~far] = 0
            if d.max() < tol:
                ok += 1
                if ok >= 2: break
            else: ok = 0
            fn = grid[int(np.argmax(d))]
        else:
            g = np.sort(fs); k = int(np.argmax(np.diff(g))); fn = (g[k] + g[k + 1]) / 2
        if ok and d.max() < tol:
            g = np.sort(fs); k = int(np.argmax(np.diff(g))); fn = (g[k] + g[k + 1]) / 2
        prev = cur
        run(fn)
    z = (np.array(fs) - fmin) / (fmax - fmin); o = np.argsort(z)
    r = aaa(z[o], np.array(Ss)[o].reshape(len(fs), -1))
    n = model.S_shape = Ss[0].shape[0]
    return grid, r((grid - fmin) / (fmax - fmin)).reshape(len(grid), n, n), np.array(fs), t_sol


def _have_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


class _LU32:
    """Single-precision LU (GPU via cuSOLVER if available, else CPU); solve returns complex128."""
    def __init__(self, W, gpu=False):
        self.gpu = gpu
        if gpu:
            import cupy as cp
            from cupyx.scipy.linalg import lu_factor
            self.lu = lu_factor(cp.asarray(W.astype(np.complex64)), overwrite_a=True, check_finite=False)
        else:
            self.lu = sla.lu_factor(W.astype(np.complex64), check_finite=False, overwrite_a=True)

    def solve(self, b):
        if self.gpu:
            import cupy as cp
            from cupyx.scipy.linalg import lu_solve
            return cp.asnumpy(lu_solve(self.lu, cp.asarray(b.astype(np.complex64)), check_finite=False)).astype(complex)
        return sla.lu_solve(self.lu, b.astype(np.complex64), check_finite=False).astype(complex)


def _solve_mixed(W, rhs, gpu=False, tol=1e-13):
    """X = W^-1 rhs for the symmetric matrix W: factorised in single precision, refined in double precision (a fraction
    of the time and half the memory of a double-precision LU, the same accuracy). On the CPU the factor is L L^T
    without pivoting, half the work of an LU; when its refinement stalls, a pivoted LU in single and then in double
    precision follows. tol is tight because the matrix is ill-conditioned at low frequency (1e9 for a short line at
    0.3 GHz): a residual of 1e-10 can still mean 1e-5 in X. Returns X, the factor and the relative residual."""
    from .symsolve import SymFactor
    n = np.linalg.norm(rhs)
    for kind in ((_LU32,) if gpu else (SymFactor, _LU32)):
        lu = kind(W, gpu) if kind is _LU32 else kind(W)
        if not getattr(lu, 'ok', True):
            continue
        X = lu.solve(rhs); last = np.inf
        for it in range(12):
            R = rhs - W @ X; res = np.linalg.norm(R) / n
            if res < tol or not res < 0.5 * last:                  # done, or no longer converging
                break
            last = res; X += lu.solve(R)
        if res < 100 * tol:
            return X, lu, res
    lu = None                                                      # before the next large allocation
    X = sla.solve(W, rhs, check_finite=False)
    return X, _Direct(W), np.linalg.norm(rhs - W @ X) / n


class _Direct:
    """Double-precision LU, factorised on the first solve."""
    def __init__(self, W):
        self.W, self.lu = W, None

    def solve(self, b):
        if self.lu is None:
            self.lu = sla.lu_factor(self.W, check_finite=False)
        return sla.lu_solve(self.lu, b, check_finite=False)


def _lag(x, nodes):
    c = np.ones(len(nodes))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j: c[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
    return c


def _free_memory() -> float:
    """Available memory in bytes (0 when unknown)."""
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:
        try:
            return float(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
        except Exception:
            return 0.0


def _reduced_waves(model, grid, Q, Y, z0):
    """S and line impedances at the frequencies grid from the reduced solutions Q Y[i]."""
    P = len(model.ports); S = np.zeros((len(grid), P, P), complex); ZC = np.zeros((len(grid), P), complex); gs = None
    MQ = [(x, Mk @ Q) for x, Mk in model.samp]                 # port samples of the basis (41, m)
    # per-frequency joint gamma fit (as in the direct solver), warm-started from the neighbouring frequency
    for i in range(len(grid)):
        Si, gi = model.waves(None, data=[(x, MQk @ Y[i]) for x, MQk in MQ], gam_start=gs)
        ZC[i] = model.port_zc(grid[i], gi)
        S[i] = Si if z0 is None else renorm(Si, ZC[i], z0); gs = model._last_gam_w
    return S, ZC


class _Reduced:
    """Galerkin model on the basis Q (N, m) of w Z X = w V, with w Z interpolated from nodes: B[l] = (w Z)_l Q."""
    def __init__(self, Q, B, V):
        n = range(len(B))
        self.A = np.array([Q.conj().T @ B[l] for l in n])                       # (n, m, m)
        self.Gm = np.array([[B[l].conj().T @ B[k] for k in n] for l in n])      # (n, n, m, m)
        self.H = np.array([B[l].conj().T @ V for l in n])                       # (n, m, P)
        self.QV = Q.conj().T @ V; self.vv = np.linalg.norm(V, axis=0) ** 2

    def solve(self, C, om):
        """Coefficients (ngrid, m, P) at the frequencies om with the interpolation weights C (ngrid, n), and the
        relative residual of the worst port at each."""
        Y = np.linalg.solve(np.einsum('gl,lij->gij', C, self.A), om[:, None, None] * self.QV[None])
        Gr = np.einsum('gl,gk,lkij->gij', C.conj(), C, self.Gm)
        Hr = np.einsum('gl,lip->gip', C.conj(), self.H)
        quad = np.einsum('gip,gij,gjp->gp', Y.conj(), Gr, Y).real
        cross = np.einsum('gip,gip->gp', Y.conj(), Hr).real * om[:, None]
        res = np.sqrt(np.maximum(quad - 2 * cross + om[:, None] ** 2 * self.vv[None], 0)) / (om[:, None] * np.sqrt(self.vv)[None])
        return Y, res.max(1)


NNODES_MAX = 9   # interpolation nodes of w*Z at most (fills held at once)


def rb_sweep(model, fmin, fmax, nnodes=None, tol=1e-4, ngrid=201, kmax=40, log=None, reuse_lu=None, gpu=None,
             freqs=None, z0=50.0, method=None):
    """Reduced-basis frequency sweep.

    w*Z(w) is interpolated in frequency from nnodes Chebyshev fills (it is nearly polynomial in w).
    Galerkin projection on the span of full solutions; greedy choice of the next full solve by the
    residual of the reduced solution on the whole grid. Returns grid, S, snapshot freqs, timings, residuals.

    freqs: the frequencies to return (inside fmin..fmax), instead of ngrid evenly spaced ones. z0: the reference
    impedance S is renormalised to (scalar or one per port); None keeps the S of the solver, every port referred to its own
    line impedance, as Model.solve gives it (waves of the current: renorm makes power waves of it). The line impedances are
    in timings['zc'] (one row per frequency).

    method: 'dense', 'cbfm' or None (automatic, Model.choose_method). 'cbfm' solves large boards with a compressed
    matrix (cbfm.cbfm_sweep); nnodes, reuse_lu and gpu do not apply then, and timings['method'] is 'cbfm'.
    """
    if model.choose_method(104, method) == 'cbfm':
        from .cbfm import cbfm_sweep
        g = np.linspace(fmin, fmax, ngrid) if freqs is None else np.asarray(freqs, float).ravel()
        if g.min() < fmin * (1 - 1e-9) or g.max() > fmax * (1 + 1e-9):
            raise ValueError('rb_sweep: freqs must lie inside fmin..fmax')
        return cbfm_sweep(model, fmin, fmax, g, tol, kmax, log, z0)
    adapt = nnodes is None
    # first guess: 3 nodes up to a 1:1.6 band, else 5. The adaptive check refines 3 -> 5 -> 9 -> 17 (Chebyshev points
    # with the ends are nested: the fills and the full solutions are kept, so a low first guess costs next to nothing;
    # 17 only while they take less than a quarter of the free memory, each is N^2 complex); beyond that the band is
    # split in two halves.
    nnodes = nnodes or (3 if fmax / fmin < 1.6 else 5)
    N0 = model.mesh.Ne
    nmax = 17 if 17 * 16.0 * N0 ** 2 < 0.25 * _free_memory() else NNODES_MAX   # 17 nested nodes when they fit
    # reuse_lu: GMRES with an earlier factor as preconditioner. Off unless asked for: it needs 30-60 iterations per
    # port and keeps every factor in memory; a fresh symmetric factorisation is faster (N = 7900: 2 s)
    reuse_lu = bool(reuse_lu)
    if gpu is None: gpu = _have_gpu()
    if gpu: reuse_lu = False   # measured on RTX 2080 Ti: GMRES reuse mostly fails at large N, fresh GPU LU is cheaper
    tm = {'fill': 0.0, 'lu': 0.0, 'proj': 0.0, 'greedy': 0.0, 'waves': 0.0}
    V = model.excitation(); N, P = V.shape
    grid = np.linspace(fmin, fmax, ngrid) if freqs is None else np.asarray(freqs, float).ravel()
    if freqs is not None:
        if grid.min() < fmin * (1 - 1e-9) or grid.max() > fmax * (1 + 1e-9):
            raise ValueError('rb_sweep: freqs must lie inside fmin..fmax')
        ngrid = len(grid)
    om = 2 * np.pi * grid
    vv = np.linalg.norm(V, axis=0) ** 2
    # w*Z is interpolated from nnodes fills. The greedy residual is measured against that interpolant, so the
    # interpolant itself is checked afterwards: (exact fill - interpolant) applied to the reduced solution, between
    # nodes. Too large (a wide band: 1-6 GHz needs ~13 nodes) -> more nodes, again.
    # (Before the check, a 1:6 band with 5 fixed nodes gave errors of 0.02 in S.)
    fills = {}

    key = lambda x: round(float(x), 12)

    def fill(xs):
        """w*Z at the normalised frequencies xs; the missing ones are filled together in one pass."""
        new = [x for x in dict.fromkeys(key(x) for x in xs) if x not in fills]
        if new:
            t = time.time()
            fs = [(fmin + fmax) / 2 + (fmax - fmin) / 2 * x for x in new]
            for x, f, Z in zip(new, fs, model.assemble_many(fs)):
                Z *= 2 * np.pi * f
                fills[x] = Z
            tm['fill'] += time.time() - t
        return [fills[key(x)] for x in xs]

    def between(n):
        """Check points: the nodes of the next level (nested) nearest to x = -0.5 and 0.5, reused there."""
        nxt = np.cos(np.pi * (2 * np.arange(n - 1) + 1) / (2 * (n - 1)))
        return sorted({float(nxt[np.argmin(abs(nxt + 0.5))]), float(nxt[np.argmin(abs(nxt - 0.5))])})

    Q = np.zeros((N, 0), complex); prod = {}                       # basis, and w*Z Q of every fill (by node)
    snaps = []; lus = []
    while True:
        xn = np.cos(np.pi * np.arange(nnodes) / (nnodes - 1)) if adapt else \
            np.cos((2 * np.arange(nnodes) + 1) * np.pi / (2 * nnodes))
        fill(list(xn) + (between(nnodes) if adapt else []))        # the check points are needed in any case
        Wn = fill(xn)
        C = np.array([_lag((2 * f - fmin - fmax) / (fmax - fmin), xn) for f in grid])  # (ngrid, nnodes)
        level = []                                                 # full solutions with this interpolant
        def Wf(f):
            return F.combine(tuple(Wn), _lag((2 * f - fmin - fmax) / (fmax - fmin), xn))
        f_new = (fmin + fmax) / 2 if not snaps else None; y_new = None
        while True:
            if f_new is not None:
                t = time.time()
                W = Wf(f_new); rhs = 2 * np.pi * f_new * V
                X = None
                if lus and reuse_lu:
                    # reuse the LU of the nearest earlier snapshot as preconditioner; start from the reduced solution
                    from scipy.sparse.linalg import gmres, LinearOperator
                    j = int(np.argmin([abs(fl - f_new) for fl, _ in lus])); lu0 = lus[j][1]
                    Mop = LinearOperator((N, N), matvec=lambda v: lu0.solve(v), dtype=complex)
                    Aop = LinearOperator((N, N), matvec=lambda v: W @ v, dtype=complex)
                    X = np.zeros((N, P), complex); ok = True; it_tot = 0
                    for p in range(P):
                        cnt = [0]
                        x0 = Q @ y_new[:, p] if y_new is not None else None
                        xp, info = gmres(Aop, rhs[:, p], x0=x0, M=Mop, rtol=1e-9, restart=80, maxiter=2,
                                         callback=lambda r: cnt.__setitem__(0, cnt[0] + 1), callback_type='pr_norm')
                        it_tot += cnt[0]; X[:, p] = xp
                        if np.linalg.norm(rhs[:, p] - W @ xp) > 1e-8 * np.linalg.norm(rhs[:, p]): ok = False; break
                    tm.setdefault('gmres_its', []).append(it_tot if ok else -it_tot)
                    if not ok: X = None
                    rr = 0.0 if X is None else float(np.linalg.norm(rhs - W @ X) / np.linalg.norm(rhs))
                if X is None:
                    # single-precision LU + iterative refinement in double
                    X, lu, rr = _solve_mixed(W, rhs, gpu, tol=1e-11)
                    if reuse_lu: lus.append((f_new, lu))
                    del lu
                    tm['n_lu'] = tm.get('n_lu', 0) + 1
                tm.setdefault('refine_res', []).append(float(rr))
                del W
                tm['lu'] += time.time() - t; snaps.append(f_new); level.append(f_new)
                t = time.time()
                for _ in range(2):
                    X = X - Q @ (Q.conj().T @ X)
                Xq, _ = np.linalg.qr(X)
                Q = np.hstack([Q, Xq])
            t = time.time()
            # products with the part of the basis a node has not seen yet (all of it for the nodes of a finer level)
            for x, W in zip(xn, Wn):
                B0 = prod.get(key(x), Q[:, :0])
                if B0.shape[1] < Q.shape[1]:
                    prod[key(x)] = np.hstack([B0, W @ Q[:, B0.shape[1]:]])
            B = [prod[key(x)] for x in xn]
            m_ = Q.shape[1]
            red = _Reduced(Q, B, V); A, QV = red.A, red.QV
            tm['proj'] += time.time() - t
            t = time.time()
            Y, err = red.solve(C, om)
            err[np.isin(grid, level)] = 0
            tm['greedy'] += time.time() - t
            if log: log(f'k={len(snaps)} m={m_} maxres={err.max():.2e} at {grid[err.argmax()]/1e9:.4f} GHz')
            if err.max() < tol or len(snaps) >= kmax: break
            f_new = grid[int(err.argmax())]; y_new = Y[int(err.argmax())]
        if not adapt:
            break
        rc = 0.0
        for x, Wx in zip(between(nnodes), fill(between(nnodes))):
            w = np.pi * (fmin + fmax + (fmax - fmin) * x)
            y = np.linalg.solve(np.einsum('l,lij->ij', _lag(x, xn), A), w * QV)
            X = Q @ y
            R = Wx @ X - Wf((fmin + fmax) / 2 + (fmax - fmin) / 2 * x) @ X   # the interpolation error only
            rc = max(rc, float((np.linalg.norm(R, axis=0) / (w * np.sqrt(vv))).max()))
        tm.setdefault('interp_check', []).append((nnodes, rc))
        if log: log(f'{nnodes} interpolation nodes: true residual {rc:.2e}')
        if rc <= tol:
            break
        if 2 * nnodes - 1 > nmax:
            # too wide for one interpolant: both halves on their own
            del Wn, Wx, B, Q, lus; fills.clear(); prod.clear()
            fm = 0.5 * (fmin + fmax)
            lo, hi = grid[grid <= fm], grid[grid > fm]
            if log: log(f'band {fmin/1e9:.4g}-{fmax/1e9:.4g} GHz split at {fm/1e9:.4g} GHz')
            parts = [rb_sweep(model, a, b, None, tol, ngrid, kmax, log, reuse_lu, gpu, freqs=g, z0=z0)
                     for a, b, g in ((fmin, fm, lo), (fm, fmax, hi)) if len(g)]
            S = np.concatenate([q[1] for q in parts]); err = np.concatenate([q[4] for q in parts])
            tm2 = {k: sum(q[3].get(k, 0.0) for q in parts) for k in ('fill', 'lu', 'proj', 'greedy', 'waves', 'n_lu')}
            tm2['fill'] += tm['fill']; tm2['lu'] += tm['lu']; tm2['n_lu'] += tm.get('n_lu', 0)
            tm2['zc'] = np.concatenate([q[3]['zc'] for q in parts])
            tm2['interp_check'] = tm['interp_check'] + [c for q in parts for c in q[3].get('interp_check', [])]
            tm2['gpu'] = bool(gpu); tm2['N'] = int(N); tm2['split'] = True
            return grid, S, np.concatenate([q[2] for q in parts]), tm2, err
        nnodes = 2 * nnodes - 1
    t = time.time()
    S, tm['zc'] = _reduced_waves(model, grid, Q, Y, z0)
    tm['waves'] += time.time() - t
    tm['gpu'] = bool(gpu); tm['N'] = int(N)
    return grid, S, np.array(snaps), tm, err
