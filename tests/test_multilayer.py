"""Multilayer stacks: Green's functions against direct Sommerfeld integration, equivalence with the single-layer
path, buried lines, and a via between two metal layers."""
import numpy as np
from scipy.special import jv
from shapely.geometry import box, mapping, Point

from hertzon_mom import Model
from hertzon_mom.stack import Stack, LayeredGreens, MU0, EPS0

H, W, L, ER = 0.508e-3, 1.0814e-3, 20e-3, 3.66


def test_cross_layer_greens_vs_direct_integral():
    st = Stack([{'h': 0.5e-3, 'er': 3.66, 'tand': 0.004}, {'h': 0.2e-3, 'er': 4.4, 'tand': 0.02}, {'h': 0.3e-3, 'er': 2.2}])
    f = 6e9; k0 = 2 * np.pi * f / 299792458.0; o, s, rho = 3, 1, 2e-3
    G = LayeredGreens(st, f, o, s, 0.03)
    # direct integral (no extraction): ellipse around the poles, then the real axis until exp(-kr dz) is negligible
    km = 3 * k0 * np.sqrt(st.er.max()); x, w = np.polynomial.legendre.leggauss(2000)
    t = (x + 1) * np.pi / 2; wt = w * np.pi / 2
    kr = km / 2 * (1 - np.cos(t)) + 1j * 0.2 * k0 * np.sin(t); dk = km / 2 * np.sin(t) + 1j * 0.2 * k0 * np.cos(t)
    e = np.linspace(km, 60 / (st.z[o] - st.z[s]), 3001); xg, wg = np.polynomial.legendre.leggauss(8)
    k = ((e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * xg).ravel() + 0j
    ww = ((e[1:, None] - e[:-1, None]) / 2 * wg).ravel()
    ref = []
    for kk, wk in ((kr, dk * wt), (k, ww)):
        vh, ve = st.tl_voltages(kk, k0, o, s)
        ref.append(np.array([np.sum(MU0 * vh * jv(0, kk * rho) * kk * wk), np.sum((ve + k0 ** 2 * vh) / kk ** 2 / EPS0 * jv(0, kk * rho) * kk * wk)]))
    gA, gq = (ref[0] + ref[1]) / (2 * np.pi)
    A, q = G.total(rho)
    assert abs(A / gA - 1) < 1e-5 and abs(q / gq - 1) < 1e-5
    # reciprocity
    A2, q2 = LayeredGreens(st, f, s, o, 0.03).total(rho)
    assert abs(A2 / A - 1) < 1e-9 and abs(q2 / q - 1) < 1e-9


def _line(stack, layer_if, layer='m'):
    return {'stack': stack, 'layers': [{'name': layer, 'interface': layer_if, 'polys': [mapping(box(0, -W / 2, L, W / 2))]}],
            'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W, 'layer': layer},
                      {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W, 'layer': layer}]}


def test_split_substrate_equals_single_layer():
    poly = box(0, -W / 2, L, W / 2).union(box(L / 2 - W / 2, W / 2, L / 2 + W / 2, W / 2 + 6e-3))
    ports = [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}, {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W}]
    m1 = Model({'h': H, 'polys': [mapping(poly)], 'ports': [dict(p) for p in ports]}, ER, 0.0037, fmin=2e9, fmax=10e9)
    g2 = {'stack': [{'h': H / 2, 'er': ER, 'tand': 0.0037}] * 2, 'layers': [{'name': 't', 'interface': 2, 'polys': [mapping(poly)]}],
          'ports': [dict(p, layer='t') for p in ports]}
    m2 = Model(g2, fmin=2e9, fmax=10e9)
    for f in (3e9, 6e9):
        assert abs(m1.solve(f)[0] - m2.solve(f)[0]).max() < 5e-4


def test_buried_line_eps_eff():
    # thick cover of the same dielectric: the line becomes homogeneously embedded, eps_eff -> eps_r
    m = Model(_line([{'h': H, 'er': ER}, {'h': 3e-3, 'er': ER}], 1), fmin=1e9, fmax=6e9)
    f = 3e9; S, gam, _, _ = m.solve(f)
    ee = (gam[0].imag / (2 * np.pi * f / 299792458.0)) ** 2
    assert abs(ee / ER - 1) < 0.01 and abs(S[0, 0]) < 0.01


def test_via_between_layers_conserves_power():
    pad = Point(L / 2, 0).buffer(0.6e-3, 16)
    g = {'stack': [{'h': H, 'er': ER}, {'h': H, 'er': ER}],
         'layers': [{'name': 'in', 'interface': 1, 'polys': [mapping(box(L / 2, -W / 2, L, W / 2).union(pad))]},
                    {'name': 'top', 'interface': 2, 'polys': [mapping(box(0, -W / 2, L / 2, W / 2).union(pad))]}],
         'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W, 'layer': 'top'},
                   {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W, 'layer': 'in'}],
         'vias': [{'x': L / 2, 'y': 0, 'r': 0.2e-3, 'from': 'top', 'to': 'in'}]}
    m = Model(g, fmin=1e9, fmax=10e9)
    assert len(m.mesh.via_edges) == 8
    f = 2e9; S, gam, _, _ = m.solve(f); zc = m.port_zc(f, gam)
    # current waves: power = zc |a|^2 / 2; lossless -> |S11|^2 + zc2/zc1 |S21|^2 = 1
    p = abs(S[0, 0]) ** 2 + (zc[1] / zc[0]).real * abs(S[1, 0]) ** 2
    assert abs(p - 1) < 0.01
    gl = (zc[0] - zc[1]) / (zc[0] + zc[1])          # step in line impedance: the via itself is nearly transparent
    assert abs(abs(S[0, 0]) - abs(gl)) < 0.02


def test_line_params_closed_forms():
    from scipy.special import ellipk
    from hertzon_mom import zc_hj
    from hertzon_mom.stack import line_params
    za, ee, zc = line_params(Stack.single(H, ER, 0.0), 1, W)          # microstrip: Hammerstad-Jensen (~0.1 %)
    assert abs(zc / zc_hj(W, H, ER)[0] - 1) < 2e-3 and abs(ee / zc_hj(W, H, ER)[1] - 1) < 2e-3
    b, w = 1.0e-3, 0.5e-3                                                # symmetric stripline: exact (Cohn)
    za, ee, zc = line_params(Stack([{'h': b / 2, 'er': ER}] * 2, planes=[2]), 1, w)
    k = 1 / np.cosh(np.pi * w / (2 * b)); ref = 30 * np.pi / np.sqrt(ER) * ellipk(k ** 2) / ellipk(1 - k ** 2)
    assert abs(zc / ref - 1) < 1e-3 and abs(ee / ER - 1) < 1e-9


def test_inner_plane_shields_lower_layers():
    # microstrip over a solid inner ground plane: the layer below the plane must not matter
    poly = box(0, -W / 2, L, W / 2).union(box(L / 2 - W / 2, W / 2, L / 2 + W / 2, W / 2 + 6e-3))
    ports = [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}, {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W}]
    m1 = Model({'h': H, 'polys': [mapping(poly)], 'ports': [dict(p) for p in ports]}, ER, 0.0037, fmin=2e9, fmax=10e9)
    g2 = {'stack': [{'h': 0.3e-3, 'er': 4.4, 'tand': 0.02}, {'h': H, 'er': ER, 'tand': 0.0037}], 'planes': [1],
          'layers': [{'name': 't', 'interface': 2, 'polys': [mapping(poly)]}], 'ports': [dict(p, layer='t') for p in ports]}
    m2 = Model(g2, fmin=2e9, fmax=10e9)
    assert m1.mesh.Ne == m2.mesh.Ne
    assert abs(m1.solve(6e9)[0] - m2.solve(6e9)[0]).max() < 1e-4


def test_stripline_line():
    b = 1.016e-3                                                         # strip centred between two ground planes
    m = Model(_line([{'h': b / 2, 'er': ER}] * 2, 1) | {'planes': [2]}, fmin=1e9, fmax=10e9)
    f = 4e9; S, gam, _, _ = m.solve(f)
    ee = (gam[0].imag / (2 * np.pi * f / 299792458.0)) ** 2
    assert abs(ee / ER - 1) < 0.01 and abs(S[0, 0]) < 0.01 and abs(abs(S[1, 0]) - 1) < 2e-3
