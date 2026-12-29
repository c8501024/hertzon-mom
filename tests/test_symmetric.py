"""Symmetric fill at several frequencies at once, the symmetric factorisation and its fallback, nested sweep levels."""
import numpy as np
from shapely.geometry import box, mapping

from hertzon_mom import Model, rb_sweep
from hertzon_mom.integrals import color_triangles
from hertzon_mom.solver import _solve_mixed
from hertzon_mom.symsolve import SymFactor

H, W, L, ER = 0.508e-3, 1.0814e-3, 12e-3, 3.66


def _two_layer_model(**kw):
    """A line that changes layers through a via: two metal layers, wall currents, copper loss."""
    e = L / 2 + W / 2
    geo = {'stack': [{'h': H, 'er': ER, 'tand': 0.0037}] * 2,
           'layers': [{'name': 'a', 'interface': 1, 'polys': [mapping(box(0, -W / 2, e, W / 2))]},
                      {'name': 'b', 'interface': 2, 'polys': [mapping(box(L / 2 - W / 2, -W / 2, L, W / 2))]}],
           'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W, 'layer': 'a'},
                     {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W, 'layer': 'b'}],
           'vias': [{'x': L / 2, 'y': 0, 'r': 0.2e-3, 'from': 'b', 'to': 'a'}]}
    return Model(geo, sigma=5.8e7, fmin=2e9, fmax=6e9, **kw)


def test_fill_is_symmetric_and_the_same_one_by_one():
    m = _two_layer_model(); fs = [2e9, 3.3e9, 6e9]
    Z = m.assemble_many(fs)
    for f, Zf in zip(fs, Z):
        s = abs(Zf).max()
        assert abs(Zf - Zf.T).max() < 1e-13 * s
        assert abs(m.assemble(f) - Zf).max() < 1e-12 * s


def test_colored_triangles_share_no_edge():
    m = _two_layer_model().mesh
    order, start = color_triangles(m.tedge, m.Ne, 4)
    assert sorted(order) == list(range(len(m.tris)))
    for a, b in zip(start[:-1], start[1:]):
        e = m.tedge[order[a:b]]; e = e[e >= 0]
        assert len(np.unique(e)) == len(e)


def test_symmetric_factor_solves_like_lu():
    m = _two_layer_model(); Z = m.assemble(3e9); V = m.excitation()
    assert SymFactor(Z).ok
    X, _, res = _solve_mixed(Z, V)
    ref = np.linalg.solve(Z, V)
    assert res < 1e-11 and np.linalg.norm(X - ref) < 1e-6 * np.linalg.norm(ref)


def test_matrix_without_pivots_falls_back_to_lu():
    rng = np.random.default_rng(1); n = 300
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); A = A + A.T
    A[0, 0] = 0                                          # L L^T without pivoting breaks down at once
    b = rng.normal(size=(n, 2))
    X, lu, res = _solve_mixed(A, b)
    assert not isinstance(lu, SymFactor) and res < 1e-8
    assert np.linalg.norm(A @ X - b) < 1e-8 * np.linalg.norm(b)


def test_series_gets_the_terms_it_needs():
    m = _two_layer_model(); f = np.linspace(1e9, 6e9, 5); ref = [m.solve(x)[0] for x in f]
    off = lambda S: max(abs(a - b).max() for a, b in zip(S, ref))
    _, S, snaps, tm, _ = rb_sweep(m, 1e9, 6e9, freqs=f, z0=None)
    assert tm['n_lu'] == len(snaps) == 1 and off(S) < 3e-4
    few = rb_sweep(m, 1e9, 6e9, nnodes=3, freqs=f, z0=None)      # a fixed number is not checked
    assert few[3]['interp_check'][-1][0] == 3 and off(few[1]) > 1e-3 > tm['interp_check'][-1][1]


def test_short_circuit_at_low_frequency():
    """A 6 mm line with a via to ground is a short at 30 MHz: the current hardly changes between two samples of the
    feed line, which used to mislead the wave fit into an open circuit (S = +1)."""
    e = 6e-3
    m = Model({'h': H, 'polys': [mapping(box(0, -W / 2, e, W / 2))], 'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}],
               'vias': [{'x': e - W / 2, 'y': 0, 'r': 0.2e-3}]}, ER, 0.0, fmin=0.2e9, fmax=1e9)
    for f in (30e6, 0.3e9):
        S, gam, _, _ = m.solve(f)
        assert S[0, 0].real < -0.95
    assert abs(gam[0].imag / (2 * np.pi * f / 3e8 * np.sqrt(2.9)) - 1) < 0.05
