"""The compressed solver (CBFM) against the dense one: matrix entries, solutions with vias and several layers, sweep."""
import os
import numpy as np
import pytest
from shapely.geometry import box, mapping
from shapely.ops import unary_union

from hertzon_mom import Model, load_geometry, rb_sweep
from hertzon_mom import solver
from hertzon_mom.cbfm import CBFM, Entries, Operator, Rational

GEO = os.path.join(os.path.dirname(__file__), '..', 'examples', 'geometry', 'hairpin.json')


def _patches(planes=()):
    """Patches on the upper layer fed through vias from a line below, each with a via to ground as well."""
    W = 1e-3; at = [(x, y) for x in (5e-3, 20e-3) for y in (8e-3, 20e-3)]
    line = unary_union([box(-5e-3, -W / 2, 25e-3, W / 2)] + [box(x - W / 2, 0, x + W / 2, 22e-3) for x in (5e-3, 20e-3)])
    stack = [{'h': 0.5e-3, 'er': 3.66, 'tand': 0.004}, {'h': 0.5e-3, 'er': 2.2, 'tand': 0.001}] + [{'h': 0.5e-3, 'er': 2.2}] * len(planes)
    port = lambda n, x: {'name': n, 'ref': [x, 0], 'axis': 'X', 'width': W, 'layer': 'line'}
    return {'stack': stack, 'planes': list(planes),
            'layers': [{'name': 'line', 'interface': 1, 'polys': [mapping(line)]},
                       {'name': 'top', 'interface': 2, 'polys': [mapping(box(x - 3.5e-3, y - 3.5e-3, x + 3.5e-3, y + 3.5e-3)) for x, y in at]}],
            'ports': [port('1', -5e-3), port('2', 25e-3)],
            'vias': [{'x': x, 'y': y, 'r': 0.2e-3, 'from': 'top', 'to': 'line'} for x, y in at]
                    + [{'x': x + 2e-3, 'y': y + 2e-3, 'r': 0.25e-3, 'from': 'top', 'to': 'ground'} for x, y in at]}


@pytest.mark.parametrize('planes', [(), (3,)])
def test_layers_and_vias(planes):
    """The matrix entries are those of the dense fill, and so is the solution; with a top plane the vias also couple
    through the parallel-plate mode."""
    m = Model(_patches(planes), sigma=5.8e7, fmin=8e9, fmax=12e9, edge_cell=0.7e-3, max_cell=1.4e-3); f = 1e10
    Z = m.assemble(f); V = m.excitation(); n = m.mesh.Ne
    ids = np.random.default_rng(0).permutation(n); a = np.r_[ids[:300], m.mesh.via_edges]; b = np.r_[ids[300:500], m.mesh.via_edges]
    a, b = np.unique(a), np.unique(b)
    assert abs(Entries(m, f).block(a, b, complex) - Z[np.ix_(a, b)]).max() < 1e-6 * abs(Z).max()
    c = CBFM(m, f, size=400)
    assert len(c.op.dom) > 3 and sum(q[5] is not None for q in c.op.blocks) > 10       # there is something compressed
    X = c.solve(V, 1e-5)
    assert np.linalg.norm(Z @ X - V) < 2e-5 * np.linalg.norm(V) and c.iterations < 25
    assert abs(m.waves(X)[0] - m.waves(np.linalg.solve(Z, V))[0]).max() < 2e-5


def test_compressed_product():
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=2.0e9, fmax=2.9e9)
    op = Operator(Entries(m, 2.45e9), size=300); Z = m.assemble(2.45e9)
    x = np.random.default_rng(1).normal(size=(m.mesh.Ne, 3)) + 0j
    y = np.empty_like(x); y[op.perm] = op @ x[op.perm]
    assert np.linalg.norm(y - Z @ x) < 2e-5 * np.linalg.norm(Z @ x)
    assert sum(q[5] is not None for q in op.blocks) > 10


def test_rational_interpolation_finds_poles():
    """Three resonances and five vectors in a space of 40: the interpolation is exact, also next to a pole."""
    rng = np.random.default_rng(2); p = np.array([0.21 + 0.004j, 0.5 + 0.01j, 0.77 + 0.002j]); u = rng.normal(size=(3, 40))
    x = lambda z: (u / (z - p)[:, None]).sum(0)
    z = np.linspace(0, 1, 5); r = Rational(z, [x(q) for q in z])
    for q in (0.2, 0.33, 0.77):
        w, _ = r.weights(q)
        assert np.linalg.norm(sum(a * x(b) for a, b in zip(w, z)) - x(q)) < 1e-8 * np.linalg.norm(x(q))


def test_sweep_matches_the_dense_one():
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=2.0e9, fmax=2.9e9)
    f, S0, _, _, _ = rb_sweep(m, 2.0e9, 2.9e9, ngrid=101, gpu=False, method='dense')
    f, S, snaps, tm, err = rb_sweep(m, 2.0e9, 2.9e9, ngrid=101, method='cbfm')
    assert tm['method'] == 'cbfm' and len(snaps) < 12 and err.max() < 1e-3
    assert abs(S - S0).max() < 5e-4


def test_wide_band_and_single_frequency():
    m = Model(load_geometry(GEO), 3.66, 0.0037, fmin=1.0e9, fmax=4.0e9); fr = np.array([1.0e9, 2.45e9, 4.0e9])
    f, S, snaps, tm, err = rb_sweep(m, 1.0e9, 4.0e9, freqs=fr, z0=None, method='cbfm')
    assert tm['interp_check'][-1][1] <= 1e-4 and tm['zc'].shape == (3, 2)
    for i in range(3):
        assert abs(S[i] - m.solve(fr[i], method='dense')[0]).max() < 3e-4
    S1 = rb_sweep(m, 2.45e9, 2.45e9, freqs=fr[1:2], z0=None, method='cbfm')[1]
    assert abs(S1[0] - S[1]).max() < 3e-4


def test_method_is_chosen_by_size_and_memory(monkeypatch):
    m = Model(load_geometry(GEO), 3.66, 0.0037, fmin=2.0e9, fmax=2.9e9); n = m.mesh.Ne
    monkeypatch.setattr(solver, '_free_memory', lambda: 1e12)
    assert m.choose_method(24) == 'dense' and m.choose_method(24, 'cbfm') == 'cbfm'
    monkeypatch.setattr(solver, 'CBFM_MIN', n)
    assert m.choose_method(24) == 'cbfm' and m.choose_method(24, 'dense') == 'dense'
    monkeypatch.setattr(solver, 'CBFM_MIN', n + 1)
    monkeypatch.setattr(solver, '_free_memory', lambda: 20.0 * n * n)
    assert m.choose_method(24) == 'cbfm'
    assert m.solve(2.45e9)[2]['method'] == 'cbfm'
    with pytest.raises(ValueError):
        m.solve(2.45e9, method='fast')
