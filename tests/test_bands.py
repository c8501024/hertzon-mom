"""Sweep with one basis for a whole band (bands.py): the series of the matrix, its solutions, the waves on the feed lines."""
import os
import numpy as np
from shapely.geometry import box, mapping
from hertzon_mom import Model, bands, load_geometry, rb_sweep
from hertzon_mom.farfield import plane_waves

GEO = os.path.join(os.path.dirname(__file__), '..', 'examples', 'geometry', 'hairpin.json')


def _bent_line_with_vias():
    """Two layers, copper loss, a line that changes the layer through two vias."""
    h = 0.4e-3; w = 0.9e-3
    return Model({'stack': [{'h': h, 'er': 3.7, 'tand': 0.004}, {'h': 0.2e-3, 'er': 4.2, 'tand': 0.01}],
                  'layers': [{'name': 'in', 'z': h, 'polys': [mapping(box(8e-3, -w / 2, 20e-3, w / 2))]},
                             {'name': 'top', 'z': h + 0.2e-3, 'polys': [mapping(box(0, -w / 2, 9e-3, w / 2))]}],
                  'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': w, 'layer': 'top'},
                            {'name': '2', 'ref': [20e-3, 0], 'axis': 'X', 'width': w, 'layer': 'in'}],
                  'vias': [{'x': 8.5e-3, 'y': y, 'r': 0.1e-3, 'from': 'in', 'to': 'top'} for y in (-0.25e-3, 0.25e-3)]},
                 sigma=5.8e7, fmin=2e9, fmax=8e9)


def _value(series, f):
    t = series.weights([f])[0]; M = 0; k = 0
    for W0, W1 in series.parts:
        n = W1.shape[2] // 2; M = M + t[k] * (W0[..., 0] + 1j * W0[..., 1]) + (W1[..., :n] + 1j * W1[..., n:]) @ t[k + 1:k + 1 + n]
        k += n + 1
    return M


def test_series_is_the_matrix_at_every_frequency():
    m = _bent_line_with_vias(); s = bands.Series(m, 2e9, 8e9, 6); off = []
    for f in (2e9, 3.1e9, 5e9, 7.7e9, 8e9):
        Z = 2 * np.pi * f * m.assemble(f); off.append(abs(_value(s, f) - Z).max() / abs(Z).max())
    assert max(off) < 1e-5
    assert all(abs(W - W.transpose(1, 0, 2)).max() < 1e-15 * abs(W).max() for W in s.parts[0])
    s.more()                                                        # exact at the ends of the band as well
    assert s.n == 8 and np.allclose(s.x[-2:] ** 2, 1)
    Z = 2 * np.pi * 8e9 * m.assemble(8e9)
    assert abs(_value(s, 8e9) - Z).max() < 1e-6 * abs(Z).max()
    X = np.random.default_rng(1).normal(size=(m.mesh.Ne, 11)) + 1j; Y = s.times(X); t = s.weights([4.4e9])[0]
    assert abs(np.einsum('ink,n->ik', Y, t) - _value(s, 4.4e9) @ X).max() < 1e-6 * abs(_value(s, 4.4e9) @ X).max()
    assert np.array_equal(s.times(X, 6), Y[:, 6:])


def test_currents_at_given_frequencies():
    """at= returns the currents of Model.solve; the frequency need not be one of the sweep."""
    m = _bent_line_with_vias(); f = np.linspace(4e9, 6e9, 21)
    for method in ('dense', 'cbfm'):
        _, S, _, tm, err = rb_sweep(m, 4e9, 6e9, freqs=f, z0=None, at=[5.03e9, 4.4e9], method=method)
        assert S.shape == (21, 2, 2) and tm['zc'].shape == (21, 2) and err.shape == (21,)
        for x, g in zip(tm['X'], (5.03e9, 4.4e9)):
            Sd, _, _, X = m.solve(g, method='dense')
            assert np.linalg.norm(x - X) < 2e-3 * np.linalg.norm(X)
            assert abs(m.waves(x, f=g)[0] - Sd).max() < 3e-4
        assert abs(S[5] - m.solve(f[5], method='dense')[0]).max() < 3e-4


def test_factor_in_double_precision_when_the_fast_one_fails(monkeypatch):
    m = _bent_line_with_vias(); f = np.linspace(2e9, 4e9, 21); ref = rb_sweep(m, 2e9, 4e9, freqs=f, z0=None)[1]

    class No:
        ok = False

        def __init__(self, W, overwrite=False): pass
    monkeypatch.setattr(bands, 'SymFactor', No)
    assert abs(rb_sweep(m, 2e9, 4e9, freqs=f, z0=None)[1] - ref).max() < 2e-4


def test_sweep_from_very_low_frequencies():
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=1e9, fmax=2e9); f = np.array([2e6, 30e6, 0.4e9, 1.1e9, 2e9])
    S = rb_sweep(m, 2e6, 2e9, freqs=f, z0=None)[1]
    assert max(abs(s - m.solve(x)[0]).max() for s, x in zip(S, f)) < 1e-3


def test_waves_of_many_frequencies_at_once():
    m = Model(load_geometry(GEO), 3.66, 0.0037, fmin=2e9, fmax=2.9e9); f = np.array([2.2e9, 2.45e9, 2.8e9])
    sol = [m.solve(x) for x in f]; X = np.array([s[3] for s in sol])
    S, gam, _ = bands.line_waves(m, f, [(x, np.array([M @ q for q in X])) for x, M in m.samp])
    assert abs(S - [s[0] for s in sol]).max() < 1e-6 and abs(gam / [s[1] for s in sol] - 1).max() < 1e-6


def test_plane_waves_from_the_moments_of_the_currents():
    rng = np.random.default_rng(3); p = rng.uniform(-0.1, 0.1, (400, 2)); q = rng.normal(size=(400, 2)) + 1j * rng.normal(size=(400, 2))
    t = np.linspace(0, 2 * np.pi, 97); k = np.stack([200 * np.cos(t), 200 * np.sin(t)], 1)
    for K in (k, k[:3]):
        assert abs(plane_waves(p, q, K) - np.exp(1j * K @ p.T) @ q).max() < 1e-7
