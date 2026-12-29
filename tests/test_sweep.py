import os
import numpy as np
from hertzon_mom import Model, rb_sweep, renorm, zc_hj, load_geometry

GEO = os.path.join(os.path.dirname(__file__), '..', 'examples', 'geometry', 'hairpin.json')


def test_reduced_basis_matches_direct_solve():
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=2.0e9, fmax=2.9e9)
    f, S, snaps, tm, err = rb_sweep(m, 2.0e9, 2.9e9, tol=1e-3, ngrid=101, gpu=False)
    assert len(snaps) == 1 and tm['n_lu'] == 1           # one factorisation for the whole band
    zc, _ = zc_hj(m.ports[0]['width'], m.h, m.er)
    for i in [20, 50, 80]:
        Sd = renorm(m.solve(f[i])[0], zc)
        assert np.abs(S[i] - Sd).max() < 2e-3


def test_sweep_on_given_frequencies_and_reference():
    """freqs= returns exactly those frequencies; z0=None keeps the line impedance as reference (timings['zc'])."""
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=2.0e9, fmax=2.9e9)
    fr = np.array([2.0e9, 2.31e9, 2.452e9, 2.9e9])
    f, S, snaps, tm, err = rb_sweep(m, 2.0e9, 2.9e9, tol=1e-4, freqs=fr, z0=None, gpu=False)
    assert np.array_equal(f, fr) and S.shape == (4, 2, 2) and tm['zc'].shape == (4, 2)
    for i in range(4):
        Sd, gam = m.solve(f[i])[:2]
        assert np.abs(S[i] - Sd).max() < 3e-4
        assert np.abs(renorm(S[i], tm['zc'][i]) - renorm(Sd, m.port_zc(f[i], gam))).max() < 3e-4


def test_explicit_port_direction():
    """An outward direction given with the port ('dir') gives the same model as the one taken from the outline."""
    g = load_geometry(GEO)
    m1 = Model(g, 3.66, 0.0037, fmin=2.0e9, fmax=2.9e9)
    g2 = load_geometry(GEO)
    for p, q in zip(g2['ports'], m1.ports):
        p['dir'] = list(q['d'])
    m2 = Model(g2, 3.66, 0.0037, fmin=2.0e9, fmax=2.9e9)
    assert m1.mesh.Ne == m2.mesh.Ne
    assert np.abs(m1.solve(2.4e9)[0] - m2.solve(2.4e9)[0]).max() < 1e-9


def test_wide_band_sweep_checks_its_interpolation():
    """1:3 and wider: w*Z needs more terms than a narrow band; the sweep finds that out itself (with 5 fixed terms,
    1-6 GHz on a microstrip line was off by 0.02 in S)."""
    m = Model(load_geometry(GEO), 3.66, 0.0037, fmin=1.0e9, fmax=4.0e9)
    fr = np.array([1.0e9, 1.7e9, 2.45e9, 3.3e9, 4.0e9])
    f, S, snaps, tm, err = rb_sweep(m, 1.0e9, 4.0e9, tol=1e-4, freqs=fr, z0=None, gpu=False)
    assert tm['interp_check'][-1][1] <= 1e-3              # change of S by the last terms, well above the error
    for i in range(len(fr)):
        assert np.abs(S[i] - m.solve(f[i])[0]).max() < 3e-4
