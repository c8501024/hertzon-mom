import os
import numpy as np
from hertzon_mom import Model, rb_sweep, renorm, zc_hj, load_geometry

GEO = os.path.join(os.path.dirname(__file__), '..', 'examples', 'geometry', 'hairpin.json')


def test_reduced_basis_matches_direct_solve():
    m = Model(load_geometry(GEO), 3.66, 0.0037, sigma=5.8e7, fmin=2.0e9, fmax=2.9e9)
    f, S, snaps, tm, err = rb_sweep(m, 2.0e9, 2.9e9, tol=1e-3, ngrid=101, gpu=False)
    assert len(snaps) < 15
    zc, _ = zc_hj(m.ports[0]['width'], m.h, m.er)
    for i in [20, 50, 80]:
        Sd = renorm(m.solve(f[i])[0], zc)
        assert np.abs(S[i] - Sd).max() < 2e-3
