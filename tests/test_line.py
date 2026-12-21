import numpy as np
from shapely.geometry import box, mapping
from hertzon_mom import Model, renorm, zc_hj

H, W, L, ER = 0.508e-3, 1.0814e-3, 20e-3, 3.66


def test_matched_line():
    """50-ohm microstrip on 0.508 mm RO4350B: no reflection after renormalisation, eps_eff close to closed form."""
    geo = {'h': H, 'polys': [mapping(box(0, -W / 2, L, W / 2))],
           'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}, {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W}]}
    m = Model(geo, ER, 0.0037, fmin=1e9, fmax=6e9)
    zc, ee = zc_hj(W, H, ER)
    for f in [1e9, 3e9]:
        S, gam, _, _ = m.solve(f)
        assert abs(S[0, 0]) < 0.01
        eeff = (gam[0].imag / (2 * np.pi * f / 299792458.0)) ** 2
        assert abs(eeff / ee - 1) < 0.03
        assert 0.97 < abs(S[1, 0]) <= 1.0
