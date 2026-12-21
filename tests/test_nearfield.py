"""E and H fields in and above the board: power flow through a cross-section of a matched line, the line voltage,
tangential E next to the metal, the jump of H across the current sheet, and the shielding of a stripline."""
import numpy as np
from shapely.geometry import box, mapping

from hertzon_mom import Model
from hertzon_mom.nearfield import near_fields, drive

H, W, L, ER = 0.508e-3, 1.0814e-3, 20e-3, 3.66


def _line(stack, layer_if, w=W, planes=()):
    return {'stack': stack, 'planes': list(planes),
            'layers': [{'name': 'm', 'interface': layer_if, 'polys': [mapping(box(0, -w / 2, L, w / 2))]}],
            'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': w, 'layer': 'm'},
                      {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': w, 'layer': 'm'}]}


def _power(r, ix):
    E, Hh = r['E'][:, :, :, ix], r['H'][:, :, :, ix]
    Sx = 0.5 * np.real(E[1] * np.conj(Hh[2]) - E[2] * np.conj(Hh[1]))
    return np.trapezoid(np.trapezoid(Sx, r['y'], axis=1), r['z'])


def test_microstrip_carries_one_watt():
    m = Model(_line([{'h': H, 'er': ER, 'tand': 0.0}], 1), fmin=1e9, fmax=6e9)
    S, _, _, X = m.solve(3e9)
    assert abs(S[0, 0]) < 0.02
    x = drive(m, X, 0)                                     # 1 W incident, port 2 matched
    zs = np.concatenate([np.linspace(0.01e-3, H - 0.01e-3, 10), H + np.geomspace(0.01e-3, 8e-3, 22)])
    r = near_fields(m, x, 3e9, zs, bounds=(9.5e-3, -8e-3, 10.5e-3, 8e-3), cell=0.08e-3)
    ix = np.argmin(abs(r['x'] - 10e-3)); iy = np.argmin(abs(r['y']))
    assert abs(_power(r, ix) - 1.0) < 0.06
    V = abs(np.trapezoid(r['E'][2, :10, iy, ix], zs[:10]))
    assert abs(V / np.sqrt(2 * 50.0) - 1) < 0.06            # |V| = sqrt(2 Z P) on a ~50 ohm line
    # just below and above the trace: little tangential E, and H jumps by the surface current
    r2 = near_fields(m, x, 3e9, [H - 0.03e-3, H + 0.03e-3], bounds=(5e-3, -3e-3, 15e-3, 3e-3), cell=0.08e-3)
    iy = np.argmin(abs(r2['y']))
    Et = np.median(np.abs(r2['E'][:2, 0, iy]).max(0)); Ez = np.median(abs(r2['E'][2, 0, iy]))
    assert Et < 0.1 * Ez
    jump = np.median(abs(r2['H'][1, 0, iy] - r2['H'][1, 1, iy]))
    assert 80 < jump < 200                                  # J at the strip centre, I = 0.2 A over ~1 mm


def test_stripline_is_shielded():
    b = 1.016e-3
    m = Model(_line([{'h': b / 2, 'er': ER, 'tand': 0.0}] * 2, 1, w=0.5e-3, planes=[2]), fmin=1e9, fmax=6e9)
    S, _, _, X = m.solve(3e9)
    x = drive(m, X, 0)
    zs = np.linspace(0.005e-3, b - 0.005e-3, 24)
    r = near_fields(m, x, 3e9, list(zs) + [b + 0.2e-3], bounds=(9.5e-3, -6e-3, 10.5e-3, 6e-3), cell=0.06e-3)
    ix = np.argmin(abs(r['x'] - 10e-3))
    r_in = dict(r, z=zs, E=r['E'][:, :-1], H=r['H'][:, :-1])
    P = _power(r_in, ix)
    assert abs(P - (1 - abs(S[0, 0]) ** 2)) < 0.06
    assert np.abs(r['E'][:, -1]).max() == 0 and np.abs(r['H'][:, -1]).max() == 0
