"""Vias to ground: wall inductance against the closed form, and the shorted-stub resonance against a line model."""
from types import SimpleNamespace

import numpy as np
from shapely.geometry import box, mapping

from hertzon_mom import Model, renorm, zc_hj
from hertzon_mom.mesh import via_polygon
from hertzon_mom.solver import via_wall_inductance, MU0


def test_via_inductance_closed_form():
    # thin tube of length h over ground = half of a tube of length 2h (image), exact partial self-inductance
    h, r, n = 1.6e-3, 0.3e-3, 32
    c = np.array(via_polygon({'x': 0, 'y': 0, 'r': r, 'n': n}).exterior.coords)[:-1]
    msh = SimpleNamespace(nodes=c, edge_nodes=np.c_[np.arange(n), (np.arange(n) + 1) % n], via_edges=np.arange(n))
    P = np.linalg.norm(c - np.roll(c, -1, 0), axis=1).sum()
    L = via_wall_inductance(msh, h).sum() / P ** 2
    l = 2 * h
    Lt = MU0 / (2 * np.pi) * (l * np.arcsinh(l / r) - np.hypot(l, r) + r) / 2
    assert abs(L / Lt - 1) < 0.01


def test_shorted_stub_follows_via_inductance():
    # shunt stub shorted by a via: scaling the via inductance must shift the notch like a line ended in j*w*L
    h, W, er, Ln, ls = 0.508e-3, 1.0814e-3, 3.66, 30e-3, 12e-3
    g = {'h': h, 'polys': [mapping(box(0, -W / 2, Ln, W / 2).union(box(Ln / 2 - W / 2, -W / 2 - ls, Ln / 2 + W / 2, 0)))],
         'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}, {'name': '2', 'ref': [Ln, 0], 'axis': 'X', 'width': W}],
         'vias': [{'x': Ln / 2, 'y': -ls, 'r': 0.2e-3, 'n': 8}]}
    zc, _ = zc_hj(W, h, er)
    m = Model(g, er, 0.0, fmin=6e9, fmax=9e9)
    L0 = m.Lv.copy(); Lvia = L0.sum() / m.mesh.elen[m.mesh.via_edges].sum() ** 2
    fs = np.linspace(6.8e9, 8.2e9, 29)
    def notch(scale):
        m.Lv = L0 * scale
        s = np.array([abs(renorm(m.solve(f)[0], zc)[1, 0]) for f in fs])
        k = s.argmin(); a, b, c = np.log(s[k - 1:k + 2])
        return fs[k] + (fs[1] - fs[0]) * 0.5 * (a - c) / (a - 2 * b + c)
    f0, f1 = notch(0.0), notch(1.0)
    # line model: beta*l = pi at f0 (ideal short); with the via: beta*l*f/f0 + atan(w L / Zc) = pi
    from scipy.optimize import brentq
    fm = brentq(lambda f: np.pi * f / f0 + np.arctan(2 * np.pi * f * Lvia / zc) - np.pi, 5e9, f0)
    assert f1 < f0 - 2e8
    assert abs(f1 / fm - 1) < 0.01
