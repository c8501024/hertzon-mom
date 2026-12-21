"""Ports in any direction in the plane: a line turned by 30 degrees gives the same S as the straight one."""
import numpy as np
from shapely.affinity import rotate
from shapely.geometry import box, mapping

from hertzon_mom.solver import Model


def _line(angle):
    w, L = 1.1e-3, 20e-3
    poly = rotate(box(0, -w / 2, L, w / 2), angle, origin=(0, 0), use_radians=False)
    a = np.radians(angle); d = np.array([np.cos(a), np.sin(a)])
    ports = [dict(name='1', ref=[0.0, 0.0], axis='X', width=w, dir=list(-d)),
             dict(name='2', ref=list(L * d), axis='X', width=w, dir=list(d))]
    return dict(h=0.508e-3, polys=[mapping(poly)], ports=ports)


def test_turned_line_matches_straight_line():
    f = 3e9
    S0 = Model(_line(0.0), 3.66, 0.0, fmin=2e9, fmax=4e9).solve(f)[0]
    S1 = Model(_line(30.0), 3.66, 0.0, fmin=2e9, fmax=4e9).solve(f)[0]
    assert np.abs(S1[1, 0]) > 0.98
    assert np.abs(S1 - S0).max() < 0.02
