import numpy as np
from hertzon_mom import write_touchstone


def test_touchstone_two_port(tmp_path):
    f = np.array([1e9, 2e9]); S = np.zeros((2, 2, 2), complex); S[:, 1, 0] = 0.5j; S[:, 0, 0] = 0.1
    p = tmp_path / 'x.s2p'; write_touchstone(p, f, S)
    a = np.loadtxt(p, comments=['!', '#'])
    assert a.shape == (2, 9) and a[0, 1] == 0.1 and a[0, 4] == 0.5
