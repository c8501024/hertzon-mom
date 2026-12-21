"""Parallel-plate radiation of vias between two ground planes (TM0 mode)."""
from types import SimpleNamespace
import numpy as np
from hertzon_mom.stack import Stack
from hertzon_mom.solver import via_ppw_geometry
from hertzon_mom.greens import MU0


def _strips(n=4, h=0.5e-3):
    nodes = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, n, endpoint=False)]) * 1e-4
    en = np.array([[k, (k + 1) % n] for k in range(n)])
    return SimpleNamespace(via_edges=np.arange(n), nodes=nodes, edge_nodes=en)


def test_homogeneous_fill():
    st = Stack([{'h': 0.5e-3, 'er': 3.0}, {'h': 0.5e-3, 'er': 3.0}], planes=[2])
    m = _strips()
    c, rho, kf = via_ppw_geometry(m, np.tile([0.0, 0.5e-3], (4, 1)), st, (0.0, 1e-3))
    assert np.isclose(kf, np.sqrt(3.0))
    ell = np.linalg.norm(m.nodes[1] - m.nodes[0])
    # R = omega mu0 h^2 / (4 b) for the whole via (total current = sum of strip currents)
    assert np.isclose(c[0, 0], MU0 * (0.5e-3 * ell) ** 2 / (4e-3))


def test_layered_fill_weights_by_inverse_eps():
    st = Stack([{'h': 0.5e-3, 'er': 2.0}, {'h': 0.5e-3, 'er': 6.0}], planes=[2])
    c, rho, kf = via_ppw_geometry(_strips(), np.tile([0.0, 0.5e-3], (4, 1)), st, (0.0, 1e-3))
    B = 0.5e-3 / 2 + 0.5e-3 / 6
    assert np.isclose(kf, np.sqrt(1e-3 / B))
    he = 1e-3 * (0.5e-3 / 2) / B          # 0.75 of the gap: the low-eps layer carries more of E_z
    ell = np.linalg.norm(_strips().nodes[1] - _strips().nodes[0])
    assert np.isclose(c[0, 0], MU0 * (he * ell) ** 2 / (4e-3))
