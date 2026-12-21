import numpy as np
from hertzon_mom.integrals import tri_pot

P = np.array([[0, 0], [1.0, 0.2], [0.3, 0.9]])


def brute(x0, y0, d, n=1500):
    u = (np.arange(n) + 0.5) / n; U, V = np.meshgrid(u, u); m = U + V < 1
    U, V = U[m], V[m]; pts = P[0] + np.outer(U, P[1] - P[0]) + np.outer(V, P[2] - P[0])
    e1, e2 = P[1] - P[0], P[2] - P[0]; w = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0]) / len(U)
    R = np.sqrt((pts[:, 0] - x0) ** 2 + (pts[:, 1] - y0) ** 2 + d * d)
    return np.array([np.sum(w / R), np.sum(w * (pts[:, 0] - x0) / R), np.sum(w * (pts[:, 1] - y0) / R)])


def test_analytic_potential_integrals():
    for x0, y0, d in [(0.4, 0.35, 0), (0.4, 0.35, 0.05), (2, 1, 0), (1.5, 0.3, 0.3), (-0.2, -0.04, 0.0), (0.4, 0.35, 1.0)]:
        a = np.array(tri_pot(P, x0, y0, d)); b = brute(x0, y0, d)
        assert np.abs(a - b).max() < 2e-3 * np.abs(b[0])
