import numpy as np
from hertzon_mom.farfield import far_field_from_currents, MU0, EPS0, ETA0, C0


def test_dipole_over_ground_matches_image_theory():
    """eps_r = 1: a short x-directed current element at height h over a ground plane (one image, opposite sign)."""
    f, h, Il = 3e9, 5e-3, 1e-3
    k0 = 2 * np.pi * f / C0
    th = np.linspace(0, np.pi / 2 - 0.01, 30)
    Et, Ep = far_field_from_currents(np.zeros((1, 2)), np.array([Il]), np.array([[1.0, 0.0]]), f, 1.0, 0.0, h, th, np.array([0.0, np.pi / 2]))
    # image theory, e^{jwt}: E_theta(phi=0) = j k0 eta/(4 pi) * Il * cos(theta) * (e^{j k0 h cos} - e^{-j k0 h cos}) (up to sign)
    ref = k0 * ETA0 / (4 * np.pi) * Il * np.cos(th) * 2 * np.sin(k0 * h * np.cos(th))
    assert np.allclose(abs(Et[:, 0]), ref, rtol=1e-6)
    refp = k0 * ETA0 / (4 * np.pi) * Il * 2 * np.sin(k0 * h * np.cos(th))
    assert np.allclose(abs(Ep[:, 1]), refp, rtol=1e-6)
