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


def test_samples_on_a_stack_match_the_single_slab_formula():
    """far_field_from_samples (layered stack, any directions) gives the grounded-slab result of
    far_field_from_currents for one layer, and nothing below the ground plane."""
    from hertzon_mom.farfield import far_field_from_samples
    from hertzon_mom.stack import Stack
    f, h, er, tand = 2.4e9, 1.6e-3, 4.4, 0.02
    rng = np.random.default_rng(3)
    pts = rng.uniform(-0.02, 0.02, (40, 2)); w = rng.uniform(1e-6, 2e-6, 40)
    J = rng.normal(size=(40, 2)) + 1j * rng.normal(size=(40, 2))
    th = np.linspace(0.05, np.pi / 2 - 0.05, 12); ph = np.linspace(0, 2 * np.pi, 9)
    Et0, Ep0 = far_field_from_currents(pts, w, J, f, er, tand, h, th, ph)
    T, P = np.meshgrid(th, ph, indexing='ij')
    st = Stack([{'h': h, 'er': er, 'tand': tand}])
    Et1, Ep1 = far_field_from_samples(st, [{'pts': pts, 'w': w, 'J': J, 'interface': 1}], f, T, P)
    assert np.allclose(Et1, Et0, rtol=1e-6, atol=1e-12) and np.allclose(Ep1, Ep0, rtol=1e-6, atol=1e-12)
    Eb, _ = far_field_from_samples(st, [{'pts': pts, 'w': w, 'J': J, 'interface': 1}], f, np.array([2.0]), np.array([0.3]))
    assert Eb[0] == 0
