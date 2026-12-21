import numpy as np
from hertzon_mom.greens import SlabGreens, MU0, EPS0


def test_free_space_slab_matches_exact_images():
    """eps_r = 1: grounded 'slab' is free space over a ground plane -> exactly one image at 2h."""
    f, h = 5e9, 0.508e-3
    g = SlabGreens(f, 1.0, 0.0, h, 0.05); k = g.k0
    for r in [1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 4.9e-2]:
        A, q = g.total(np.array(r))
        R2 = np.hypot(r, 2 * h)
        Aex = MU0 / (4 * np.pi) * (np.exp(-1j * k * r) / r - np.exp(-1j * k * R2) / R2)
        qex = 1 / (4 * np.pi * EPS0) * (np.exp(-1j * k * r) / r - np.exp(-1j * k * R2) / R2)
        assert abs(A - Aex) / abs(Aex) < 1e-3
        assert abs(q - qex) / abs(qex) < 1e-3
