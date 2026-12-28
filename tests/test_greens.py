import numpy as np
from hertzon_mom.greens import FAR, TABLE_STEP, SlabGreens, sommerfeld_far, table_grid, MU0, EPS0
from hertzon_mom.stack import LayeredGreens, Stack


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


def _exact_air(k, r, h):
    """Both potentials of a source at height h over ground in air, over their static factors."""
    R2 = np.hypot(r, 2 * h)
    return np.exp(-1j * k * r) / r - np.exp(-1j * k * R2) / R2


def test_large_board():
    """12 wavelengths: the far coupling must keep amplitude and phase (it was wrong by more than 100 % when the
    remainder was integrated at 160 logarithmic distances only)."""
    f, h = 10e9, 0.508e-3
    r = np.linspace(0.02, 0.36, 2001)
    air = Stack([{'h': h, 'er': 1.0}])
    for g in (SlabGreens(f, 1.0, 0.0, h, 0.36), LayeredGreens(air, f, 1, 1, 0.36)):
        A, q = g.total(r); ex = _exact_air(g.k0, r, h)
        assert (abs(A * 4 * np.pi / MU0 - ex) / abs(ex)).max() < 1e-3
        assert (abs(q * 4 * np.pi * EPS0 - ex) / abs(ex)).max() < 1e-3


def test_far_integral_joins_the_near_one():
    """On a dielectric slab the two integrations agree where one takes over from the other."""
    g = SlabGreens(10e9, 3.66, 0.0037, 0.508e-3, 0.1); k1 = abs(g.k1.real)
    r = np.array([0.9, 1.0, 1.1]) * FAR / k1
    A, q = sommerfeld_far(g._spec, r, g.k0, k1)
    a, p = g._remainder(r)
    tot = [abs(t) for t in g.total(r)]
    assert (abs(A * MU0 / (2 * np.pi) - a) / tot[0]).max() < 1e-3
    assert (abs(q / (2 * np.pi * EPS0) - p) / tot[1]).max() < 1e-4


def test_table_grid_follows_the_board():
    r, n = table_grid(100.0, 0.05)
    assert n == len(r) == 3000                                   # small boards: logarithmic steps only
    r, n = table_grid(400.0, 0.35)
    assert n < len(r) < 8000 and np.diff(r).max() * 400.0 <= TABLE_STEP * 1.001
    assert np.allclose(np.diff(np.log(r[:n])), np.log(r[1] / r[0])) and np.allclose(np.diff(r[n - 1:]), r[-1] - r[-2])


def test_lookup_in_both_parts_of_the_table():
    from hertzon_mom.integrals import _lookup
    r, n = table_grid(400.0, 0.35)
    tab = np.zeros((len(r), 1, 2), complex); tab[:, 0, 0] = np.exp(-400j * r); tab[:, 0, 1] = r
    grid = (np.log(r[0]), np.log(r[1] / r[0]), n, r[n - 1], r[-1] - r[-2]); g = np.zeros((2, 1), complex)
    for x in [2e-7, 1e-4, r[n - 2] * 1.0001, r[n - 1], r[n - 1] * 1.0001, 0.2, 0.35, r[-1]]:
        _lookup(tab, grid, len(r), x * x, np.zeros((1, 2), complex), g)
        assert abs(g[0, 0] - np.exp(-400j * x)) < 1e-3 and abs(g[1, 0] - x) < 1e-3 * x
