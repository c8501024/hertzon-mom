"""S-parameters of ports with different impedances are ratios of powers: reciprocal, and without losses unitary."""
import numpy as np
from shapely.geometry import box, mapping

from hertzon_mom import BoardModel, Model, rb_sweep, renorm


def _current_waves(Z, zc):
    """What the solver returns for a network Z on lines zc: I = a - b, V = zc (a + b), S = b / a."""
    z = Z / np.asarray(zc)[:, None]
    return np.linalg.solve(z + np.eye(len(z)), z - np.eye(len(z)))


def test_power_waves_of_a_known_network():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(3, 3)); Z = 40j * (X + X.T)                            # reciprocal, without losses
    zc = np.array([48.0, 13.0, 75.0]); S = _current_waves(Z, zc)
    for z0 in (50.0, [50.0, 12.5, 100.0], zc, None):
        out = renorm(S, zc, z0)
        assert np.allclose(out, out.T) and np.allclose(out.conj().T @ out, np.eye(3))
    r = np.sqrt([50.0, 12.5, 100.0]); z = Z / np.outer(r, r)
    assert np.allclose(renorm(S, zc, r ** 2), (z - np.eye(3)) @ np.linalg.inv(z + np.eye(3)))
    assert np.allclose(renorm(S, zc, None), renorm(S, zc, zc))
    lossy = zc * (1 - 0.01j)                                                    # one impedance: as before
    Zl = lossy[:, None] * ((np.eye(3) + S) @ np.linalg.inv(np.eye(3) - S))
    assert np.allclose(renorm(S, lossy), (Zl - 50 * np.eye(3)) @ np.linalg.inv(Zl + 50 * np.eye(3)))


def test_step_between_ports_of_50_and_12_5_ohm():
    """A line whose width jumps from 50 to about 12.5 ohm, without losses, on both kinds of boards."""
    h, L, wide = 0.508e-3, 10e-3, 6.9e-3
    polys = [mapping(box(0, -0.55e-3, L, 0.55e-3).union(box(L, -wide / 2, 2 * L, wide / 2)))]
    ports = [dict(name="1", ref=[0.0, 0.0], axis="X", width=1.1e-3, dir=[-1.0, 0.0]),
             dict(name="2", ref=[2 * L, 0.0], axis="X", width=wide, dir=[1.0, 0.0])]
    z0 = [50.0, 12.5]
    m = Model(dict(h=h, polys=polys, ports=ports), 3.55, 0.0, fmin=2e9, fmax=3e9)
    f, S, *_ = rb_sweep(m, 2e9, 3e9, ngrid=5, z0=z0)
    b = BoardModel(dict(h=h, polys=polys, ground=[mapping(box(0, -9e-3, 2 * L, 9e-3))], ports=ports,
                        board=mapping(box(0, -9e-3, 2 * L, 9e-3))), 3.55, 0.0, fmax=3e9)
    for S in (S, b.sweep(f, z0=z0, power=False).s):
        assert np.allclose(S[:, 0, 1], S[:, 1, 0], atol=1e-2)
        assert np.allclose((abs(S) ** 2).sum(1), 1.0, atol=1.5e-2)
        assert np.allclose(abs(S[:, 1, 0]), 0.8, atol=0.03)                     # 1 - ((50 - 12.5) / 62.5)^2 of the power
