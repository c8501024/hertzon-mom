"""Boards of finite size at low frequencies, in the band that starts at zero: circuit values, power laws, dense solution."""
import numpy as np
import pytest
from shapely.geometry import Point, box
from test_board import inverted_f, line, patch

import hertzon_mom.boardmodel as boardmodel
from hertzon_mom import BoardModel
from hertzon_mom.board import MU0, Board, Residuals, blas

SIGMA = 5.8e7
F = np.array([1e3, 1e5, 1e6, 1e7])


def impedance(s):
    return 50 * (1 + s) / (1 - s)


def loop(a=10e-3, w=1e-3, gap=0.5e-3):
    """Ring of copper with a port across a gap."""
    ring = Point(0, 0).buffer(a + w / 2, 32).difference(Point(0, 0).buffer(a - w / 2, 32))
    ring = ring.difference(box(a - w, -gap / 2, a + w, gap / 2))
    return dict(h=1.6e-3, board=box(-1.5 * a, -1.5 * a, 1.5 * a, 1.5 * a), polys=[ring],
                ports=[dict(name='1', ref=[a, -gap / 2], dir=[0, 1], width=w, gap=gap)])


def lines(n, length=25e-3, w=1.5e-3):
    """Parallel lines over a ground with a port at both ends of each."""
    x = (np.arange(n) - (n - 1) / 2) * 6e-3
    board = box(x[0] - 6e-3, 0, x[-1] + 6e-3, length)
    return dict(h=0.8e-3, board=board, polys=[box(a - w / 2, 0, a + w / 2, length) for a in x], ground=[board],
                ports=[dict(name='%d%s' % (i, k), ref=[a, y], axis='Y', width=w)
                       for i, a in enumerate(x) for k, y in (('a', 0), ('b', length))])


def test_loop_is_a_coil_with_the_resistance_of_its_copper():
    a, w = 10e-3, 1e-3
    z = impedance(BoardModel(loop(), 4.4, 0.02, sigma=SIGMA, fmax=2e9).sweep(F, power=False).s[:, 0, 0])
    assert z[:2].real == pytest.approx(2 * np.pi * a / (SIGMA * w * 35e-6), rel=0.03)
    # a strip is as good as a thin wire. Its radius is a quarter of the width where the current crowds at the edges, and
    # exp(-3/2) times the width where it is spread evenly
    L = MU0 * a * (np.log(8 * a / (w * np.array([np.exp(-1.5), 1 / 4]))) - 2)
    assert z.imag[[0, -1]] / (2 * np.pi * F[[0, -1]]) == pytest.approx(L, rel=0.02)
    ideal = impedance(BoardModel(loop(), 4.4, 0.02, fmax=2e9).sweep(F, power=False).s[:, 0, 0])
    assert ideal.imag / (2 * np.pi * F) == pytest.approx(np.full(len(F), L[1]), rel=0.01)
    assert abs(ideal.real).max() < 1e-3


def test_patch_is_a_capacitor():
    geo = patch(40e-3, 0.2e-3, 0.38e-3, 0.2e-3)
    y = 1 / impedance(BoardModel(geo, 4.4, 0.02, sigma=SIGMA, fmax=2e9).sweep(F, power=False).s[:, 0, 0])
    plates = 8.854e-12 * 4.4 * geo['polys'][0].area / geo['h']
    assert y.imag / (2 * np.pi * F) == pytest.approx(1.025 * plates, rel=0.015)
    assert y.real / y.imag == pytest.approx(0.02, rel=0.05)


def test_powers_follow_the_frequency():
    """A short line between two matched ports: the current and the voltage are the same at all low frequencies, so the loss
    in the substrate grows with the frequency, the radiated power, from a loop as from a dipole, with its fourth power."""
    f = np.array([1e3, 20e6, 40e6, 80e6])
    r = BoardModel(line(), 4.4, 0.02, sigma=SIGMA, fmax=2e9).sweep(f)
    ratio = {k: x[2:, 0] / x[1:-1, 0] for k, x in r.balance.items()}
    assert ratio['substrate'] == pytest.approx(2, rel=0.01)
    assert ratio['radiated'] == pytest.approx(16, rel=0.05)
    assert ratio['copper'] == pytest.approx(2 ** 0.5, rel=0.15)
    direct = 40e-3 / (SIGMA * 35e-6) * (1 / 3e-3 + 1 / 30e-3)
    assert 100 * (1 / r.s[0, 1, 0] - 1).real == pytest.approx(direct, rel=0.15)
    assert r.balance['copper'][0, 0] == pytest.approx(1 - (abs(r.s[0, :, 0]) ** 2).sum(), rel=0.01)


@pytest.mark.parametrize('geo', [inverted_f(), line()], ids=['inverted-F', 'line'])
def test_joins_the_bands_above(geo, monkeypatch):
    m = BoardModel(geo, 4.4, 0.02, sigma=SIGMA, fmax=3e9)
    (_, top), = m.bands([1e6])
    f = np.array([0.6, 0.8, 0.999]) * top
    low = m.sweep(np.append(1e6, f), power=False)
    monkeypatch.setattr(boardmodel, 'LOW', 0)
    usual = m.sweep(np.append(f, 1.4 * top), power=False)
    assert len(low.boards) == len(usual.boards) == 1 and low.boards[0].top and not usual.boards[0].top
    assert abs(low.s[1:] - usual.s[:3]).max() < 5e-4


@pytest.mark.parametrize('sigma', [SIGMA, 1e5, None], ids=['copper', 'poor', 'ideal'])
def test_agrees_with_the_dense_solution(sigma):
    m = BoardModel(inverted_f(), 4.4, 0.02, sigma=sigma, fmax=3e9)
    f = np.array([1e3, 1e6, 1e8, 1e9])
    r = m.sweep(f, power=False)
    o, (_, top) = m.layout, m.bands([1e6])[0]
    with blas(1):
        b = Board(m.geo['h'], m.geo['er'], o.sheets, o.ring(0, top), top, gaps=m.gaps, copper=m.copper)
        w, load, _ = b.terms(f)
        Z = np.concatenate([sum(b.times(x, part) for part, x in enumerate(b.split(np.eye(b.N)[:, i:i + 64])))
                            for i in range(0, b.N, 64)], 1)
        R = np.tensordot(load, b.R, 1)
        # the loss of a poor conductor is far from that in the preconditioner: a larger error there
        for k in range(len(f)):
            z = Z @ w[k]
            s = abs(np.diag(z)) ** -0.5
            x = -np.linalg.solve(z * s * s[:, None], R[k].T * s[:, None]) * s[:, None]
            assert abs(b.scattering(R[k] @ x, load[k], f[k], np.full(1, 50.0)) - r.s[k]).max() < 5e-4
    assert r.error.max() < 5e-4


def test_loss_of_a_thin_board():
    """The loss is a part of 1e-5 of the matrix here, and got lost with complex vectors in the basis."""
    m = BoardModel(patch(40e-3, 0.05e-3, 0.095e-3, 0.05e-3), 4.4, 0.005, sigma=SIGMA, fmax=3e9)
    (_, top), = m.bands([1e6])
    f = np.array([1e6, 2e6, 0.9 * top, 0.999 * top])
    low = m.sweep(f)
    r = low.balance['copper'][:2, 0] / abs(1 - low.s[:2, 0, 0]) ** 2  # over the square of the current
    assert 0 < r[0] < r[1] < 1.15 * r[0]
    assert m.bands(f[2:]) == m.bands([1e6])      # no usual band there on such a board
    usual = m.sweep(np.linspace(1.001, 1.9, 7) * top)
    assert usual.balance['copper'][0, 0] == pytest.approx(low.balance['copper'][3, 0], rel=0.05)


def test_currents_without_charge():
    m = BoardModel(line(), 4.4, 0.02, fmax=2e9)
    o, (_, top) = m.layout, m.bands([1e6])[0]
    b = Board(m.geo['h'], m.geo['er'], o.sheets, o.ring(0, top), top, o.walls, o.vias)
    x = np.random.default_rng(0).normal(size=(b.N, 2)) @ [[1, 1j], [0, 1]]
    y, z = b.split(x)
    assert abs(b.own.D @ z).max() < 1e-9 * abs(b.own.D @ x).max()
    assert abs(y.conj().T @ z).max() < 1e-9 * np.linalg.norm(x) ** 2
    assert abs(b.split(y)[1]).max() < 1e-9 * abs(x).max()
    assert abs(z[b.own.free]).max() == 0 and b.own.free.sum() > 500  # the currents around the board
    # a current of the ports leaves charges on one triangle of every piece of metal at most
    q = abs(b.charges() @ (b.scale[:, None] * b.driven))
    assert (q > 1e-6 * q.max()).sum(0).max() <= 2


def test_largest_residuals_from_random_combinations():
    rng = np.random.default_rng(1)
    D, c = (rng.normal(size=s) @ [1, 1j] for s in ((300, 12, 2), (12, 60, 2)))
    c = c * 0.3 ** np.arange(12)[:, None]
    r, s, v = Residuals(D, c).main()
    exact = np.linalg.svd(D @ c, full_matrices=False)
    assert s[:4] == pytest.approx(exact[1][:4], rel=1e-3)
    assert abs(r[:, :4] @ (s[:4, None] * v[:4]) - exact[0][:, :4] @ (exact[1][:4, None] * exact[2][:4])).max() < 0.03 * s[3]


def test_direct_currents_have_the_least_loss():
    """The currents with which a sweep starts are the direct ones. Along a line none has less loss: a closed loop on top has no
    loss in common with them. In a ring with a gap this loss is the power that the voltage of the gap gives to the loop."""
    for geo in (line(), loop()):
        m = BoardModel(geo, 4.4, 0.02, sigma=SIGMA, fmax=2e9)
        o, (_, top) = m.layout, m.bands([1e6])[0]
        b = Board(m.geo['h'], m.geo['er'], o.sheets, o.ring(0, top), top, o.walls, o.vias, m.gaps, m.copper)
        z = b.split(np.random.default_rng(0).normal(size=(b.N, 3)))[1]
        S = b.loss.multiply(b.scale[:, None]).multiply(b.scale).tocsr()
        loss = lambda x, y: x.T @ (S[:len(x), :len(y)] @ y)
        size = np.sqrt(np.diag(loss(z, z)))
        if m.gaps:
            assert b.begin.shape[1] == 1
            x = b.begin / np.sqrt(loss(b.begin, b.begin))
            drive = b.R[-1].real @ np.column_stack([x, z])
            assert drive[0, 1:] / drive[0, 0] == pytest.approx(loss(x, z)[0], abs=1e-6 * size.max())
        else:
            x = b.driven[:, :1] - b.driven[:, 1:]
            assert abs(loss(x, z) / size).max() < 1e-6 * np.sqrt(loss(x, x)[0, 0])
            assert b.begin.shape[1] == 0


def test_milliohms_of_several_lines():
    """The resistance of lines with a port at both ends: it is right from the start, not only with a small tolerance."""
    m, n = BoardModel(lines(3), 4.4, 0.02, sigma=SIGMA, fmax=2e9), np.arange(3)
    f = np.append(F[:2], np.linspace(0.05e9, 1e9, 9))
    direct = 25e-3 / (SIGMA * 35e-6) * (1 / 1.5e-3 + 1 / 24e-3)
    out = [100 * (1 / m.sweep(f, power=False, tol=tol).s[0, 2 * n + 1, 2 * n] - 1).real for tol in (1e-2, 1e-6)]
    assert out[1] == pytest.approx(np.full(3, direct), rel=0.12)
    assert out[1][0] == pytest.approx(out[1][2], rel=1e-3)  # the outer ones are alike
    assert out[0] == pytest.approx(out[1], rel=1e-3)


def test_many_vectors_do_no_harm():
    m = BoardModel(lines(2, 15e-3), 4.4, 0.02, sigma=SIGMA, fmax=2e9)
    o, (_, top) = m.layout, m.bands([1e6])[0]
    b = Board(m.geo['h'], m.geo['er'], o.sheets, o.ring(0, top), top, o.walls, o.vias, m.gaps, m.copper)
    f = np.append(F, [1e8, 1e9])
    few = b.sweep(f, tol=1e-6)
    many = b.sweep(f, tol=0, most=250)
    assert b.steps > 400
    assert abs(many - few).max() < 5e-6
    assert max(np.linalg.svd(s)[1].max() for s in many) < 1


def test_several_ports_are_reciprocal_and_passive():
    f = np.append(F, np.linspace(0.05e9, 2e9, 14))
    r = BoardModel(lines(3), 4.4, 0.02, sigma=SIGMA).sweep(f)
    assert len(r.boards) == 2
    assert abs(r.s - r.s.transpose(0, 2, 1)).max() < 1e-6
    assert max(np.linalg.svd(s)[1].max() for s in r.s) < 1
    assert abs(r.s[0, 1, 0] - 1) < 1e-3 and abs(r.s[0, 2:, 0]).max() < 1e-3
    steps = np.diff(np.unwrap(np.angle(r.s[4:, 1, 0])))
    assert steps.std() < 0.03 * abs(steps.mean())
