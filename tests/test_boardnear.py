"""Magnetic field around a board of finite size."""
import numpy as np
import pytest
from shapely.geometry import Point, box

from hertzon_mom import BoardModel
from hertzon_mom.board import C0, ETA0
from hertzon_mom.boardnear import magnetic_field

from test_board import inverted_f, patch


def test_loop_against_the_law_of_biot_and_savart():
    ring = Point(0, 0).buffer(10.5e-3, 64).difference(Point(0, 0).buffer(9.5e-3, 64)).difference(box(9e-3, -.25e-3, 11e-3, .25e-3))
    geo = dict(h=.5e-3, board=box(-15e-3, -15e-3, 15e-3, 15e-3), polys=[ring],
               ports=[dict(name='1', ref=[10e-3, -.25e-3], dir=[0, 1], width=1e-3, gap=.5e-3)])
    r = BoardModel(geo, 1.05, 0.0).sweep(np.array([1e6, 3e7]))
    z, a = np.array([-20, 1, 2, 5, 10, 20, 50]) * 1e-3, 10e-3
    for k, f in enumerate(r.f):
        H = magnetic_field(r.sources(), f, np.stack([0 * z, 0 * z, z + .5e-3], 1))[..., 0]
        R, jk = np.hypot(a, z), 2j * np.pi * f / C0
        want = (1 - r.s[k, 0, 0]) * np.sqrt(2 / 50) * a * a / 2 / R ** 3 * (1 + jk * R) * np.exp(-jk * R)
        assert abs(H[:, 2] / want - 1).max() < 0.01
        assert abs(H[:, :2]).max() < 0.02 * abs(H[:, 2]).max()


def via_board():
    """A strip over a ground with a wide short to it, 8 mm from the port."""
    board = box(-10e-3, 0, 10e-3, 20e-3)
    return dict(h=1.6e-3, board=board, polys=[box(-2e-3, 4e-3, 2e-3, 16e-3)], ground=[board],
                vias=[dict(x=0.0, y=14e-3, r=0.4e-3)], ports=[dict(name='1', ref=[0, 4e-3], axis='Y', width=4e-3)])


@pytest.mark.parametrize('geo, f', [(patch(40e-3), 2.45e9), (inverted_f(), 2.4e9), (via_board(), 5e8)], ids=['patch', 'inverted-F', 'via'])
def test_far_away_it_is_the_far_field(geo, f):
    """The same sources in space and as a pattern: with this the polarisation currents of the board are complete."""
    r = BoardModel(geo, 4.4, 0.02).sweep([f])
    th, ph = (q.ravel() for q in np.meshgrid(np.radians([0, 45, 80, 90, 130, 180]), np.radians([0, 60, 90, 200]), indexing='ij'))
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    up = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1)
    R = 2000.0
    H = magnetic_field(r.sources(), f, R * n)[..., 0] * R * np.exp(2j * np.pi * f / C0 * R)
    Et, Ep = r.far_field(0, th, ph)
    want = (Et[:, None] * np.cross(n, up) - Ep[:, None] * up) / ETA0
    assert abs(H - want).max() < 0.02 * abs(want).max()
    assert np.allclose(r.magnetic_field(0, R * n[:2]), magnetic_field(r.sources(), f, R * n[:2])[..., 0])
    # half the wave of the port, and another column with nothing
    two = magnetic_field(r.sources(), f, R * n[:3], np.array([[0.5, 0.0]]))
    assert np.allclose(two[..., 0] * R * np.exp(2j * np.pi * f / C0 * R), H[:3] / 2) and not two[..., 1].any()


def test_the_sources_of_a_wide_sweep_give_what_each_frequency_gives_alone():
    f, p = np.linspace(30e6, 1e9, 12), np.array([[0, 0.02, 0.01], [0.02, 0.05, 0.003], [0.05, -0.02, -0.02]])
    r = BoardModel(inverted_f(), 4.4, 0.02).sweep(f)
    for k in (0, 5, 11):
        one = r.magnetic_field(k, p)
        assert np.allclose(magnetic_field(r.sources(), f[k], p)[..., 0], one, rtol=0, atol=1e-6 * abs(one).max())


def test_unknown_frequency():
    r = BoardModel(inverted_f(), 4.4, 0.02).sweep([2.4e9])
    with pytest.raises(ValueError, match='frequency'):
        magnetic_field(r.sources(), 2.5e9, [[0, 0, 0.01]])
