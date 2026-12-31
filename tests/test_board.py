"""Boards of finite size (BoardModel) against 3D FEM references, conservation laws and line theory."""
import platform

import gmsh
import numpy as np
import pytest
from shapely.affinity import translate
from shapely.geometry import Point, box, mapping
from shapely.ops import unary_union

import hertzon_mom.board as solver
import hertzon_mom.boardmesh as boardmesh
import hertzon_mom.boardmodel as boardmodel
from hertzon_mom import BoardModel, sweep, zc_hj
from hertzon_mom.board import C0, ETA0, MU0, far_fields
from hertzon_mom.boardmesh import Layout, coarse, triangulate

MM = 1e-3


def patch(size, h=1.6e-3, WF=3e-3, GAP=1e-3):
    """Inset-fed patch on FR4, board of size x size with ground on all of it."""
    W, L, INS = 37.3e-3, 28.5e-3, 8e-3
    F = (size - L) / 2
    m = unary_union([box(-W / 2, F, W / 2, F + L).difference(box(-WF / 2 - GAP, F, WF / 2 + GAP, F + INS)),
                     box(-WF / 2, 0, WF / 2, F + INS)])
    board = box(-size / 2, 0, size / 2, size)
    return dict(h=h, board=board, polys=[m], ground=[board], ports=[dict(name='1', ref=[0, 0], axis='Y', width=WF)])


def inverted_f():
    """Printed inverted-F antenna 1 mm from the edge of the board, ground and antenna on top, port across the gap."""
    L, s, H, w, g, B, G = 20.8947e-3, 2.8e-3, 4e-3, 0.8e-3, 0.5e-3, 30e-3, 40e-3
    x0 = B - L - 1e-3
    x1 = x0 + s
    metal = [box(0, 0, B, G), box(x0, G, x0 + w, G + H), box(x0, G + H - w, x0 + L, G + H),
             box(x1, G + g, x1 + w, G + H - w)]
    return dict(h=1.6e-3, board=box(0, 0, B, G + H + 1e-3), polys=metal,
                ports=[dict(name='1', ref=[x1 + w / 2, G], dir=[0, 1], width=w, gap=g)])


def line(length=40e-3, width=3e-3, h=1.6e-3, edge=0.0):
    board = box(-15e-3, 0, 15e-3, length)
    return dict(h=h, board=board, polys=[box(-width / 2, edge, width / 2, length - edge)], ground=[board],
                ports=[dict(name='in', ref=[0, edge], axis='Y', width=width),
                       dict(name='out', ref=[0, length - edge], axis='Y', width=width)])


@pytest.mark.parametrize('geo, f, fem', [
    # S11 of adaptive 3D FEM with lumped ports, finest mesh
    (patch(40e-3), (2.2, 2.3, 2.4, 2.45, 2.5, 2.6, 2.7), (0.874 + 0.275j, 0.803 - 0.037j, 0.258 - 0.216j, 0.012 + 0.139j,
                                                         0.171 + 0.487j, 0.62 + 0.53j, 0.823 + 0.354j)),
    (inverted_f(), (2.1, 2.2, 2.3, 2.4, 2.5, 2.7, 3.0), (0.642 + 0.207j, 0.465 + 0.002j, 0.206 - 0.068j, -0.03 + 0j,
                                                        -0.189 + 0.151j, -0.263 + 0.518j, 0.006 + 0.846j))],
    ids=['patch', 'inverted-F'])
def test_antenna_on_a_small_board_agrees_with_fem(geo, f, fem):
    r = BoardModel(geo, 4.4, 0.02).sweep(np.array(f) * 1e9, power=False)
    assert abs(r.s[:, 0, 0] - fem).max() < 0.085


def test_ring_beside_an_antenna_without_ground(monkeypatch):
    """The field of an antenna at the edge of the board reaches far into the ring, which has to be fine enough there."""
    f = np.linspace(2.2e9, 2.7e9, 6)
    s = BoardModel(inverted_f(), 4.4, 0.02).sweep(f, power=False).s
    monkeypatch.setattr(Layout, 'RING', (0.3, 90, (0.25, 0.25), 12, 8))
    assert abs(s - BoardModel(inverted_f(), 4.4, 0.02).sweep(f, power=False).s).max() < 0.01


@pytest.mark.parametrize('h, f0', [(0.1e-3, 2.4912e9), (0.05e-3, 2.4749e9)], ids=['0.1 mm', '0.05 mm'])
def test_patch_on_a_board_much_thinner_than_its_triangles(h, f0):
    """The resonance lies where ever finer meshes put it. The triangles are 6 mm long: with meshes of their own on the two
    faces it came out 1.6 % too low on 0.1 mm and anywhere on 0.05 mm."""
    f = np.linspace(2.44e9, 2.54e9, 41)
    m = BoardModel(patch(50e-3, h, 1.9 * h, h), 4.4, 0.005, sigma=5.8e7, fmax=2.6e9)
    top, bottom = ({complex(*c) for c in np.round(p.c * 1e9)} for p in (m.layout.top, m.layout.bottom))
    assert top < bottom                          # the same triangles below the patch
    s = abs(m.sweep(f, power=False).s[:, 0, 0])
    k = np.argmin(s[1:-1]) + 1
    a, b, _ = np.polyfit(f[k - 1:k + 2] / f0, s[k - 1:k + 2], 2)
    assert -b / 2 / a == pytest.approx(1, abs=0.002)


def test_power_without_loss_is_radiated_or_reflected():
    r = BoardModel(inverted_f(), 4.4).sweep(np.linspace(2e9, 3.6e9, 17))
    assert len(r.boards) == 2                    # also at the ends of the bands
    assert r.balance['radiated'] / (1 - r.balance['reflected']) == pytest.approx(1, abs=0.01)
    assert r.balance['radiated'][4, 0] > 0.95
    a = r.antenna_parameters(4)                  # the pattern on the whole sphere has the same power
    assert a['total_efficiency'] == pytest.approx(r.balance['radiated'][4, 0], abs=0.005)
    assert 1.5 < a['max_directivity_dBi'] < 5


def test_the_ground_shields_the_back_of_a_patch():
    r = BoardModel(patch(60e-3), 4.4, 0.02, sigma=5.8e7).sweep([2.47e9])
    front, back = (np.sum(np.abs(r.far_field(0, t, 0.0)) ** 2) for t in (0.0, np.pi))
    assert 8 < 10 * np.log10(front / back) < 25
    U = np.sum(np.abs(r.far_field(0, 0.0, 0.0)) ** 2) / (2 * ETA0)
    assert 4 * np.pi * U < 10 ** 0.7 * r.balance['radiated'][0, 0]  # directivity below 7 dBi
    assert sum(v[0, 0] for v in r.balance.values()) == pytest.approx(1, abs=1e-12)
    assert 0.3 < r.balance['substrate'][0, 0] < 0.6
    assert 0.01 < r.balance['copper'][0, 0] < 0.1


def test_line_with_two_ports():
    f = np.array([1.0e9, 2.0e9, 2.5e9])
    h, w = 0.508e-3, 1.08e-3
    r = BoardModel(line(width=w, h=h), 3.66, sigma=5.8e7).sweep(f)
    assert abs(r.s - r.s.transpose(0, 2, 1)).max() < 1e-9
    assert abs(r.s[:, 0, 0]).max() < 0.05
    zc, ee = zc_hj(w, h, 3.66)
    phase = -np.unwrap(np.angle(r.s[:, 1, 0]))
    assert phase == pytest.approx(2 * np.pi * f / C0 * np.sqrt(ee) * 40e-3, rel=0.03)
    # resistance of strip and ground: 1.02 / mm times the surface resistance, exact static solution with 35 um of copper
    rs = np.sqrt(np.pi * f * MU0 / 5.8e7)
    assert r.balance['copper'][:, 0] == pytest.approx(1.02e3 * rs * 40e-3 / zc, rel=0.08)
    assert r.balance['radiated'].max() < 0.01


def test_currents_carry_the_port_current():
    """At a low frequency the current is the same along the line, and it returns through the ground."""
    r = BoardModel(line(), 4.4, 0.0, fmax=2e9).sweep([0.1e9])
    for sheet, sign in (('top', 1), ('bottom', -1)):
        c = r.currents(0, 0, sheet)
        mean = (c['J'][:, 1] * c['area']).sum() / 40e-3
        assert sign * mean.real == pytest.approx(np.sqrt(2 / 50), rel=0.02)
        assert abs(mean.imag) < 0.1 * abs(mean.real)


def test_via_ends_a_line():
    """A line to a via is an inductor at low frequencies."""
    w, h = 3e-3, 1.6e-3
    board = box(-15e-3, 0, 15e-3, 30e-3)
    geo = dict(h=h, board=board, polys=[box(-w / 2, 0, w / 2, 20.5e-3)], ground=[board],
               ports=[dict(name='1', ref=[0, 0], axis='Y', width=w)], vias=[dict(x=0, y=20e-3, r=0.5e-3)])
    f = np.array([0.1e9, 0.3e9])
    s = BoardModel(geo, 4.4).sweep(f, power=False).s[:, 0, 0]
    z = 50 * (1 + s) / (1 - s)
    zc, ee = zc_hj(w, h, 4.4)
    line_only = zc * np.tan(2 * np.pi * f / C0 * np.sqrt(ee) * 20e-3)
    extra = (z.imag - line_only) / (2 * np.pi * f)
    assert abs(z.real).max() < 0.05
    assert ((0.3e-9 < extra) & (extra < 1.0e-9)).all()  # the via and the port


def test_bands_join_and_ports_keep_their_order():
    geo = line(length=60e-3)
    f = np.linspace(1e9, 4e9, 13)
    r = BoardModel(geo, 4.4, 0.02).sweep(f, power=False)
    assert len(r.boards) > 1
    one = BoardModel(geo, 4.4, 0.02, fmax=4e9).sweep(f[6:7], power=False)
    assert abs(one.s[0] - r.s[6]).max() < 0.01
    steps = np.diff(np.unwrap(np.angle(r.s[:, 1, 0])))
    assert steps.std() < 0.05 * abs(steps.mean())
    geo['ports'] = [dict(name='gap', ref=[0, 29.5e-3], dir=[0, 1], width=3e-3, gap=1e-3), *geo['ports']]
    geo['polys'] = [p.difference(box(-2e-3, 29.5e-3, 2e-3, 30.5e-3)) for p in geo['polys']]
    q = BoardModel(geo, 4.4, 0.02).sweep([1e9], z0=[100, 50, 50], power=False)
    assert q.names == ['gap', 'in', 'out']
    # a series port of 100 ohms between two lines of 50 ohms takes half of the power, the two sides with opposite signs
    assert abs(q.s[0, 0, 0]) < 0.1
    assert abs(q.s[0, 1:, 0]) == pytest.approx([0.70, 0.70], abs=0.03)
    assert np.real(q.s[0, 1, 0] / q.s[0, 2, 0]) < -0.8


def test_dictionary_with_geojson_through_sweep():
    geo = patch(40e-3)
    geo = {**geo, 'board': mapping(geo['board']), 'polys': [mapping(p) for p in geo['polys']],
           'ground': [mapping(p) for p in geo['ground']]}
    f, S, info = sweep(geo, 4.4, 0.02, 2.3e9, 2.6e9, npoints=61)
    assert S.shape == (61, 1, 1)
    assert f[abs(S[:, 0, 0]).argmin()] == pytest.approx(2.436e9, rel=0.004)
    assert info['unknowns'] > 1000


def test_messages_for_impossible_ports():
    geo = line()
    geo['ground'] = []
    with pytest.raises(ValueError, match='port in: no metal on the bottom'):
        BoardModel(geo, 4.4, fmax=1e9)
    geo = inverted_f()
    geo['ports'][0]['gap'] = 0.4e-3
    with pytest.raises(ValueError, match='no metal at its far end'):
        BoardModel(geo, 4.4, fmax=1e9)
    with pytest.raises(ValueError, match="needs 'board'"):
        BoardModel(dict(h=1e-3, polys=[], ports=[]), 4.4)


def test_arcs_keep_their_area_with_few_corners():
    circle = Point(0, 0).buffer(17e-3, 64)
    P = coarse(circle.exterior, 5e-3, 0.08e-3)
    assert 24 < len(P) < 48
    x, y = P.T
    area = 0.5 * abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())
    assert area == pytest.approx(circle.area, rel=1e-3)
    square = box(0, 0, 1e-3, 1e-3)
    assert len(coarse(square.exterior, 1e-5, 1e-5)) == 4


def test_triangles_follow_the_lines():
    region = box(0, 0, 10e-3, 6e-3)
    v, t = triangulate(region, [box(2e-3, 2e-3, 5e-3, 4e-3).exterior], lambda p: np.full(len(p), 2e-3))
    P = v[t]
    d = P[:, 1:] - P[:, :1]
    area = (d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]) / 2
    assert area.min() > 0 and area.sum() == pytest.approx(region.area)
    c = P.mean(1)
    inside = (abs(c - [3.5e-3, 3e-3]) < [1.5e-3, 1e-3]).all(1)
    assert area[inside].sum() == pytest.approx(6e-6)


def test_threads_of_the_mesher(monkeypatch):
    """One thread on ARM, where several can stop the program (boardmesh.THREADS); the triangles do not depend on it."""
    arm = platform.machine().lower() in ('arm64', 'aarch64')
    assert not arm or boardmesh.THREADS == 1
    used, real, option = [], gmsh.option.setNumber, 'General.NumThreads'
    monkeypatch.setattr(gmsh.option, 'setNumber', lambda k, x: (used.append(x) if k == option else None, real(k, x))[1])
    s = []
    for n in (1,) if arm else (1, 4):
        monkeypatch.setattr(boardmesh, 'THREADS', n)
        s.append(BoardModel(patch(40e-3), 4.4, 0.02, fmax=2.5e9).layout)
        assert used and set(used) == {n}
        used.clear()
    for a, b in zip(s[0].sheets.values(), s[-1].sheets.values()):
        assert np.array_equal(a.c, b.c)


def test_far_fields_of_a_sweep_wherever_the_board_lies():
    """Many frequencies at once give what each one gives alone, down to the horizon, and a board far from the origin has
    the same power balance and the same pattern, times the phase of its place."""
    geo = inverted_f()
    x, y = 0.3, -0.2
    t = lambda q: translate(q, x, y)
    far = {**geo, 'board': t(geo['board']), 'polys': [t(q) for q in geo['polys']],
           'ports': [{**p, 'ref': [p['ref'][0] + x, p['ref'][1] + y]} for p in geo['ports']]}
    f = np.linspace(2e9, 3e9, 21)
    a, b = (BoardModel(g, 4.4, 0.02).sweep(f) for g in (geo, far))
    assert abs(a.balance['radiated'] - b.balance['radiated']).max() < 2e-3
    th, ph = (q.ravel() for q in np.meshgrid(np.radians([0, 60, 90, 130]), np.radians([0, 90, 200]), indexing='ij'))
    E = np.array(far_fields(a.sources(), th, ph))
    assert E.shape == (2, 21, 12, 1)
    one = np.array([a.far_field(k, th, ph) for k in range(21)]).transpose(1, 0, 2)
    assert abs(E[..., 0] - one).max() < 1e-3 * abs(one).max()
    phase = np.exp(2j * np.pi * f[7] / C0 * np.sin(th) * (np.cos(ph) * x + np.sin(ph) * y))
    assert abs(np.array(b.far_field(7, th, ph)) - one[:, 7] * phase).max() < 5e-3 * abs(one).max()


@pytest.mark.parametrize('f', [np.linspace(30e6, 1e9, 30), np.r_[np.linspace(30e6, 0.9e9, 8), np.linspace(0.92e9, 1e9, 22)],
                               np.geomspace(30e6, 1e9, 30)], ids=['even', 'most at the top', 'logarithmic'])
def test_far_fields_of_a_wide_band_where_little_radiates(f):
    """At 30 MHz the currents of a small antenna nearly cancel. Its far field is right there as well, wherever the frequencies
    of the sweep lie."""
    r = BoardModel(inverted_f(), 4.4, 0.02).sweep(f)
    assert len(r.boards) == 1
    th, ph = (q.ravel() for q in np.meshgrid(np.radians([0, 60, 90, 130]), np.radians([0, 90, 200]), indexing='ij'))
    E = np.array(far_fields(r.sources(), th, ph))[..., 0]
    one = np.array([r.far_field(k, th, ph) for k in range(len(f))]).transpose(1, 0, 2)
    assert (abs(E - one).max((0, 2)) < 1e-3 * abs(one).max((0, 2))).all()
    assert abs(one[:, 0]).max() < 1e-3 * abs(one[:, -1]).max()


def test_many_frequencies_a_few_at_a_time(monkeypatch):
    """Every frequency has a matrix of its own in the reduced basis: thousands of them with many ports would not fit into memory together. Small
    pieces give what one large one gives, also when the directions of a pattern are more than one piece."""
    f, (t, p) = np.linspace(30e6, 1e9, 130), np.meshgrid(np.linspace(0, np.pi, 7), np.linspace(0, 6, 9), indexing='ij')
    r, rng, out = BoardModel(line(20e-3), 4.4, 0.02).sweep(f, z0=(50, 20)), np.random.default_rng(1), []
    n, board = 25, r.boards[0]
    x = [rng.normal(size=s) + 1j * rng.normal(size=s) for s in ((130, 3), (130, 4), (130, n), (3, n, n), (4, 2, n))]
    for piece in (1e12, 2e4):
        monkeypatch.setattr(solver, 'PIECE', piece)
        out.append([*board.solutions(*x), board.radiated(), *far_fields(r.sources(), t.ravel(), p.ravel())])
        assert (len(solver.pieces(130, 16 * n ** 2)) == 1) == (32 * len(t.ravel()) * board.x.shape[2] < piece) == (piece > 1e6)
    for a, b in zip(*out):
        assert a.shape == b.shape and abs(a - b).max() < 1e-12 * abs(a).max()
    assert solver.pieces(5, 1e4) == [slice(0, 2), slice(2, 4), slice(4, 5)] and solver.pieces(2, 1e9) == [slice(0, 1), slice(1, 2)]


def test_pattern_of_a_patch_goes_on_through_the_horizon():
    """E-plane of the patch on the board of 40 x 40 mm at 2.45 GHz against 3D FEM."""
    r = BoardModel(patch(40e-3), 4.4, 0.02, sigma=5.8e7).sweep([2.45e9])
    th = np.radians([0, 30, 60, 80, 90, 100, 120, 150, 180])
    e = 20 * np.log10(abs(r.far_field(0, th, np.pi / 2)[0]))
    assert e - e[0] == pytest.approx([0, -1.2, -4.6, -8.1, -10.1, -12.1, -13.3, -9.3, -7.4], abs=0.5)


def test_says_where_s_may_be_wrong(monkeypatch):
    f = [4e6, 0.6e9, 1.2e9, 2.4e9]
    m, said = BoardModel(inverted_f(), 4.4, 0.02, sigma=5.8e7), []
    r = m.sweep(f, power=False, warn=said.append)
    assert r.error.max() < 1e-3 and not said
    monkeypatch.setattr(boardmodel, 'UNSURE', 1e-9)
    m.sweep(f, power=False, warn=said.append)
    assert len(said) == len(r.boards) and said[0].startswith('0.004 to 0.6 GHz: S may be off by')


def test_board_is_solved_when_the_free_memory_is_unknown(monkeypatch):
    model, f = BoardModel(inverted_f(), 4.4, 0.02), np.array([2.4e9])
    known = model.sweep(f, power=False).s
    monkeypatch.setattr(boardmodel, '_free_memory', lambda: 0.0)
    assert np.allclose(model.sweep(f, power=False).s, known, atol=1e-9)
    monkeypatch.setattr(boardmodel, '_free_memory', lambda: 1.0)
    with pytest.raises(MemoryError):
        model.sweep(f, power=False)
