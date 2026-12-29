"""Boards of finite size with several layers (BoardModel) against 3D FEM references, a static solution, conservation of
power and the same board described in another way."""
import numpy as np
import pytest
from shapely.geometry import box

from hertzon_mom import BoardModel, sweep
from hertzon_mom.board import far_fields
from test_board import inverted_f, line, patch

MM = 1e-3


def rect(x, y, dx, dy):
    return box(x * MM, y * MM, (x + dx) * MM, (y + dy) * MM)


def layers(*of):
    return [dict(h=h * MM, er=er, tand=tand) for h, er, tand in of]


def aperture_patch():
    """Patch on the upper layer, fed through a slot in the ground between the layers by a line on the underside."""
    ground = rect(0, 0, 50, 50)
    return dict(layers=layers((0.508, 3.55, 0.0027), (1.6, 2.2, 0.0009)), board=ground,
                metal={0: [rect(25 - 0.565, 3, 1.13, 29.5)], 1: [ground.difference(rect(19.5, 24.5, 11, 1))],
                       2: [rect(13, 15.5, 24, 19)]},
                ports=[{'name': '1', 'ref': [25 * MM, 3 * MM], 'dir': [0, -1], 'width': 1.13 * MM, 'from': 1, 'to': 0}])


def inverted_f_on_four_layers():
    """Inverted-F antenna on the top of a board with four metal layers, ground on all of them, joined by vias."""
    ground, x = rect(0, 0, 30, 40), (8.1053, 10.9053)
    return dict(layers=layers((0.2, 4.1, 0.015), (1.1, 4.6, 0.02), (0.2, 4.1, 0.015)), board=rect(0, 0, 30, 45),
                metal={0: [ground], 1: [ground], 2: [ground],
                       3: [ground, rect(x[0], 40, 0.8, 4), rect(x[0], 43.2, 20.8947, 0.8), rect(x[1], 40.5, 0.8, 2.7)]},
                vias=[dict(x=a * MM, y=b * MM, r=0.25 * MM) for a, b in
                      ((1, 39), (9.5, 39), (15, 39), (22, 39), (29, 39), (1, 1), (15, 1), (29, 1))],
                ports=[dict(name='1', ref=[(x[1] + 0.4) * MM, 40 * MM], dir=[0, 1], width=0.8 * MM, gap=0.5 * MM, layer=3)])


def stacked(geo, er, tand, parts, below=(), above=()):
    """A board with one layer as several: the layer in parts, and layers (thickness, eps_r) below and above it."""
    lo, hi = len(below), len(below) + len(parts)
    ports = [{**p, **({'layer': hi} if p.get('gap') else {'from': lo, 'to': hi})} for p in geo['ports']]
    return dict(layers=[dict(h=h, er=e) for h, e in below] + [dict(h=geo['h'] * p, er=er, tand=tand) for p in parts]
                + [dict(h=h, er=e) for h, e in above], board=geo['board'], ports=ports,
                metal={hi: geo['polys'], **({lo: geo['ground']} if geo.get('ground') else {})},
                vias=[{**v, 'from': lo, 'to': hi} for v in geo.get('vias') or []])


def turned(geo):
    """The board upside down."""
    N = len(geo['layers'])
    return {**geo, 'layers': geo['layers'][::-1], 'metal': {N - i: m for i, m in geo['metal'].items()},
            'vias': [{**v, 'from': N - v.get('from', 0), 'to': N - v.get('to', N)} for v in geo.get('vias') or []],
            'ports': [{**p, **{k: N - p[k] for k in ('from', 'to', 'layer') if k in p}} for p in geo['ports']]}


@pytest.mark.parametrize('geo, f, fem', [
    # S11 of adaptive 3D FEM: with small tetrahedra at the slot (58,046), and with 93,874 tetrahedra
    (aperture_patch(), (4.2, 4.4, 4.6, 4.8, 5.0, 5.6), (0.335 + 0.685j, 0.532 - 0.081j, -0.288 - 0.270j, -0.352 + 0.516j,
                                                        0.290 + 0.722j, 0.704 - 0.575j)),
    (inverted_f_on_four_layers(), (2.4, 2.6, 2.8), (-0.048 - 0.141j, -0.373 + 0.301j, -0.261 + 0.698j))],
    ids=['patch over a slot', 'inverted-F'])
def test_antennas_on_several_layers_agree_with_fem(geo, f, fem):
    r = BoardModel(geo, sigma=5.8e7).sweep(np.array(f) * 1e9, power=False)
    assert abs(r.s[:, 0, 0] - fem).max() < 0.09


@pytest.mark.parametrize('how', [dict(parts=(0.15, 0.7, 0.15)), dict(parts=(1,), above=[(20e-6, 1.0)]),
                                 dict(parts=(1,), below=[(0.3e-3, 1.0)], above=[(0.5e-3, 1.0)])],
                         ids=['parts', 'thin air', 'air'])
def test_one_layer_described_as_several(how):
    geo, f = inverted_f(), np.linspace(2.0e9, 3.0e9, 5)
    one = BoardModel(geo, 4.4, 0.02, sigma=5.8e7).sweep(f)
    more = BoardModel(stacked(geo, 4.4, 0.02, **how), sigma=5.8e7).sweep(f)
    assert abs(more.s - one.s).max() < 0.01
    for name in ('radiated', 'copper', 'substrate'):
        assert abs(more.balance[name] - one.balance[name]).max() < 0.01


def test_patch_over_a_thin_layer_on_a_core():
    """Ground and patch 0.1 mm apart on a core of 1 mm: the core below the ground hardly matters, and the triangles of the two
    sheets are the same (see test_board.test_patch_on_a_board_much_thinner_than_its_triangles)."""
    f = np.linspace(2.45e9, 2.53e9, 33)
    geo = stacked(patch(50e-3, 0.1e-3, 0.19e-3, 0.1e-3), 4.4, 0.005, (1,), below=[(1e-3, 4.4)])
    m = BoardModel(geo, sigma=5.8e7, fmax=2.6e9)
    upper, lower = ({complex(*c) for c in np.round(m.layout.sheets[i].c * 1e9)} for i in (2, 1))
    assert upper < lower
    s = abs(m.sweep(f, power=False).s[:, 0, 0])
    k = np.argmin(s[1:-1]) + 1
    a, b, _ = np.polyfit(f[k - 1:k + 2] / 2.4912e9, s[k - 1:k + 2], 2)
    assert -b / 2 / a == pytest.approx(1, abs=0.003)


def test_a_thin_cover_lowers_the_resonance():
    """Nearly in proportion to its thickness, a little less because of the strong fields at the edges of the metal."""
    f = np.array([2.3e9])
    s = [BoardModel(stacked(inverted_f(), 4.4, 0.02, (1,), above=[(h, er)]), fmax=2.5e9).sweep(f, power=False).s[0, 0, 0]
         for h, er in ((10e-6, 1.0), (10e-6, 3.5), (20e-6, 3.5))]
    assert 0.02 < abs(s[2] - s[0]) < 0.1
    assert 1.65 < abs((s[2] - s[0]) / (s[1] - s[0])) < 2


def test_power_without_loss_is_radiated_or_reflected():
    geo = aperture_patch()
    geo['layers'] = [{**x, 'tand': 0.0} for x in geo['layers']]
    r = BoardModel(geo).sweep(np.linspace(4.4e9, 5.4e9, 5))
    assert r.balance['radiated'] / (1 - r.balance['reflected']) == pytest.approx(1, abs=0.02)
    a = r.antenna_parameters(1)
    assert a['total_efficiency'] == pytest.approx(r.balance['radiated'][1, 0], abs=0.005)
    # the patch radiates upwards, the slot a little downwards
    assert abs(r.far_field(1, 0.0, 0.0)[0]) ** 2 + abs(r.far_field(1, 0.0, 0.0)[1]) ** 2 > 4 * (
        abs(r.far_field(1, np.pi, 0.0)[0]) ** 2 + abs(r.far_field(1, np.pi, 0.0)[1]) ** 2)


def test_a_board_upside_down_is_the_same():
    """Also the direction of a port, from the ground above down to the line, and the far field."""
    f, geo = np.array([4.5e9, 4.9e9]), aperture_patch()
    a, b = (BoardModel(g, sigma=5.8e7).sweep(f) for g in (geo, turned(geo)))
    assert abs(a.s - b.s).max() < 0.002
    th = np.radians([0, 40, 80, 130, 180])
    E, F = (np.sum(np.abs(np.array(x.far_field(0, t, 0.5))) ** 2, 0) ** 0.5 for x, t in ((a, th), (b, np.pi - th)))
    assert abs(E - F).max() < 0.02 * E.max()


@pytest.mark.parametrize('side', [0, 1])
def test_inductance_of_a_slot_under_a_line(side):
    """A line 2 mm wide, 1 mm from a ground of 20 x 16 mm with a slot of 8 x 2 mm across it, in air: the slot adds 1.19 nH in
    a magnetostatic solution on rectangular cells (current functions, 4,576 cells, within 1 %)."""
    L = []
    for slot in (False, True):
        ground = rect(0, 0, 20, 16)
        geo = dict(layers=layers((1.0, 1.0, 0.0)), board=ground, metal={
            side: [rect(9, 0, 2, 16)], 1 - side: [ground.difference(rect(6, 7, 8, 2)) if slot else ground]},
            ports=[{'name': n, 'ref': [10 * MM, y], 'dir': [0, d], 'width': 2 * MM, 'from': 1 - side, 'to': side}
                   for n, y, d in (('a', 0, -1), ('b', 16 * MM, 1))])
        s = BoardModel(geo, fmax=5e9).sweep([0.3e9], power=False).s[0]
        series = 50 * ((1 + s[0, 0]) * (1 + s[1, 1]) - s[0, 1] * s[1, 0]) / 2 / s[1, 0]
        L.append(series.imag / (2 * np.pi * 0.3e9))
    assert L[1] - L[0] == pytest.approx(1.19e-9, rel=0.02)


def test_line_through_the_board():
    """Two lines on the outer faces of three layers, joined by a via through holes in two grounds, vias between these."""
    a, ground, w = rect(14.4, 9.4, 1.2, 1.2), rect(0, 0, 30, 20), 0.54
    pad = rect(14.7, 9.7, 0.6, 0.6)
    via = lambda x, y, lo, hi: {'x': x * MM, 'y': y * MM, 'r': 0.15 * MM, 'n': 6, 'from': lo, 'to': hi}
    geo = dict(layers=layers((0.25, 3.66, 0.004), (0.8, 3.66, 0.004), (0.25, 3.66, 0.004)), board=ground,
               metal={0: [rect(15, 10 - w / 2, 13, w), pad], 1: [ground.difference(a)], 2: [ground.difference(a)],
                      3: [rect(2, 10 - w / 2, 13, w), pad]},
               vias=[via(15, 10, 0, 3)] + [via(15, 10 + s * 1.2, 1, 2) for s in (-1, 1)],
               ports=[{'name': '1', 'ref': [2 * MM, 10 * MM], 'dir': [-1, 0], 'width': w * MM, 'from': 2, 'to': 3},
                      {'name': '2', 'ref': [28 * MM, 10 * MM], 'dir': [1, 0], 'width': w * MM, 'from': 1, 'to': 0}])
    r = BoardModel(geo, sigma=5.8e7, fmax=4e9).sweep([1e9, 1.1e9])
    assert abs(r.s - r.s.transpose(0, 2, 1)).max() < 1e-6
    assert (abs(r.s[:, 1, 0]) > 0.97).all()
    assert r.balance['radiated'].max() < 0.02
    open_ = {**geo, 'vias': geo['vias'][1:]}    # without the via nothing gets through
    assert abs(BoardModel(open_, sigma=5.8e7, fmax=4e9).sweep([1e9], power=False).s[0, 1, 0]) < 0.1


def test_a_port_turned_around_and_metal_on_the_underside_only():
    geo = line()
    a, b = geo['ports']
    S, T = (BoardModel({**geo, 'ports': [a, p]}, 4.4, 0.02, fmax=2e9).sweep([1e9], power=False).s[0]
            for p in (b, {**b, 'invert': True}))
    assert abs(T - S * [[1, -1], [-1, 1]]).max() < 1e-5
    dipole = dict(h=0.8 * MM, board=box(0, 0, 60 * MM, 10 * MM), polys=[],
                  ports=[{'name': '1', 'ref': [29.5 * MM, 5 * MM], 'dir': [1, 0], 'width': 2 * MM, 'gap': 1 * MM}])
    arms = [box(5 * MM, 4 * MM, 29.5 * MM, 6 * MM), box(30.5 * MM, 4 * MM, 55 * MM, 6 * MM)]
    port = dipole['ports'][0]
    top = BoardModel({**dipole, 'polys': arms}, 4.4, 0.02, fmax=2.6e9).sweep([2.2e9], power=False).s
    under = BoardModel({**dipole, 'ground': arms, 'ports': [{**port, 'layer': 'bottom'}]}, 4.4, 0.02,
                       fmax=2.6e9).sweep([2.2e9], power=False).s
    assert abs(top - under).max() < 2e-3


def test_layers_through_sweep_and_currents_of_every_sheet():
    geo = stacked(line(), 4.4, 0.02, (0.5, 0.5))
    f, S, info = sweep(geo, None, 0.0, 1e9, 1.1e9, npoints=3)
    assert S.shape == (3, 2, 2)
    r = info['result']
    assert abs(r.currents(0, 0, 2)['J']).max() == abs(r.currents(0, 0, 'top')['J']).max() > 0
    assert len(r.currents(0, 0, 0)['tris']) == len(r.currents(0, 0, 'bottom')['tris'])
    E = far_fields(r.sources(), np.array([0.5]), np.array([0.3]))
    assert np.shape(E) == (2, 3, 1, 2)


def test_messages_for_impossible_boards():
    geo = aperture_patch()
    with pytest.raises(ValueError, match='interfaces 0 to 2'):
        BoardModel({**geo, 'metal': {**geo['metal'], 3: []}})
    with pytest.raises(ValueError, match='same interface'):
        BoardModel({**geo, 'ports': [{**geo['ports'][0], 'to': 1}]}, fmax=5e9)
    with pytest.raises(ValueError, match='no metal on the top'):
        BoardModel({**geo, 'ports': [{**geo['ports'][0], 'to': 2}]}, fmax=5e9)
    with pytest.raises(ValueError, match="needs 'metal'"):
        BoardModel({k: v for k, v in geo.items() if k != 'metal'})


def test_planes_that_end_at_the_edge():
    """The resonance between two planes up to the edge of the board, with a layer on either side: 3D FEM 4.18 GHz. The
    current that differs from layer to layer at the edge brings it from 4.06 to 4.13 GHz, and power stays balanced."""
    w, l = 14e-3, 8e-3
    plane = box(0, 0, w, l)
    vias = [dict(x=7e-3, y=y, r=0.15e-3, **{'from': 1, 'to': 2}) for y in (2.8e-3, 5.2e-3)]
    geo = dict(layers=[dict(h=h, er=3.66, tand=0.004) for h in (0.25e-3, 0.8e-3, 0.25e-3)], board=plane,
               metal={1: [plane], 2: [plane]}, vias=vias,
               ports=[dict(name='1', ref=(9e-3, 4e-3), width=0.4e-3, dir=[1, 0], **{'from': 1, 'to': 2})])
    f = np.linspace(3.9e9, 4.4e9, 21)
    model = BoardModel(geo, sigma=5.8e7)
    r = model.sweep(f)
    assert model.layout.skin is not None
    z = 50 * (1 + r.s[:, 0, 0]) / (1 - r.s[:, 0, 0])
    assert 4.11e9 < f[z.real.argmax()] < 4.2e9
    k = z.real.argmax()
    assert r.balance['substrate'][k, 0] > 0 and r.balance['radiated'][k, 0] > 0.02
    # planes that end further inside are meshed as before
    small = box(1.5e-3, 1.5e-3, w - 1.5e-3, l - 1.5e-3)
    assert BoardModel({**geo, 'metal': {1: [small], 2: [small]}}, fmax=4e9).layout.skin is None
