"""The mesh level 'coarse', for boards with all the copper of a real layout: what it may leave out and what not."""
import numpy as np
import pytest
import shapely
from shapely.affinity import scale
from shapely.geometry import Point, box
from shapely.ops import unary_union

from hertzon_mom import BoardModel, boardcoarse, boardmodel
from hertzon_mom.boardcoarse import Coarse, closed
from hertzon_mom.boardmesh import layered

from test_board import patch

NONE = lambda parts: np.ones(len(parts), bool)


def mm(p):
    return scale(p, 1e-3, 1e-3, origin=(0, 0))


def layers(metal, ports=(), vias=(), h=(0.2, 1.1, 0.2), board=(0, 0, 30, 24)):
    """Geometry of a board with all lengths in mm."""
    ports = [{'name': str(k + 1), **{a: [1e-3 * q for q in b] if a == 'ref' else 1e-3 * b if a in ('width', 'gap') else b for a, b in p.items()}}
             for k, p in enumerate(ports)]
    return dict(layers=[dict(h=1e-3 * x, er=4.3, tand=0.02) for x in h], board=mm(board if hasattr(board, 'area') else box(*board)),
                metal={i: [mm(x) for x in m] for i, m in metal.items()}, ports=ports,
                vias=[{k: 1e-3 * x if k in 'xyr' else x for k, x in v.items()} for v in vias])


def loop(slit):
    """Two plates over a plane with a loop through two ports between them, and a slit in the plane across its current, so many
    mm wide."""
    plane = box(1, 1, 29, 23)
    if slit:
        plane = plane.difference(box(3, 12 - slit / 2, 27, 12 + slit / 2))
    return layers({1: [box(4, 5, 14, 19), box(14.8, 5, 25, 19)], 0: [plane]}, h=[0.3], ports=[
        dict(ref=[14, y], dir=[1, 0], gap=0.8, width=2, layer=1) for y in (7, 17)])


def driven(geo, level, f):
    """Inductance (H) of port 1 with port 2 shorted, the largest field (dB) at this current, and the unknowns."""
    r = BoardModel(geo, sigma=5.8e7, fmax=1e9, mesh_level=level).sweep(f)
    th, ph = (x.ravel() for x in np.meshgrid(np.radians(np.arange(0, 181, 15)), np.radians(np.arange(0, 360, 15)), indexing='ij'))
    out = []
    for k in range(len(f)):
        S = r.s[k]
        b = -S[1, 0] / (1 + S[1, 1])             # wave into port 2 for no voltage there
        G = S[0, 0] + S[0, 1] * b
        E = np.array([r.far_field(k, th, ph, p) for p in (0, 1)])
        E = np.sqrt((abs(E[0] + b * E[1]) ** 2).sum(0)).max() / abs(1 - G)
        out.append(((50 * (1 + G) / (1 - G)).imag / (2 * np.pi * f[k]), 20 * np.log10(E)))
    return *np.array(out).T, r.unknowns


# the same with the level 'fast' (nH and dB at 30 MHz, 300 MHz and 1 GHz), which takes a minute with a slit of 0.3 mm
LOOPS = {0: ([1.7265, 1.6971, 2.0492], [-104.01, -64.06, -40.49]), 0.3: ([2.3958, 2.3925, 3.3646], [-96.19, -56.10, -31.48]),
         3: ([3.3150, 3.3689, 5.5765], [-91.13, -50.88, -24.86])}


@pytest.mark.parametrize('slit, step', [(0, 0), (0, 2), (0.3, 0), (3, 0), (3, 2)])
def test_loop_over_a_plane(slit, step, monkeypatch):
    """A slit makes the inductance and the field a little too large, never too small."""
    monkeypatch.setattr(boardcoarse, 'STEPS', boardcoarse.STEPS[step:step + 1])
    L, E = LOOPS[slit]
    l, e, n = driven(loop(slit), 'coarse', np.array([30e6, 300e6, 1e9]))
    assert n < 3200
    if not slit:
        assert abs(l * 1e9 / L - 1).max() < 0.05 and abs(e - E).max() < 0.25
    else:
        most = ([1.12, 1.12, 1.19], [1.6, 1.6, 2.1]) if not step else ([1.12, 1.14, 1.25], [1.1, 1.1, 2.7])
        assert (l * 1e9 / L > 1).all() and (l * 1e9 / L < most[0]).all() and (e > E).all() and (e - E < most[1]).all()


class Kept(Coarse):
    def tidy(self, geo, small):
        self.tidied = super().tidy(geo, small)
        return self.tidied


def coarse(geo, **k):
    """The mesh, and the metal of its interfaces before the ports and the vias are added."""
    o = Kept(layered(geo), 1e9, **k)
    return o, {i: unary_union(p) for i, p in o.tidied['metal'].items()}


def count(p):
    return len(shapely.get_parts(p))


GAP = dict(ref=[14, 12], dir=[1, 0], gap=0.8, width=2, layer=1)


def plates(plane, vias=(), more=(), ports=(GAP,)):
    """Two plates with a port between them, over a plane."""
    return layers({1: [box(4, 5, 14, 19), box(14.8, 5, 25, 19), *more], 0: [plane]}, ports, vias, h=[0.3])


def test_slots_stay_open_and_notches_do_not():
    # a slot from the edge, one within the plane, a notch, a small hole
    plane = box(1, 1, 29, 23).difference(unary_union([box(1, 11.9, 20, 12.1), box(5, 16, 25, 16.1), box(9, 1, 9.3, 2.2), box(22, 6, 22.5, 6.5)]))
    o, m = coarse(plates(plane))
    inside = shapely.contains_xy(m[0], *(np.array([[10, 12], [19.5, 12], [15, 16.05], [6, 16.05], [9.15, 1.8], [22.25, 6.25]]).T * 1e-3))
    assert inside.tolist() == [False] * 4 + [True] * 2
    assert 'notches' in o.notes[0]


def test_a_slot_is_closed_at_no_place():
    """Steps in its width must not bridge it: the current would take the short way."""
    slot = unary_union([box(2 + k, 10, 3 + k, 10.15 + 0.1 * (k % 3)) for k in range(24)])
    z = mm(box(0, 0, 28, 20).difference(slot))
    q = closed(z, 0.3e-3, 1.5e-3, [], [], NONE)
    free = box(0, 0, 28e-3, 20e-3).difference(q)
    assert count(free) == 1 and free.bounds[2] - free.bounds[0] > 23.9e-3


def test_pieces_stay_apart():
    """Neighbours 0.15 mm away, also right beside the ports, whose edges the mesh completes."""
    comb = unary_union([box(4, 20, 25, 21)] + [box(x, 19.15, x + 0.3, 20.5) for x in np.arange(4, 24, 0.6)])
    more = [comb, box(13.2, 19.15, 15.6, 19.85), box(13.6, 13.2, 14.95, 13.35), box(14.1, 13.6, 14.7, 18)]
    more[2] = box(14.15, 13.15, 14.65, 13.4)     # in the gap of the port, beside it
    geo = plates(box(1, 1, 29, 23), more=more[:1] + more[2:3])
    o, m = coarse(geo)
    assert count(m[1]) >= 3
    left = [p for p in shapely.get_parts(m[1])]
    for a in range(len(left)):
        for b in range(a):
            assert left[a].distance(left[b]) > 0.05e-3
    r = BoardModel(geo, sigma=5.8e7, fmax=1e9, mesh_level='coarse').sweep([1e6], power=False)
    z = 50 * (1 + r.s[0, 0, 0]) / (1 - r.s[0, 0, 0])
    assert abs(z) > 1e3                          # two plates in series over the plane, no short


def test_vias_touch_what_they_touched():
    r = 0.2
    holes = [Point(10, 8).buffer(0.35), Point(18, 15).buffer(0.35), Point(20, 15).buffer(0.35)]
    plane = box(1, 1, 29, 23).difference(unary_union(holes))
    vias = [dict(x=x, y=y, r=r, **{'from': 0, 'to': 1}) for x, y in ((10, 8), (18, 15), (20, 15), (6, 6), (22, 17))]
    o, m = coarse(plates(plane, vias))
    touches = [m[0].distance(Point(1e-3 * v['x'], 1e-3 * v['y'])) < 1e-3 * r for v in vias]
    assert touches == [False] * 3 + [True] * 2
    assert all(m[1].contains(Point(1e-3 * v['x'], 1e-3 * v['y'])) for v in vias)


def test_gap_of_a_port_within_one_piece_stays_open():
    """A ring that ends on both sides of the port."""
    ring = box(5, 5, 25, 19).difference(unary_union([box(6, 6, 24, 18), box(24, 11.9, 25, 12.1)]))
    geo = layers({1: [ring]}, [dict(ref=[24.5, 11.9], dir=[0, 1], gap=0.2, width=1, layer=1)], h=[0.8])
    o, m = coarse(geo)
    assert count(m[1]) == 1 and not m[1].contains(Point(24.5e-3, 12e-3))
    r = BoardModel(geo, sigma=5.8e7, fmax=1e9, mesh_level='coarse').sweep([1e6], power=False)
    z = 50 * (1 + r.s[0, 0, 0]) / (1 - r.s[0, 0, 0])
    R = 2 * (20 + 14 - 2) / 1 / (5.8e7 * 35e-6)  # squares of the ring times its sheet resistance
    assert abs(z.real / R - 1) < 0.1 and 30e-9 < z.imag / 2e6 / np.pi < 80e-9


def test_copper_without_a_port():
    dots = [box(x, 20.5, x + 0.8, 21.3) for x in (6, 9, 12)]
    o, m = coarse(plates(box(1, 1, 29, 23), more=[*dots, box(6, 1.5, 24, 2.5)]))
    assert count(m[1]) == 3 and any(x.startswith('3 pieces of metal without a connection to a port, up to 1.1 mm') for x in o.notes)


def test_steps(monkeypatch):
    geo = plates(box(1, 1, 29, 23))
    first = coarse(geo)[0]
    n = first.unknowns(first.ring(0.95e9, 1e9))
    assert first.step == 0 and not any('step' in x for x in first.notes)
    monkeypatch.setattr(boardcoarse, 'MOST', n - 1)
    second = coarse(geo)[0]
    assert second.step == 1 and second.notes[0] == f'step 2 of 3 of the coarse mesh: with the first one there would be {n} unknowns'
    monkeypatch.setattr(boardcoarse, 'MOST', 10)
    assert coarse(geo)[0].step == 2 and coarse(geo, step=0)[0].step == 0
    monkeypatch.undo()                           # a computer with little memory
    monkeypatch.setattr(boardmodel, '_free_memory', lambda: 30 * (n - 1) ** 2 / 0.9)
    m = BoardModel(geo, fmax=1e9, mesh_level='coarse')
    assert m.layout.step == 1 and m.layout.notes[0].endswith('too many for the free memory')


@pytest.mark.parametrize('several', [False, True])
def test_port_from_the_ground_to_a_line(several):
    """The capacitance of a patch, fed at its edge, or of a line over two layers: large triangles make it 5 % too small."""
    geo = patch(60e-3)
    if several:
        geo = layers({2: [box(5, 8, 25, 16)], 0: [box(1, 1, 29, 23)]}, [dict(ref=[25, 12], dir=[1, 0], width=3, **{'from': 0, 'to': 2})], h=(0.8, 0.8))
    c = []
    for level in ('fast', 'coarse'):
        s = BoardModel(geo, None if several else 4.4, 0.0 if several else 0.02, fmax=1e9, mesh_level=level).sweep([10e6], power=False).s[0, 0, 0]
        c.append(-1 / (2e7 * np.pi * (50 * (1 + s) / (1 - s)).imag))
    assert 0.94 < c[1] / c[0] < 1.01


@pytest.mark.parametrize('seed', range(6))
def test_ragged_boards(seed):
    """Copper with pads, clearances and slots at random places: the mesh covers the metal, pieces stay apart, vias stay connected."""
    rng = np.random.default_rng(seed)
    net = [box(1, 1, 14, 23), box(14.4, 1, 29, 23)]
    cut = [Point(*p).buffer(r, 8) for p, r in zip(rng.uniform([1, 1], [29, 23], (60, 2)), rng.uniform(0.15, 0.7, 60))]
    cut += [box(x, y, x + a, y + b) for x, y, a, b in zip(*rng.uniform([1, 1], [29, 23], (12, 2)).T, rng.uniform(0.1, 3, 12), rng.uniform(0.1, 3, 12))]
    cut = [c.difference(box(12, 10.5, 16.4, 13.5)) for c in cut]
    pads = [c.buffer(-0.12) for c in cut[:60:3]]
    top = [max(shapely.get_parts(n.difference(unary_union(cut))), key=lambda x: x.area) for n in net]
    top += [p for p in pads if not p.is_empty and all(p.distance(n) > 0.05 for n in top)]
    drill = rng.uniform([2, 2], [28, 22], (12, 2))
    plane = box(1, 1, 29, 23).difference(unary_union([Point(*p).buffer(0.4, 8) for p in drill[:6]]))
    vias = [dict(x=x, y=y, r=0.15, **{'from': 0, 'to': 1}) for x, y in drill if abs(x - 14.2) > 2.5 or abs(y - 12) > 2]
    geo = layers({1: top, 0: [plane]}, [dict(ref=[14, 12], dir=[1, 0], gap=0.4, width=2, layer=1)], vias, h=[0.3])
    o, m = coarse(geo)
    gap = [mm(box(14, 11, 14.4, 13))]            # the port fills it, and the vias their holes
    for i, p in o.sheets.items():
        whole = unary_union([m[i], *(gap if i else []), *(Point(v['x'], v['y']).buffer(v['r'], 1) for v in o.tidied['vias'])])
        assert abs(p.area.sum() / whole.area - 1) < 5e-4
        assert abs(m[i].area / unary_union(geo['metal'][i]).area - 1) < 0.06
    near = lambda q, v: q.distance(Point(v['x'], v['y'])) < v['r']
    was = {i: unary_union(p) for i, p in geo['metal'].items()}
    left = [(v['x'], v['y']) for v in o.tidied['vias']]
    for v in geo['vias']:
        if (v['x'], v['y']) in left:             # the others hold a piece that no port reaches
            assert near(was[0], v) == near(m[0], v) and near(was[1], v) == near(m[1], v)
    assert 2 <= count(m[1]) <= len(top)
    if not seed:
        assert abs(BoardModel(geo, sigma=5.8e7, fmax=1e9, mesh_level='coarse').sweep([1e8]).s[0, 0, 0]) <= 1


@pytest.mark.parametrize('level', ['fast', 'coarse'])
def test_holes_of_vias_do_not_count_as_the_edge_of_the_board(level):
    vias = [dict(x=x, y=8, r=0.2, **{'from': 0, 'to': 1}) for x in (8, 11, 18, 21)]
    geo = plates(box(1, 1, 29, 23), vias)
    whole = BoardModel(geo, fmax=1e9, mesh_level=level).layout
    geo['board'] = geo['board'].difference(unary_union([mm(Point(v['x'], v['y']).buffer(0.2, 8)) for v in vias]))
    drilled = BoardModel(geo, fmax=1e9, mesh_level=level).layout
    assert drilled.ring(0.95e9, 1e9).n == whole.ring(0.95e9, 1e9).n
