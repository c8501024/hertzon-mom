"""Large triangles around vias (board.Star), and the matrix of a board, of which half is stored."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from hertzon_mom import BoardModel
from hertzon_mom.board import NF, Board, nodes
from hertzon_mom.boardmesh import Layout

MM = 1e-3
F = np.linspace(3e9, 5e9, 5)


def planes():
    """Two planes and a line above them on three layers, with vias between the planes and one from the line to the lower one."""
    a, b, w = 16 * MM, 11 * MM, 0.5 * MM
    hole = box(3.5 * MM, 5 * MM, 4.5 * MM, 6 * MM)
    vias = [dict(x=4 * MM, y=5.5 * MM, r=0.15 * MM, n=6, **{'from': 1, 'to': 3})]
    vias += [dict(x=x * MM, y=y * MM, r=0.2 * MM, **{'from': 1, 'to': 2}) for x, y in ((8, 2.5), (8.5, 8.2), (14.9, 5.5))]
    pad = box(3.7 * MM, 5.2 * MM, 4.3 * MM, 5.8 * MM)
    return dict(layers=[dict(h=h * MM, er=er, tand=0.01) for h, er in ((0.2, 4.1), (0.8, 4.5), (0.25, 3.7))],
                board=box(0, 0, a, b), vias=vias,
                metal={1: [box(0.3 * MM, 0.3 * MM, a - 0.3 * MM, b - 0.3 * MM)],
                       2: [box(0.3 * MM, 0.3 * MM, a - 0.3 * MM, b - 0.3 * MM).difference(hole)],
                       3: [box(4 * MM, 5.5 * MM - w / 2, 13 * MM, 5.5 * MM + w / 2), pad]},
                ports=[dict(name='1', ref=[13 * MM, 5.5 * MM], dir=[1, 0], width=w, **{'from': 2, 'to': 3}),
                       dict(name='2', ref=[11 * MM, 8 * MM], dir=[1, 0], width=w, **{'from': 1, 'to': 2})])


@pytest.fixture(scope='module')
def model():
    return BoardModel(planes(), sigma=5.8e7, fmax=F[-1])


def matrix(m):
    o, lo, hi = m.layout, F[0], F[-1]
    return Board(m.geo['h'], m.geo['er'], o.sheets, o.ring(lo, hi), nodes(lo, hi), o.walls, o.vias, m.gaps, m.copper, o.bare,
                 o.far, o.skin)


def test_vias_agree_with_a_fine_mesh(model, monkeypatch):
    r = model.sweep(F, power=False)
    n = r.boards[0].N
    assert sum(len(p.stars) for p in model.layout.sheets.values()) == 7  # not on the line and next to the hole
    monkeypatch.setattr(Layout, 'STAR', (1e-3, *Layout.STAR[1:]))
    coarse = BoardModel(planes(), sigma=5.8e7, fmax=F[-1]).sweep(F, power=False)
    assert not any(p.stars for p in coarse.model.layout.sheets.values())
    monkeypatch.setattr(Layout, 'VIA', (0.4, 1.8))
    fine = BoardModel(planes(), sigma=5.8e7, fmax=F[-1]).sweep(F, power=False)
    assert n < 0.75 * coarse.boards[0].N < 0.6 * fine.boards[0].N
    # close to a resonance, which is 0.08 % too low, on a mesh without large triangles 0.24 %
    errors = [abs(x.s - fine.s).max() for x in (r, coarse)]
    assert errors[0] < min(0.02, 0.6 * errors[1])


def test_triangles_grow_beside_a_row_of_vias(monkeypatch):
    """Small sides of many stars in a row must not set the size of the triangles in all of the plane."""
    a, b, w, f = 24 * MM, 18 * MM, 0.5 * MM, np.array([2.5e9, 3e9, 3.5e9])
    plane = box(0.2 * MM, 0.2 * MM, a - 0.2 * MM, b - 0.2 * MM)
    vias = [dict(x=x * MM, y=1.2 * MM, r=0.15 * MM, **{'from': 0, 'to': 1}) for x in np.arange(1.2, 23, 1.2)]
    geo = dict(layers=[dict(h=0.5 * MM, er=4.4, tand=0.01), dict(h=0.2 * MM, er=4.4, tand=0.01)], board=box(0, 0, a, b), vias=vias,
               metal={0: [plane], 1: [plane], 2: [box(5 * MM, 9 * MM, 19 * MM, 9 * MM + w)]},
               ports=[dict(name=str(i), ref=[x * MM, 9 * MM + w / 2], dir=[d, 0], width=w, **{'from': 1, 'to': 2})
                      for i, x, d in ((1, 5, -1), (2, 19, 1))])
    r = BoardModel(geo, sigma=5.8e7, fmax=f[-1]).sweep(f, power=False)
    monkeypatch.setattr(Layout, 'discs', lambda *args: [])
    fine = BoardModel(geo, sigma=5.8e7, fmax=f[-1]).sweep(f, power=False)
    assert r.unknowns < 0.85 * fine.unknowns
    assert abs(r.s - fine.s).max() < 0.001


def test_currents_around_a_via(model):
    """Between the vias, the unknowns of a star are the usual functions of triangles that reach from the centre of the via
    to the polygon. What flows into the via is spread over them evenly."""
    for p in model.layout.sheets.values():
        T, out = p.T.toarray(), p.out.toarray()
        currents = lambda c: p.currents(np.concatenate([np.zeros((p.first, 1)), c]))
        n = p.own
        for star in p.stars:
            c, tip, web = p.v[star.centre], p.v[star.web[-1]], star.web
            sides = len(tip)
            on = np.flatnonzero(np.isin(p.t, [star.centre, *web[:-1].ravel(), *star.mid.ravel()]).any(1))
            triangles = Polygon(tip).area
            assert p.area[on].sum() == pytest.approx(triangles, rel=1e-6)
            for i in range(sides):
                # 1 A / m across the line from the centre to corner i, in the two sectors next to it
                x, y, q = currents(T[:, [n + i]])
                J, r = np.concatenate([x, y], 1)[on] / p.area[on, None], p.c[on] - c
                length, found = np.linalg.norm(tip[i] - c), 0
                for k in (i - 1, (i + 1) % sides):
                    a, b = (i - 1, i) if k == i - 1 else (i, k)
                    w = np.linalg.solve(np.stack([tip[a] - c, tip[b] - c], 1), r.T)
                    inside = (w > 0).all(0)
                    area = Polygon([c, tip[a], tip[b]]).area
                    form = (r[inside] - (tip[k] - c)) * length / (2 * area)
                    assert abs(abs(J[inside]) - abs(form)).max() < 1e-4 * abs(form).max()  # corners on a grid of 0.1 um
                    found += inside.sum()
                assert abs(J).sum(1).astype(bool).sum() == found
                assert q.sum() == pytest.approx(0, abs=1e-12)
            n += sides
            if star.cut is None:
                continue
            for i in range(sides):               # 1 A into the metal across side i of the via
                x, y, q = currents(out[:, [star.cut + i]])
                full = np.flatnonzero(abs(q[:, 0]) > 1e-9)
                assert np.isin(full, on).all()
                assert abs(2 * q[full, 0].sum()) == pytest.approx(1, rel=1e-6)
                assert np.ptp(q[full, 0] / p.area[full]) < 1e-3 * abs(q[full, 0] / p.area[full]).max()


def test_half_of_the_matrix_is_all_of_it(model):
    """The products with the stored half, the two factorisations, and two fills by several threads give the same."""
    b = matrix(model)
    i, j = np.triu_indices(b.N)
    Z = np.zeros((b.N, b.N, NF), complex)
    Z[i, j] = Z[j, i] = b.entries(i, j)
    b.facing, facing = [], b.facing              # without the loss of currents that face each other
    x = np.random.default_rng(1).normal(size=(b.N, 6)) @ [[1, 1j, 0], [0, 1, 0], [0, 0, 2], [1j, 0, 1], [1, 0, 0], [0, 1, 1]]
    scale = b.scale[:b.N]
    y = np.einsum('ijf,jk->ikf', Z, scale[:, None] * x) * scale[:, None, None]
    assert abs(b.times(x) - y).max() < 1e-6 * abs(y).max()
    b.facing = facing
    s = b.sweep(F, tol=1e-6)
    assert not b.pivoted
    a = matrix(model)
    size = 8 * a.size
    a.factorize(pivot=True)
    assert a.pivoted
    assert abs(a.sweep(F, tol=1e-6) - s).max() < 2e-5
    c = matrix(model)
    assert abs(c.Y[:size] - a.Y[:size]).max() < 1e-5 * abs(a.Y[:size]).max()


def test_a_star_needs_its_sides_in_one_piece():
    c, tip = np.zeros(2), np.array([[2, 0], [0, 2], [-2, 0], [0, -2]]) * MM
    v = np.concatenate([[c], tip, 3 * tip])
    k = np.arange(4)
    n = np.roll(k, -1)
    star = np.stack([0 * k, 1 + k, 1 + n], 1)
    around = np.concatenate([np.stack([1 + k, 5 + k, 5 + n], 1), np.stack([1 + k, 5 + n, 1 + n], 1)])
    stars = [((0.0, 0.0), None, Polygon(tip), 1, {})]
    assert Layout.complete(v, np.concatenate([star, around]), stars) == [True]
    assert Layout.complete(v, star, stars) == [False]  # nothing behind the sides
    m = len(v)                                   # a point in the middle of a side
    v = np.concatenate([v, [(tip[0] + tip[1]) / 2]])
    split = np.concatenate([[[0, 1, m], [0, m, 2]], star[1:], around])
    assert Layout.complete(v, split, stars) == [False]
