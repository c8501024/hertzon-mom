"""Meshes for the board solver: metal on the two faces of a board and the ring around it, from a geometry dictionary.

Charge and current of thin metal grow towards its edges. Rows of narrow triangles along the edges, and lines in the
ground below the edges of the top metal, resolve this with few unknowns, since along the edges the triangles are as long
as the wavelength allows.
"""
import os

import gmsh
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Polygon, shape
from shapely.ops import polygonize, unary_union

from .board import C0, GRID, Part
from .mesh import port_frame

SNAP = 1e-7                                      # m, grid of the geometry
SIZES = 2.0 ** np.arange(-6, 1.1, 0.5)           # widths of strips and slots to look for, over the thickness of the board
LEVELS = {'fast': 1.0, 'accurate': 0.6}          # mesh level: factor of all mesh sizes


def pieces(p):
    """The polygons that p consists of."""
    return [z for z in getattr(p, 'geoms', [p]) if z.geom_type == 'Polygon' and not z.is_empty]


def rings(p):
    """The outlines of p, outer and inner ones."""
    return [r for z in pieces(p) for r in (z.exterior, *z.interiors)]


def grown(p, d):
    """p with its boundary moved out by d (in for negative d), corners stay corners."""
    return p.buffer(d, join_style=2)


def region(polys, h, longest):
    """Union of polygons (shapely or GeoJSON) for a board of thickness h, on the grid SNAP and with arcs of few sides, see
    coarse."""
    p = unary_union([x if isinstance(x, shapely.Geometry) else shape(x) for x in polys]).buffer(0).simplify(1e-3 * h)
    off = min(0.05 * h, 0.07 * narrowest(p, h * SIZES))
    p = unary_union([Polygon(coarse(z.exterior, longest, off), [coarse(r, longest, off) for r in z.interiors]).buffer(0)
                     for z in pieces(p)])
    p = shapely.set_precision(p, SNAP)
    return unary_union([z for z in pieces(p) if z.area > 1e-4 * h * h])


def coarse(ring, longest, off, turn=np.pi / 6):
    """Points of a closed line whose arcs, runs of small bends, have sides that turn by up to `turn`, are up to
    `longest` long and up to `off` away from the arc; the area stays the same."""
    P = np.asarray(ring.coords)[:-1, :2]
    n = len(P)
    d = np.roll(P, -1, 0) - P
    L = np.hypot(*d.T)
    e = np.roll(d, 1, 0)
    bend = np.arctan2(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0], (e * d).sum(1))
    straight = L > 2 * np.minimum(np.roll(L, 1), np.roll(L, -1))
    fixed = (abs(bend) > 0.7 * turn) | straight | np.roll(straight, 1)
    if n < 6 or fixed.all():
        return P
    o = np.flatnonzero(fixed)[0] if fixed.any() else 0
    P, L, bend, fixed = (np.roll(x, -o, 0) for x in (P, L, bend, fixed))
    free = not fixed[0]                          # a circle: its first point moves as well
    ends = np.append(np.flatnonzero(fixed), n) if not free else np.array([0, n])
    P, L, bend = np.concatenate([P, P[:1]]), L, np.append(bend, bend[0])
    keep = []
    for a, b in zip(ends[:-1], ends[1:]):
        x = np.concatenate([[0], np.cumsum(L[a:b])])
        t = abs(bend[a + 1:b + free]).sum()
        m = int(np.ceil(max(t / turn, x[-1] / longest, np.sqrt(t * x[-1] / (8 * off)), 1) - 1e-6))
        keep.append(np.arange(a, b) if m >= b - a else a + abs(x[:, None] - x[-1] * np.arange(m) / m).argmin(0))
    keep = np.append(np.concatenate(keep), n)
    Q = P[keep]
    # area between the line and each new side, given back by its movable ends
    x = P[:-1] - P[0]
    y = P[1:] - P[0]
    c = np.append(0, np.cumsum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])) / 2
    q = Q - P[0]
    area = np.diff(c[keep]) - (q[:-1, 0] * q[1:, 1] - q[:-1, 1] * q[1:, 0]) / 2
    move = np.append(~fixed, ~fixed[0])[keep]
    share = area / np.maximum(move[:-1].astype(int) + move[1:], 1)
    d = np.diff(Q, axis=0)
    s = np.hypot(*d.T)
    back = np.arange(len(d)) - 1
    out = np.stack([d[:, 1] + d[back, 1], -d[:, 0] - d[back, 0]], 1)
    out /= np.hypot(*out.T)[:, None]
    return Q[:-1] + (move[:-1] * 2 * (share + share[back]) / (s + s[back]))[:, None] * out


def narrowest(p, sizes):
    """The smallest of the sizes that is wider than some strip of p at least twice as long as wide."""
    for w in sizes:
        lost = p.difference(grown(grown(p, -w / 2), w / 2 * (1 + 1e-6)))
        if any(z.area > 2 * w * w and z.area > 0.1 * w * z.length for z in pieces(lost)):  # no slivers from rounding
            return w
    return np.inf


def grow(base, geom, rate, top):
    """Size function: base at the shape geom, larger with the distance from it."""
    return lambda p: np.minimum(base + rate * shapely.distance(geom, shapely.points(p)), top)


def least(*fs):
    return lambda p: np.min([f(p) for f in fs], 0)


def triangulate(region, lines, size, fixed=()):
    """Triangles of a region that follow the closed lines; size(points): length of the triangle sides on the lines, in
    between it is interpolated. A straight line between two corners gets at least two sides, those in fixed get what
    size says. Returns vertices and triangles (counter-clockwise)."""
    lines, fixed = ([LineString(r.coords) for r in x] for x in (rings(region) + list(lines), fixed))
    net = shapely.union_all(lines + fixed, grid_size=GRID)
    shapely.prepare(region)
    faces = [f for f in polygonize(net) if region.contains(f.representative_point())]
    loops = [[f.exterior, *f.interiors] for f in faces]
    # corners and the straight pieces between them, each once; side: which way round a loop runs along its piece
    X = [np.asarray(r.coords) for l in loops for r in l]
    P = np.concatenate([x[:-1] for x in X])
    o = np.cumsum([0] + [len(x) - 1 for x in X])
    nxt = np.concatenate([np.roll(np.arange(len(x) - 1), -1) + k for x, k in zip(X, o)])
    before = np.empty(len(P), int)
    before[nxt] = np.arange(len(P))
    d = P[nxt] - P
    e = d[before]
    turn = abs(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) > 0.5 * np.hypot(*e.T) * np.hypot(*d.T)
    turn |= (e * d).sum(1) < 0                   # corners of more than 30 degrees
    k = np.round(P * 1e9).astype(np.int64)
    _, at, node = np.unique(k[:, 0] * 2 ** 32 + k[:, 1], return_index=True, return_inverse=True)
    node = node.reshape(-1)
    a, b = node, node[nxt]
    P = P[at]
    e, piece = np.unique(np.minimum(a, b) * len(P) + np.maximum(a, b), return_inverse=True)
    piece = piece.reshape(-1)
    two = np.ones(len(e), bool)
    np.logical_and.at(two, piece, turn & turn[nxt])
    A, B = P[e // len(P)], P[e % len(P)]
    if fixed:
        two &= shapely.distance(shapely.MultiLineString(fixed), shapely.points((A + B) / 2)) > 10 * GRID
    # points on the pieces: equal steps of the integral of 1 / size
    u = np.linspace(0, 1, 17)
    q = 1 / size((A[:, None] + u[:, None] * (B - A)[:, None]).reshape(-1, 2)).reshape(len(e), 17)
    c = np.zeros((len(e), 17))
    np.cumsum((q[:, 1:] + q[:, :-1]) / 32 * np.linalg.norm(B - A, axis=1)[:, None], 1, out=c[:, 1:])
    n = np.maximum(1 + two, np.ceil(c[:, -1] - 0.15)).astype(int)
    first = np.cumsum(np.append(0, n - 1))
    own = np.repeat(np.arange(len(e)), n - 1)
    m = np.arange(first[-1]) - first[own] + 1
    start = np.cumsum(np.append(0, c[:-1, -1] + 1))
    w = np.interp(m / n[own] * c[own, -1] + start[own], (c + start[:, None]).ravel(),
                  (u + np.arange(len(e))[:, None]).ravel()) - own
    Q = np.concatenate([P, A[own] + w[:, None] * (B - A)[own]])
    # within a program that uses gmsh itself, its model and options stay as they were
    own = not gmsh.isInitialized()
    options = {'General.Terminal': 0, 'Mesh.Algorithm': 5, 'General.NumThreads': min(os.cpu_count() or 1, 8),
               'Mesh.MeshSizeExtendFromBoundary': 1, 'Mesh.MeshSizeFromPoints': 1, 'Mesh.MeshSizeFromCurvature': 0,
               'Mesh.MeshSizeMin': 0, 'Mesh.MeshSizeMax': 1e22, 'Mesh.MeshSizeFactor': 1, 'Mesh.ElementOrder': 1,
               'Mesh.RecombineAll': 0}
    caller = None
    if own:
        gmsh.initialize(interruptible=False)
    else:
        caller = gmsh.model.getCurrent()
        saved = {k: gmsh.option.getNumber(k) for k in options}
    try:
        for k, x in options.items():
            gmsh.option.setNumber(k, x)
        gmsh.model.add('hertzon_mom_board')
        G = gmsh.model.geo
        for i, (x, y) in enumerate(Q.tolist()):
            G.addPoint(x, y, 0, 1, i + 1)        # size 1 m: every line stays in one piece
        tag = []
        for x, y, o, z in zip((e // len(P)).tolist(), (e % len(P)).tolist(), first.tolist(), n.tolist()):
            z = [x, *range(len(P) + o, len(P) + o + z - 1), y]
            tag.append([G.addLine(s + 1, t + 1) for s, t in zip(z[:-1], z[1:])])
        run = [tag[p] if s else [-x for x in reversed(tag[p])] for p, s in zip(piece.tolist(), (a < b).tolist())]
        j = 0
        for l in loops:
            c = []
            for r in l:
                z = len(r.coords) - 1
                c.append(G.addCurveLoop([x for t in run[j:j + z] for x in t]))
                j += z
            G.addPlaneSurface(c)
        G.synchronize()
        gmsh.model.mesh.generate(2)
        ids, xyz, _ = gmsh.model.mesh.getNodes()
        t = gmsh.model.mesh.getElementsByType(2)[1]
    finally:
        if own:
            gmsh.finalize()
        else:
            gmsh.model.remove()
            for k, x in saved.items():
                gmsh.option.setNumber(k, x)
            if caller:
                gmsh.model.setCurrent(caller)
    at = np.zeros(int(ids.max()) + 1, int)
    at[ids.astype(int)] = np.arange(len(ids))
    t = at[t.astype(int)].reshape(-1, 3)
    v = xyz.reshape(-1, 3)[:, :2]
    d = v[t][:, 1:] - v[t][:, :1]
    s = d[:, 0, 0] * d[:, 1, 1] < d[:, 0, 1] * d[:, 1, 0]
    t[s] = t[s][:, ::-1]
    return v, t


def barrel(x, y, r, n):
    """Corners of a via as a polygon of the same area."""
    r = r * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))
    a = np.pi / n + np.arange(n) * 2 * np.pi / n
    return np.round(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1) / SNAP) * SNAP


class Layout:
    """The metal, ports and vias of a board (geometry dictionary, see boardmodel.BoardModel) and the meshes made from
    them: top and bottom (Parts), and the ring, which depends on the frequency."""

    # Sides of the triangles, as parts of the wavelength (denominators) and growth with the distance from the hot metal:
    TOP = 14, 11, 8, 0.4                         # on top: at the edges, inside, in plates of ground; growth
    GROUND = 14, 7, 0.6                          # on the bottom: below the edges of the hot metal, elsewhere; growth
    RING = 0.6, 60, 1.0, 8, 5                    # in the ring at hot metal: over the thickness of the board, over the
                                                 # wavelength; growth; largest and at the outer edge (wavelength in air)
    STRIP = 0.02                                 # width of the rows at the edges over the thickness of the board, at most
    ROWS = 1, 10, 50                             # distances of the lines along the edges over that width
    THIN = 330, 1.2                              # boards thinner than this part of the wavelength: one mesh for both faces,
                                                 # with triangles larger by this factor

    def __init__(self, geo, er, fmax, level='fast'):
        self.h = h = float(geo['h'])
        self.q = LEVELS[level]
        self.lam = lam = C0 / fmax / np.sqrt((er + 1) / 2)
        self.board = region([geo['board']], h, lam / 5)
        metal = [region(geo.get(k) or [], h, self.q * lam / 10) for k in ('polys', 'ground')]
        self.vias = [barrel(v['x'], v['y'], v['r'], int(v.get('n', 8))) for v in geo.get('vias') or []]
        self.cuts, self.gaps, self.near = ([], []), [], []  # near: ports with the size of the mesh around them
        self.rects = ([], [])                    # lines around the ports, per sheet
        metal = [unary_union([m, *map(Polygon, self.vias)]) if self.vias else m for m in metal]
        for a in self.vias:                      # the inside of the polygon is always metal
            for x, y in zip(a, np.roll(a, -1, 0)):
                for c in self.cuts:
                    c.append((x, y, (x[1] - y[1], y[0] - x[0])))
        self.walls = len(self.cuts[0])
        self.names, self.order, cold = [], [], []
        for p in geo['ports']:
            cold += self.gap_port(p, metal) if p.get('gap') else self.wall_port(p, metal)
        self.metal = metal
        # rows of triangles along the edges: a tenth of the narrowest strip or slot
        fine = min([0.1 * narrowest(m, h * SIZES) for m in metal]
                   + [0.12 * narrowest(grown(grown(m, h), -h).difference(m), h * SIZES) for m in metal])
        self.strip = max(min(fine, self.STRIP * h) * self.q, 2e-6)
        # large plates beside a port in one plane: ground, where little happens
        plates = pieces(grown(grown(metal[0], -lam / 20), lam / 20))
        self.cold = unary_union([z for z in plates if any(z.distance(c) < 1e-6 for c in cold)])
        self.hot = metal[0].difference(self.cold) if metal[0].difference(self.cold).area > 0 else metal[0]
        self.bare = self.board.difference(metal[0].intersection(metal[1]))
        self.images = 1                          # of a charge in the faces of the board, integrated exactly (board.Kernels)
        if h < self.q * lam / self.THIN[0] and not metal[1].is_empty:
            self.top, self.bottom = self.both()
            # each image is e^2 times the one before: those down to 1 % of the charge, or up to 0.3 triangles away
            e = np.clip((er - 1) / (er + 1), 0.1, 0.99)
            self.images = int(np.ceil(min(np.log(0.01) / np.log(e), 0.3 * self.q * lam / self.TOP[1] / h) / 2))
        else:
            self.top = self.sheet(0)
            self.bottom = None if metal[1].is_empty else self.sheet(1)

    def wall_port(self, p, metal):
        """A port from the ground up to the metal on top, at the end or across a line."""
        name, w = p.get('name', str(len(self.order) + 1)), float(p['width'])
        d, t = port_frame(p, metal[0])
        r = np.asarray(p['ref'], float)
        a, b = np.round((r - t * w / 2) / SNAP) * SNAP, np.round((r + t * w / 2) / SNAP) * SNAP
        for k, sheet in enumerate(('top', 'bottom')):
            for s in (-d, d):                    # the side with the metal
                if metal[k].contains(shapely.Point(r + s * 0.02 * w)):
                    break
            else:
                raise ValueError('port %s: no metal on the %s of the board there' % (name, sheet))
            rect = Polygon([a, b, b + s * w, a + s * w])
            metal[k] = shapely.snap(metal[k], MultiPoint([a, b]), 20 * SNAP)
            self.cuts[k].append((a, b, tuple(s)))
            self.rects[k].append(rect.exterior)
        self.near.append((LineString([a, b]), w, w / 3))
        self.names.append(name)
        self.order.append(('wall', len(self.cuts[0]) - 1))
        return []

    def gap_port(self, p, metal):
        """A port across a gap in the metal of one face."""
        name, w, g = p.get('name', str(len(self.order) + 1)), float(p['width']), float(p['gap'])
        k = {'top': 0, 'bottom': 1}[p.get('layer', 'top')]
        d = np.asarray(p['dir'], float)
        d = d / np.linalg.norm(d)
        t, r = np.array([-d[1], d[0]]), np.asarray(p['ref'], float)
        c = np.round(np.array([r - t * w / 2, r + t * w / 2, r + t * w / 2 + d * g, r - t * w / 2 + d * g]) / SNAP) * SNAP
        rect = Polygon(c)
        for x, side in ((r - d * 0.02 * g, 'reference'), (r + d * 1.02 * g, 'far')):
            if metal[k].distance(shapely.Point(x)) > 0:
                raise ValueError('port %s: no metal at its %s end' % (name, side))
        if metal[k].intersection(grown(rect, -0.02 * min(w, g))).area > 0.1 * rect.area:
            raise ValueError('port %s: its gap is filled with metal' % name)
        metal[k] = unary_union([shapely.snap(metal[k], MultiPoint(c), 20 * SNAP), rect])
        self.rects[k].append(rect.exterior)
        self.gaps.append((k, rect, d, g))
        self.near.append((rect, 0.75 * max(w, g), 0.75 * max(w, g)))
        self.names.append(name)
        self.order.append(('gap', len(self.gaps) - 1))
        return [LineString(c[:2])] if k == 0 else []

    def inset(self, m, widths):
        """Lines at these distances from the edges of m, where m is wider than four times the distance."""
        return [r for d in widths for r in rings(grown(grown(m, -2 * d), d))]

    def sheet(self, k):
        lines, size, rows = self.plan(k)
        v, t = triangulate(self.metal[k], lines, size, [Polygon(a).exterior for a in self.vias])
        return Part(v, t, cuts=self.cuts[k], rows=[(self.metal[k], rows)])

    def both(self):
        """Top and bottom from one mesh, with the same triangles where both have metal. On a board much thinner than its
        triangles the currents of the two faces nearly cancel. Different triangles leave a rest that stores more energy than
        the field in the board: the resonance of a patch would come out percents too low."""
        (l0, s0, r0), (l1, s1, r1) = self.plan(0), self.plan(1, True)
        top = self.metal[0]
        shapely.prepare(top)
        size = lambda p: self.THIN[1] * np.minimum(s0(p) + shapely.distance(top, shapely.points(p)), s1(p))
        v, t = triangulate(unary_union(self.metal), [r for m in self.metal for r in rings(m)] + l0 + l1, size,
                           [Polygon(a).exterior for a in self.vias])
        c = v[t].mean(1)
        return [Part(v, t[shapely.contains_xy(m, *c.T)], cuts=self.cuts[k], rows=[(m, r)])
                for k, (m, r) in enumerate(zip(self.metal, (r0, r1)))]

    def plan(self, k, shared=False):
        """Lines and sizes of the mesh of one sheet and the width of its rows along the edges. shared: for the ground in one
        mesh with the metal on top, which has lines along its edges already."""
        m, h, lam, q, d1 = self.metal[k], self.h, self.lam, self.q, self.strip
        widths = [r * d1 for r in self.ROWS]
        size = [grow(x[1 + k] * q, x[0], 0.5, 1.0) for x in self.near]
        if k == 0:
            lines = self.inset(m, widths)
            size += [grow(q * lam / self.TOP[0], unary_union(rings(self.hot)), self.TOP[3],
                          q * lam / (self.TOP[1] if self.cold.is_empty else self.TOP[2]))]
            rows = d1
        else:                                    # lines below the edges of the metal on top
            rows = max(d1, min(0.1 * h, narrowest(m, h * SIZES) / 10) * q)
            inner = grown(grown(m, -2 * rows), rows)
            top = grown(grown(self.metal[0], h / 8), -h / 8)
            top = grown(grown(top, -h / 8), h / 8).union(self.metal[0].difference(grown(top, h / 8)))
            lines = rings(inner)
            for d in (0, 0.625 * h) if shared else (0, 0.625 * h, -0.375 * h):
                lines += rings(grown(top, d).intersection(inner))
            size += [grow(q * lam / self.GROUND[0], unary_union(rings(self.hot)), self.GROUND[2], q * lam / self.GROUND[1])]
        return lines + self.rects[k], least(*size), rows

    def ring(self, lo, hi):
        """The ring for the frequencies from lo to hi."""
        q, h, lam0 = self.q, self.h, 2 * C0 / (lo + hi)
        x0, y0, x1, y1 = self.board.bounds
        width = min(0.19 * lam0, 0.6 * max(x1 - x0, y1 - y0))
        inner = grow(q * max(self.RING[0] * h, self.lam / self.RING[1]), self.hot, self.RING[2], q * lam0 / self.RING[3])
        out = min(q * lam0 / self.RING[4], width / 2)
        size = lambda p: np.where(shapely.distance(self.board, shapely.points(p)) < width / 2, inner(p), out)
        return Part(*triangulate(grown(self.board, width).difference(self.board), [], size), open=True)
