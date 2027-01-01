"""Meshes for the board solver: metal on the layers of a board and the ring around it, from a geometry dictionary.

Charge and current of thin metal grow towards its edges. Rows of narrow triangles along the edges, and lines in the
ground below the edges of the top metal, resolve this with few unknowns, since along the edges the triangles are as long
as the wavelength allows.
"""
import os
import platform

import gmsh
import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Polygon, shape
from shapely.ops import polygonize, unary_union

from .board import C0, GRID, Part, Star, Wall
from .mesh import port_frame

SNAP = 1e-7                                      # m, grid of the geometry
SIZES = 2.0 ** np.arange(-6, 1.1, 0.5)           # widths of strips and slots to look for, over the thickness of the board
LEVELS = {'fast': 1.0, 'accurate': 0.6, 'coarse': 1.0}  # mesh level: factor of all mesh sizes; coarse: see boardcoarse

# gmsh with several threads now and then ends the whole program on Apple Silicon ("OMP: Error #13: Assertion failure at
# kmp_dispatch.cpp(1298)" or a segmentation fault). The OpenMP library inside its package is that of LLVM 14, whose threads
# read memory in the wrong order on ARM when they share out a loop (LLVM D139373, fixed in LLVM 16). One thread is safe,
# gives the same triangles and takes a few hundredths of a second more.
THREADS = 1 if platform.machine().lower() in ('arm64', 'aarch64') else min(os.cpu_count() or 1, 8)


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


def triangulate(region, lines, size, fixed=(), whole=False, single=()):
    """Triangles of a region that follow the closed lines; size(points): length of the triangle sides on the lines, in
    between it is interpolated. A straight line between two corners gets at least two sides, those in fixed get what
    size says, those in single one. whole: triangles between the lines stay in one piece. Returns vertices and triangles
    (counter-clockwise)."""
    lines, fixed, single = ([LineString(r.coords) for r in x] for x in (rings(region) + list(lines), fixed, single))
    return divide(between(region, lines + fixed + single), size, fixed, whole, single)[:2]


def between(region, lines):
    """The parts of the region between the lines."""
    net = shapely.union_all(lines, grid_size=GRID)
    shapely.prepare(region)
    return [f for f in polygonize(net) if region.contains(f.representative_point())]


def divide(faces, size, fixed=(), whole=False, single=(), field=None):
    """Triangles in the faces, polygons that share their sides, see triangulate: vertices, triangles and, with field, the
    number of the face of each. field (rate, size), for a mesh with few triangles: a straight line may stay one side, and
    between the lines the triangles grow by rate times the distance from them, up to size(points). The faces may lie over
    each other then."""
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
    n = np.maximum(1 + two * (field is None), np.ceil(c[:, -1] - (0.15 if field is None else 0.3))).astype(int)
    if single:
        n[shapely.distance(shapely.MultiLineString(single), shapely.points((A + B) / 2)) < 10 * GRID] = 1
    first = np.cumsum(np.append(0, n - 1))
    own = np.repeat(np.arange(len(e)), n - 1)
    m = np.arange(first[-1]) - first[own] + 1
    start = np.cumsum(np.append(0, c[:-1, -1] + 1))
    w = np.interp(m / n[own] * c[own, -1] + start[own], (c + start[:, None]).ravel(),
                  (u + np.arange(len(e))[:, None]).ravel()) - own
    Q = np.concatenate([P, A[own] + w[:, None] * (B - A)[own]])
    # within a program that uses gmsh itself, its model and options stay as they were
    own = not gmsh.isInitialized()
    # a size field on several threads never ends now and then (gmsh 4.15)
    options = {'General.Terminal': 0, 'Mesh.Algorithm': 5, 'General.NumThreads': THREADS if field is None else 1,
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
        j, ready, surfaces = 0, [], {}
        for number, l in enumerate(loops):
            if whole and len(l) == 1 and len(l[0].coords) == 4 and sum(map(len, run[j:j + 3])) == 3:
                ready.append((number, j))
                j += 3
                continue
            c = []
            for r in l:
                z = len(r.coords) - 1
                c.append(G.addCurveLoop([x for t in run[j:j + z] for x in t]))
                j += z
            surfaces[number] = G.addPlaneSurface(c)
        G.synchronize()
        view = None
        if field is not None:                    # the lines first, each in one piece, then the field for what is between
            gmsh.model.mesh.generate(1)
            of = np.repeat(np.arange(len(e)), n)
            m = np.arange(len(of)) - np.repeat(np.cumsum(n) - n, n)
            inner = len(P) + first[of] + m
            view = background(Q[np.where(m == 0, e[of] // len(P), inner - 1)],
                              Q[np.where(m == n[of] - 1, e[of] % len(P), inner)], *field)
        gmsh.model.mesh.generate(2)
        ids, xyz, _ = gmsh.model.mesh.getNodes()
        if field is None:
            t, of = gmsh.model.mesh.getElementsByType(2)[1], None
        else:
            t = [gmsh.model.mesh.getElementsByType(2, x)[1] for x in surfaces.values()]
            of = np.repeat(np.array(list(surfaces), int), [len(x) // 3 for x in t])
            t = np.concatenate(t) if t else np.zeros(0)
        if view is not None:
            gmsh.view.remove(view)
    finally:
        if own:
            gmsh.finalize()
        else:
            gmsh.model.remove()
            for k, x in saved.items():
                gmsh.option.setNumber(k, x)
            if caller:
                gmsh.model.setCurrent(caller)
    at = np.zeros(int(max(ids.max(), len(Q))) + 1, int)
    at[ids.astype(int)] = np.arange(len(ids))
    t = at[t.astype(int)].reshape(-1, 3)
    v = xyz.reshape(-1, 3)[:, :2]
    if ready:
        number, j = np.transpose(ready)
        t = np.concatenate([t, at[1 + a[j[:, None] + np.arange(3)]]])
        of = of if field is None else np.concatenate([of, number])
    d = v[t][:, 1:] - v[t][:, :1]
    s = d[:, 0, 0] * d[:, 1, 1] < d[:, 0, 1] * d[:, 1, 0]
    t[s] = t[s][:, ::-1]
    return v, t, of


def background(a, b, rate, size):
    """Makes the size field of gmsh for triangles between lines with sides from a to b: as long as the sides, larger by
    `rate` times the distance from them, at most size(points). Returns its view."""
    length = np.linalg.norm(b - a, axis=1)
    lo, hi = np.minimum(a, b).min(0), np.maximum(a, b).max(0)
    step = max(hi - lo) / 150
    x, y = (lo[i] + step * np.arange(int(np.ceil((hi[i] - lo[i]) / step)) + 1) for i in (0, 1))
    grid = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    value = size(grid)
    length = np.maximum(length, value.max() / 20)  # very short sides are details of the outline
    steps = np.geomspace(length.min() * 0.999, length.max() * 1.001, 13)
    for low, high in zip(steps[:-1], steps[1:]):   # the nearest side of about every length
        on = (length > low) & (length <= high)
        if on.any():
            d, i = cKDTree(np.concatenate([a[on], (a[on] + b[on]) / 2, b[on]])).query(grid)
            value = np.minimum(value, length[on][i % on.sum()] + rate * d)
    value = value.reshape(len(x), len(y))
    i, j = (z.ravel() for z in np.meshgrid(np.arange(len(x) - 1), np.arange(len(y) - 1), indexing='ij'))
    ends = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
    data = [x[k] for k, _ in ends] + [y[k] for _, k in ends] + [0 * x[i]] * 4 + [value[k] for k in ends]
    view = gmsh.view.add('size')
    gmsh.view.addListData(view, 'SQ', len(i), np.stack(data, 1).ravel())
    field = gmsh.model.mesh.field.add('PostView')
    gmsh.model.mesh.field.setNumber(field, 'ViewTag', view)
    gmsh.model.mesh.field.setAsBackgroundMesh(field)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
    return view


def filled(board, vias):
    """The board without the holes that vias fill: it does not end there, and the ring would have many small triangles."""
    board = shape(board) if not isinstance(board, shapely.Geometry) else board
    if not vias or not any(z.interiors for z in pieces(board)):
        return board
    tree, area = shapely.STRtree([shapely.Point(v['x'], v['y']) for v in vias]), [np.pi * v['r'] ** 2 for v in vias]
    fills = lambda hole: any(area[i] > 0.6 * hole.area for i in tree.query(hole, 'contains'))
    return unary_union([Polygon(z.exterior, [r for r in z.interiors if not fills(Polygon(r))]) for z in pieces(board)])


def barrel(x, y, r, n):
    """Corners of a via as a polygon of the same area."""
    r = r * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))
    a = np.pi / n + np.arange(n) * 2 * np.pi / n
    return np.round(np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1) / SNAP) * SNAP


def layered(geo, eps_r=None, tand=0.0):
    """A geometry dictionary (see boardmodel.BoardModel) in the general form: thickness h and permittivity er (complex) of
    the layers, metal {interface: polygons}, the ends of vias and ports as numbers of interfaces."""
    if 'layers' in geo:
        h = [float(x['h']) for x in geo['layers']]
        er = [complex(x['er'] * (1 - 1j * x.get('tand', 0.0))) for x in geo['layers']]
        metal = {int(i): p for i, p in geo['metal'].items()}
    elif eps_r is None:
        raise ValueError("the permittivity eps_r is missing (or 'layers' in the geometry)")
    else:
        h, er = [float(geo['h'])], [complex(eps_r * (1 - 1j * tand))]
        metal = {1: geo['polys'], 0: geo.get('ground') or []}
    N = len(h)
    if any(not 0 <= i <= N for i in metal):
        raise ValueError('metal lies on the interfaces 0 to %d' % N)
    face = lambda x: {'top': N, 'bottom': 0}.get(x, x)
    vias, ports = [], []
    for v in geo.get('vias') or []:
        vias.append({**v, 'from': face(v.get('from', 0)), 'to': face(v.get('to', N))})
    for p in geo['ports']:
        ports.append({**p, 'layer': face(p.get('layer', N))} if p.get('gap') else
                     {**p, 'from': face(p.get('from', 0)), 'to': face(p.get('to', N))})
    return dict(h=np.array(h), er=np.array(er), metal=metal, vias=vias, ports=ports, board=geo['board'])


class Layout:
    """The metal, ports and vias of a board (geometry dictionary in the form of layered) and the meshes made from them:
    sheets {interface: Part}, and the ring, which depends on the frequency.

    Hot is the metal of lines and antennas, cold are large plates of ground, where little happens except below or above the
    edges of the hot metal next to them."""

    # Sides of the triangles, as parts of the wavelength (denominators) and growth with the distance from the hot metal:
    TOP = 14, 11, 8, 0.4                         # with hot metal: at its edges, inside, in plates of ground; growth
    GROUND = 14, 7, 0.6                          # ground: at the edges of the hot metal next to it, elsewhere; growth
    RING = 0.6, 60, (1.0, 0.5), 8, 5             # in the ring at hot metal: over the thickness of the board, over the
                                                 # wavelength; growth, and that beside hot metal without ground over or
                                                 # under it; largest and at the outer edge (wavelength in air)
    STRIP = 0.02                                 # width of the rows at the edges over the distance to the next metal, at most
    ROWS = 1, 10, 50                             # distances of the lines along the edges over that width
    THIN = 330, 1.2                              # layers between metal thinner than this part of the wavelength: one mesh
                                                 # for both sheets, with triangles larger by this factor
    CROSS = 0.5, 0.5                             # where lines cross slots: over the distance between the sheets; growth
    SLOT = 8, 20                                 # slots: narrower and longer than the wavelength over these numbers
    SKIN = 1.0, 0.25, 5, 3e-3, 2, 0.25           # where two sheets end at the edge of the board: width and inner row over
                                                 # the distance between the sheets, length of the triangles over it and at
                                                 # least (m); parts of the layers between the sheets; share of the edge
                                                 # from which on it is done
    VIA = 0.8, 2.5                               # growth of the triangles around vias; radius from line to line
    STAR = 1.0, 0.75, 2.0, 1.7, 2.5              # large triangles around vias (board.Star), length of their sides: over
                                                 # the size there, the distance to the next line, that of their
                                                 # neighbours, at least over the radius of the via; radius from line to
                                                 # line of the web in them

    def __init__(self, geo, fmax, level='fast'):
        h, er, vias, ports = geo['h'], geo['er'].real, geo['vias'], geo['ports']
        self.z = z = np.append(0, np.cumsum(h))
        self.h, self.N, self.q = z[-1], len(h), LEVELS[level]
        air = np.concatenate([[1], er, [1]])
        self.lams = lams = C0 / fmax / np.sqrt((air[1:] + air[:-1]) / 2)  # at every interface
        self.lam = lams.min()
        self.board = self.outline([filled(geo['board'], vias)], self.h, self.lam / 5)
        used = {i for i, p in geo['metal'].items() if len(p)}
        used |= {v[k] for v in vias for k in ('from', 'to')}
        used |= {p[k] for p in ports for k in ('from', 'to', 'layer') if k in p}
        self.used = used = sorted(used)
        self.next = {i: [j for j in (used[max(k - 1, 0)], used[min(k + 1, len(used) - 1)]) if j != i]
                     for k, i in enumerate(used)}  # the metal below and above, the nearer one first
        for i, x in self.next.items():
            x.sort(key=lambda j: abs(z[i] - z[j]))
        self.gap = {i: min([abs(z[i] - z[j]) for j in self.next[i]], default=self.h) for i in used}
        self.metal = metal = {i: self.outline(geo['metal'].get(i) or [], self.gap[i], self.q * lams[i] / 10) for i in used}
        self.cuts, self.rects, self.near = ({i: [] for i in used} for _ in range(3))
        self.walls, self.gaps, self.posts, self.holes = [], [], {i: [] for i in used}, {i: [] for i in used}
        self.barrels(vias)
        self.vias = len(self.walls)
        self.names, self.order = [], []
        ground = {i: [] for i in used}           # places on the reference side of the ports
        driven = {i: [] for i in used}
        for p in ports:
            (self.gap_port if p.get('gap') else self.wall_port)(p, ground, driven)
        self.sort(ground, driven)
        self.strip = self.strips()
        full = [i for i in used if not metal[i].is_empty]
        self.bare = self.board
        if 0 in full and self.N in full:         # else a layer has metal on one side only
            covered = metal[full[0]]
            for i in full[1:]:
                covered = covered.intersection(metal[i])
            self.bare = self.board.difference(covered)
        groups = [[i] for i in full[:1]]         # sheets close to each other
        for i, j in zip(full[:-1], full[1:]):
            if z[j] - z[i] < self.q * self.lam / self.THIN[0]:
                groups[-1].append(j)
            else:
                groups.append([j])
        self.sheets = {i: p for g in reversed(groups) for i, p in self.mesh(g[::-1]).items()}
        # images of a charge that are integrated exactly although there are many: up to 0.3 triangles away
        self.far = 0.3 * self.q * self.lam / self.TOP[1] if len(groups) < len(full) else 0.0

        self.rows = []                           # lines in the ring along the edge of the board
        self.skin = self.flush()

    @staticmethod
    def outline(polys, h, longest):
        """The metal or the board as the mesh follows it."""
        return region(polys, h, longest)

    def strips(self):
        """Width of the rows of triangles along the edges on every interface: a tenth of the narrowest strip or slot."""
        fine = {}
        for i, m in self.metal.items():
            d = self.gap[i]
            fine[i] = min(0.1 * narrowest(m, d * SIZES), 0.12 * narrowest(grown(grown(m, d), -d).difference(m), d * SIZES))
        return {i: max(min(min(fine[j] for j in (i, *self.next[i])), self.STRIP * self.gap[i]) * self.q, 2e-6)
                for i in self.used}

    def flush(self):
        """The skin of the ring where two plates of metal come close to the edge of the board, over each other, and the number
        of parts of every layer for its currents. None where there is no such place."""
        wide, inner, long, least, n, part = self.SKIN
        found = []
        plates = [i for i in self.used if not self.metal[i].is_empty]
        for i, j in zip(plates[:-1], plates[1:]):
            d = self.z[j] - self.z[i]
            both = self.metal[i].intersection(self.metal[j])
            both = grown(grown(both, -2 * d), 2 * d)  # plates, not lines
            at = self.board.boundary.intersection(both.buffer(d))
            if at.length > 10 * d:
                found.append((d, i, j, at))
        h = max((x[0] for x in found), default=0)
        found = [x for x in found if x[0] > h / 2]  # the stray field of a thin layer moves a resonance little
        near = shapely.union_all([x[3] for x in found])
        if near.length < part * self.board.boundary.length:
            return None
        parts = np.ones(self.N, int)
        for _, i, j, _ in found:
            parts[i:j] = n
        band = lambda k: grown(self.board, k * h).difference(self.board)
        size = max(long * h, least)
        area = band(wide)
        if near.length < 0.99 * self.board.boundary.length:
            area = area.intersection(near.buffer(2 * wide * h, join_style=2))
        self.rows = rings(grown(self.board, inner * h)) + rings(grown(self.board, wide * h))
        v, t = triangulate(area, rings(grown(self.board, inner * h)), lambda p: np.full(len(p), size))
        return Part(v, t, open=True), parts

    def unknowns(self, ring=None):
        """Number of unknowns on the metal, or with a ring of the whole matrix."""
        n = sum(p.T.shape[1] for p in self.sheets.values()) + self.vias
        if ring is not None:
            n += ring.n + ring.nt
            if self.skin:
                n += (self.skin[1].sum() - 1) * (self.skin[0].n + self.skin[0].nt)
        return n

    @property
    def top(self):
        return self.sheets.get(self.N)

    @property
    def bottom(self):
        return self.sheets.get(0)

    def barrels(self, vias):
        """Vias: polygons that are metal on every interface with metal which they reach, walls in between."""
        found = {}
        for v in vias:
            key = round(v['x'] / SNAP), round(v['y'] / SNAP), round(v['r'] / SNAP), int(v.get('n', 8))
            lo, hi = sorted((v['from'], v['to']))
            if lo == hi:
                raise ValueError('a via at x = %g, y = %g begins and ends on the same interface' % (v['x'], v['y']))
            on = [i for i in self.used if lo <= i <= hi]
            found.setdefault(key, set()).update(zip(on[:-1], on[1:]))
        for (x, y, r, n), steps in found.items():
            a = barrel(x * SNAP, y * SNAP, r * SNAP, n)
            ends = list(zip(a, np.roll(a, -1, 0)))
            first = {}
            for i in sorted({i for s in steps for i in s}):
                first[i] = len(self.cuts[i])
                self.cuts[i] += [(p, q, (p[1] - q[1], q[0] - p[0])) for p, q in ends]
                self.posts[i].append(Polygon(a))
                self.holes[i].append(((x * SNAP, y * SNAP), a, first[i]))
            for lo, hi in sorted(steps):
                self.walls += [Wall(lo, hi, (first[lo] + k, first[hi] + k)) for k in range(n)]
        for i, p in self.posts.items():
            if p:
                self.metal[i] = unary_union([self.metal[i], *p])

    def sort(self, ground, driven):
        """Hot and cold metal. Cold is a plate that a port refers to, or that vias connect with such a plate, or that covers
        most of the board and is not driven."""
        self.hot = {}
        plates = {i: pieces(grown(grown(m, -self.lams[i] / 20), self.lams[i] / 20)) for i, m in self.metal.items()}
        touch = lambda z, places: any(z.distance(c) < 1e-6 for c in places)
        cold = {i: [touch(z, ground[i]) for z in p] for i, p in plates.items()}
        if self.N == 1 and not driven.get(0):        # what is on the bottom of a single layer is taken as ground
            plates[0], cold[0] = [self.metal[0]] if 0 in self.metal else [], [True]
        else:
            fed = {i: unary_union([z for z in pieces(m) if touch(z, driven[i])]) for i, m in self.metal.items()}
            for i, p in plates.items():
                fed[i] = [not c and z.intersects(fed[i]) for c, z in zip(cold[i], p)]
                cold[i] = [c or (z.area > 0.6 * self.board.area and not d) for c, z, d in zip(cold[i], p, fed[i])]
            links = {}                           # vias: what they touch
            for i, q in self.posts.items():
                for a in q:
                    links.setdefault(a.wkb, []).extend((i, k) for k, z in enumerate(plates[i]) if z.intersects(a))
            for _ in range(len(self.used)):
                for l in links.values():
                    if any(cold[i][k] for i, k in l):
                        for i, k in l:
                            cold[i][k] = not fed[i][k]
        self.cold = {}
        for i, m in self.metal.items():
            self.cold[i] = unary_union([z for z, c in zip(plates.get(i, []), cold.get(i, [])) if c])
            hot = m.difference(self.cold[i])
            if self.N > 1:                       # not the corners of plates and what is only a via
                hot = unary_union([z for z in self.wide(i, hot) if z.area > 0.1 * self.gap[i] ** 2])
            self.hot[i] = hot
        if self.N == 1 and not driven.get(0) and 1 in self.hot and self.hot[1].area == 0:
            self.hot[1] = self.metal[1]
        self.slots = {i: unary_union(self.openings(i)) for i in self.metal}
        self.all_hot = unary_union(list(self.hot.values()))
        if self.all_hot.is_empty:
            self.all_hot = unary_union(list(self.metal.values()))

    def openings(self, i):
        """Slots and notches in the plates of ground on interface i, but not the holes around vias."""
        lam, m = self.lams[i], self.cold[i]
        if m.is_empty:
            return []
        gaps = grown(grown(m, lam / self.SLOT[0]), -lam / self.SLOT[0]).difference(grown(m, 1e-6))
        return [z for z in pieces(grown(gaps.difference(self.metal[i]), 1.1e-6))
                if np.hypot(*(np.subtract(z.bounds[2:], z.bounds[:2]))) > lam / self.SLOT[1]]

    def crossing(self, k, j):
        """Edges of slots where hot metal of the interface below or above crosses them; k, j: the two interfaces."""
        found = []
        for a, b in ((k, j), (j, k)):
            slots, h = self.slots[a], abs(self.z[k] - self.z[j])
            if not slots.is_empty and not self.hot[b].is_empty:
                found.append(slots.boundary.intersection(grown(self.hot[b], h / 2)))
        return unary_union(found)

    def wide(self, i, m):
        """The polygons of the metal m on interface i that are more than the inside of a via."""
        posts = unary_union(self.posts[i])
        return [z for z in pieces(m) if z.area > 1.05 * z.intersection(posts).area]

    def wall_port(self, p, ground, driven):
        """A port from the ground on one interface to the metal on another, at the end or across a line."""
        name, w = p.get('name', str(len(self.order) + 1)), float(p['width'])
        lo, hi = p['from'], p['to']
        if lo == hi:
            raise ValueError('port %s: it begins and ends on the same interface' % name)
        d, t = port_frame(p, self.metal[hi])
        r = np.asarray(p['ref'], float)
        a, b = np.round((r - t * w / 2) / SNAP) * SNAP, np.round((r + t * w / 2) / SNAP) * SNAP
        for i in self.used:
            if min(lo, hi) < i < max(lo, hi) and self.metal[i].intersects(LineString([a, b])):
                raise ValueError('port %s: there is metal on interface %d in between' % (name, i))
        at = {}
        for i in (hi, lo):
            for s in (-d, d):                    # the side with the metal
                if self.metal[i].contains(shapely.Point(r + s * 0.02 * w)):
                    break
            else:
                face = {0: 'the bottom', self.N: 'the top'}.get(i, 'interface %d' % i)
                raise ValueError('port %s: no metal on %s of the board there' % (name, face))
            rect = Polygon([a, b, b + s * w, a + s * w])
            self.metal[i] = shapely.snap(self.metal[i], MultiPoint([a, b]), 20 * SNAP)
            at[i] = len(self.cuts[i])
            self.cuts[i].append((a, b, tuple(s)))
            self.rects[i].append(rect.exterior)
        line = LineString([a, b])
        self.near[hi].append((line, w))
        self.near[lo].append((line, w / 3))
        ground[lo].append(shapely.Point(r))
        driven[hi].append(shapely.Point(r))
        self.names.append(name)
        self.order.append(('wall', len(self.walls) - self.vias))
        sign = -1 if (lo > hi) != bool(p.get('invert')) else 1
        self.walls.append(Wall(min(lo, hi), max(lo, hi), (at[min(lo, hi)], at[max(lo, hi)]), sign))

    def gap_port(self, p, ground, driven):
        """A port across a gap in the metal of one interface."""
        name, w, g = p.get('name', str(len(self.order) + 1)), float(p['width']), float(p['gap'])
        k, metal = p['layer'], self.metal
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
        for i in (k, *self.next[k]):
            self.near[i].append((rect, 0.75 * max(w, g)))
        ground[k].append(LineString(c[:2]))
        driven[k].append(LineString(c[2:]))
        self.names.append(name)
        self.order.append(('gap', len(self.gaps) - 1))

    def inset(self, m, widths):
        """Lines at these distances from the edges of m, where m is wider than four times the distance."""
        return [r for d in widths for r in rings(grown(grown(m, -2 * d), d))]

    def mesh(self, group):
        """{interface: Part} of the sheets in the group. Sheets that are much closer to each other than their triangles are
        long share one mesh: the same triangles wherever they have metal. The currents of two such sheets nearly cancel.
        Different triangles leave a rest that stores more energy than the field between them: the resonance of a patch would
        come out percents too low."""
        plans = {k: self.plan(k, group if len(group) > 1 else ()) for k in group}
        stars, good = self.stars(group, plans) if self.N > 1 else [], False
        while not good:                          # without those whose sides did not stay in one piece
            v, t = self.triangles(group, plans, stars)
            ok = self.complete(v, t, stars)
            stars, good = [x for x, y in zip(stars, ok) if y], all(ok)
        v, t, webs = self.web(v, t, stars)
        c, out = v[t].mean(1), {}
        for k in group:
            on = shapely.contains_xy(self.metal[k], *c.T) if len(group) > 1 else slice(None)
            own = [Star(*w, x[4].get(k)) for x, w in zip(stars, webs) if self.metal[k].contains(shapely.Point(x[0]))]
            out[k] = Part(v, t[on], cuts=self.cuts[k], rows=plans[k][2], stars=own)
        return out

    def triangles(self, group, plans, stars):
        """The mesh of the sheets in the group with one triangle for every sector of the stars: vertices, triangles."""
        lines, fixed, sizes, taken = [], [], [], [x[2] for x in stars]
        for k, (own, size, _, inner, largest) in plans.items():
            size = list(size)
            left = [i for i, x in enumerate(self.holes[k]) if not any(x[0] == y[0] for y in stars)]
            posts = [self.posts[k][i] for i in left]
            fixed += [p.exterior for p in posts]
            if self.N > 1 and posts:
                size.append(grow(1.3 * np.sqrt(min(p.area for p in posts) / np.pi), unary_union(posts), self.VIA[0], largest))
                fixed += self.webs(posts, inner, own, unary_union(taken), largest)
            if stars:
                finest = 0.1 * min(np.sqrt(x[2].area) for x in stars)
                size.append(grow(finest, MultiPoint([x[0] for x in stars]), self.VIA[0], largest))
                fixed += self.discs(stars, inner, largest / self.VIA[0])
            if not size or self.hot[k].is_empty and len(size) == len(self.near[k]):
                size.append(lambda p, largest=largest: np.full(len(p), largest))
            m = self.metal[k]
            shapely.prepare(m)
            size = least(*size)
            sizes.append(size if len(group) == 1 or self.hot[k].is_empty else
                         lambda p, m=m, size=size: size(p) + shapely.distance(m, shapely.points(p)))
            lines += own if len(group) == 1 else rings(m) + own
        near, factor = least(*sizes), 1 if len(group) == 1 else self.THIN[1]
        spokes = [LineString([c, x]) for c, _, p, *_ in stars for x in p.exterior.coords[:-1]]
        return triangulate(unary_union([self.metal[k] for k in group]), lines, lambda p: factor * near(p), fixed, self.N > 1,
                           [p.exterior for p in taken] + spokes)

    @staticmethod
    def complete(v, t, stars):
        """Whether the mesh has every star as one triangle per sector, with another triangle behind each of its sides."""
        key = lambda x: [tuple(y) for y in np.round(np.asarray(x) / GRID).astype(np.int64)]
        number = {k: i for i, k in enumerate(key(v))} if stars else {}
        sides = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1) @ [len(v), 1]
        side, count = np.unique(sides, return_counts=True)
        out = []
        for c, _, polygon, *_ in stars:
            i, w = (np.array([number.get(x, -1) for x in key(y)]) for y in ([c], polygon.exterior.coords[:-1]))
            e = np.sort(np.stack([w, np.roll(w, -1)], 1), 1) @ [len(v), 1]
            k = np.minimum(np.searchsorted(side, e), len(side) - 1)
            out.append(bool(i[0] >= 0 and (w >= 0).all() and (side[k] == e).all() and (count[k] == 2).all()
                            and (t == i[0]).sum() == len(w)))
        return out

    def stars(self, group, plans):
        """Where vias of the sheets in the group have room for large triangles around them, see board.Star: centre, corners
        of the via, polygon, number of lines in the web, {interface: first cut of the via there}."""
        posts, out = {}, []
        for k in group:
            for c, p, cut in self.holes[k]:
                posts.setdefault((c, p.tobytes()), (p, {}))[1][k] = cut
        if not posts:
            return out
        over, gap, uneven, room, step = self.STAR
        lines = shapely.union_all([LineString(r.coords) for k in group for r in rings(self.metal[k]) + plans[k][0]])
        shapely.prepare(lines)
        size = least(*(f for k in group for f in plans[k][1])) if any(plans[k][1] for k in group) else None
        largest = min(plans[k][4] for k in group)
        centres = np.array([c for c, _ in posts])
        for (c, _), (p, cuts) in posts.items():
            r = np.linalg.norm(p - c, axis=1)
            u = (p - c) / r[:, None]
            most = over * largest
            ray = shapely.intersection(shapely.linestrings(np.stack([np.broadcast_to(c, u.shape), c + most * u], 1)), lines)
            R = np.where(shapely.is_empty(ray), most, gap * shapely.distance(shapely.Point(c), ray))
            R = np.where(np.isfinite(R), R, most)
            d = centres - c                      # half of the way to the other vias
            along = u @ d.T
            with np.errstate(divide='ignore', invalid='ignore'):
                R = np.minimum(R, np.where(along > 0, 0.45 * (d ** 2).sum(1) / along, np.inf).min(1))
            for _ in range(20):
                small = R > over * size(c + R[:, None] * u) if size else np.zeros(len(R), bool)
                R = np.where(small, 0.85 * R, R)
                R = np.minimum(R, uneven * np.minimum(np.roll(R, 1), np.roll(R, -1)))
                tip = np.round((c + R[:, None] * u) / SNAP) * SNAP
                sector = shapely.polygons(np.stack([np.broadcast_to(c, u.shape), tip, np.roll(tip, -1, 0)], 1))
                hit = shapely.intersects(lines, sector)
                R = np.where(hit | np.roll(hit, 1), 0.85 * R, R)
                if not (hit.any() or small.any()):
                    break
            else:
                continue
            if (R > room * r).all():
                out.append((c, p, Polygon(tip), max(1, int(np.ceil(np.log((R / r).mean()) / np.log(step)))), cuts))
        return out

    @staticmethod
    def web(v, t, stars):
        """Divides the large triangles around the vias into a web: new vertices and triangles, and for every star the numbers
        of its centre and of the vertices of its web, see board.Star."""
        if not stars:
            return v, t, []
        key = lambda x: [tuple(y) for y in np.round(np.asarray(x) / GRID).astype(np.int64)]
        number = {k: i for i, k in enumerate(key(v))}
        found, n, more = [], len(v), []
        for c, p, polygon, m, _ in stars:
            tip = np.asarray(polygon.exterior.coords)[:-1]
            r, R = np.linalg.norm(p - c, axis=1), np.linalg.norm(tip - c, axis=1)
            w = c + (r * (R / r) ** (np.arange(m + 1)[:, None] / m))[..., None] * ((tip - c) / R[:, None])
            w[0] = p
            mid = (w[1:] + w[:-1] + np.roll(w[1:], -1, 1) + np.roll(w[:-1], -1, 1)) / 4
            more += [w[:-1].reshape(-1, 2), mid.reshape(-1, 2)]
            own = n + np.arange(2 * m * len(p)).reshape(2, m, -1)
            found.append((number[key([c])[0]], np.concatenate([own[0], [[number[x] for x in key(tip)]]]), own[1]))
            n += own.size
        t = t[~np.isin(t, [c for c, *_ in found]).any(1)]
        return np.concatenate([v, *more]), np.concatenate([t, *(Star(*x).triangles() for x in found)]), found

    def plan(self, k, group=()):
        """For the mesh of the metal on interface k: lines, functions with the size of the triangles (the smallest counts),
        rows along the edges (see Part.sharpen), region inside of the rows, largest size. group: interfaces that share the
        mesh, they have lines along their edges already."""
        m, h, lam, q, d1 = self.metal[k], self.gap[k], self.lams[k], self.q, self.strip[k]
        size = [grow(s * q, x, 0.5, 1.0) for x, s in self.near[k]]
        sheet = m if self.N == 1 else unary_union(self.wide(k, m))
        if self.hot[k].is_empty:
            rows = max(d1, min(0.1 * h, narrowest(m, h * SIZES) / 10) * q)
            inner = grown(grown(sheet, -2 * rows), rows)
            lines = rings(inner)
            largest = q * lam / self.GROUND[1]
        else:
            rows, widths = d1, [r * d1 for r in self.ROWS]
            lines = self.inset(sheet, widths)
            inner = grown(grown(sheet, -2 * widths[-1] - h), widths[-1] + h / 2)
            largest = q * lam / (self.TOP[1] if self.cold[k].is_empty else self.TOP[2])
            size += [grow(q * lam / self.TOP[0], unary_union(rings(self.hot[k])), self.TOP[3], largest)]
        edges = [(m, rows)]
        slots = self.slots[k]
        if self.hot[k].is_empty and not slots.is_empty:  # the current is as strong there as at the edges of lines
            lines = [x for r in lines for x in _parts(LineString(r.coords).difference(grown(slots, 2 * rows)))]
            lines += [x for r in self.ROWS for z in rings(grown(slots, r * d1))
                      for x in _parts(LineString(z.coords).intersection(sheet))]
            size.append(grow(q * lam / self.TOP[0], unary_union(rings(slots)), self.TOP[3], largest))
            inner = inner.difference(grown(slots, 1.5 * self.ROWS[-1] * d1))
            edges = [(m.union(slots), rows), (self.board.envelope.buffer(1).difference(slots), d1)]
        done = None
        for j in self.next[k]:                   # lines at the edges of the hot metal above and below
            hot, h = self.hot[j], abs(self.z[j] - self.z[k])
            cross = self.crossing(k, j)
            if not cross.is_empty:               # the current turns there within the distance of the two sheets
                size.append(grow(q * self.CROSS[0] * h, cross, self.CROSS[1], largest))
            if hot.is_empty or m.is_empty:
                continue
            if self.N == 1:
                hot = self.metal[j]
            top = grown(grown(hot, h / 8), -h / 8)
            top = grown(grown(top, -h / 8), h / 8).union(hot.difference(grown(top, h / 8)))
            new = [r for d in ((0, 0.625 * h) if j in group else (0, 0.625 * h, -0.375 * h)) for r in rings(grown(top, d).intersection(inner))]
            if done is not None and new:         # no slivers between the lines of both
                new = [x for r in new for x in _parts(LineString(r.coords).difference(done))]
            lines += new
            if new:
                done = unary_union([LineString(r.coords) for r in new]).buffer(0.1 * h)
            size += [grow(q * lam / self.GROUND[0], unary_union(rings(self.hot[j])), self.GROUND[2], largest)]
        return lines + self.rects[k], size, edges, inner, largest

    def webs(self, posts, inner, lines, stars, largest):
        """Lines around the vias posts that let the triangles grow quickly with the distance from them: polygons with VIA[1]
        times the radius of the last one, the first one joined to the via by spokes where nothing is in the way. They keep
        away from the stars around other vias, whose sides must stay in one piece."""
        out = []
        taken = unary_union([LineString(x.coords) for x in lines] + [stars])
        centre = np.array([p.centroid.coords[0] for p in posts])
        radius = np.sqrt([p.area / np.pi for p in posts])
        corners = [np.asarray(p.exterior.coords)[:-1] for p in posts]
        for p, c in zip(corners, centre):
            out += [LineString([c, x]) for x in p]
        ring = [Polygon(c + self.VIA[1] * (p - c)) for p, c in zip(corners, centre)]
        tree = shapely.STRtree(ring)
        free = [not taken.intersects(z) and inner.contains(z) and len(tree.query(z, 'intersects')) == 1 for z in ring]
        for z, p, c, f in zip(ring, corners, centre, free):
            if f:
                out += [z.exterior, *(LineString([x, c + self.VIA[1] * (y - c)]) for x, z in zip(p, np.roll(p, 1, 0))
                                       for y in (x, z))]
        d, blocked = self.VIA[1] * radius.min(), unary_union([z for z, f in zip(ring, free) if f] or [Polygon()])
        first = True
        while d < largest:
            near = [i for i in range(len(posts)) if not (first and free[i])]
            disc = unary_union([Polygon(barrel(*centre[i], d * radius[i] / radius.min(), 8)) for i in near])
            disc = disc.simplify(0.1 * d).intersection(inner).difference(grown(stars, 0.3 * d))
            if first:
                disc = disc.difference(blocked)
            out += [x for z in pieces(disc) if z.area > d * d for x in rings(z)]
            d, first = d * self.VIA[1], False
        return out

    def discs(self, stars, inner, reach):
        """Lines along rows of stars at growing distances from their centres, up to `reach`: the triangles between two lines
        are as large as those along the lines, so without them the sides of small stars in a row would set the size far into
        the metal."""
        out, d = [], self.VIA[1] * np.sqrt(min(p.area for _, _, p, *_ in stars) / np.pi)
        taken, c = unary_union([x[2] for x in stars]), np.array([x[0] for x in stars])
        apart = np.sort(np.linalg.norm(c[:, None] - c, axis=2), 1)[:, 1:2].min(1, initial=np.inf)  # to the next star
        while d < reach:
            row = apart < d
            if row.any():
                disc = MultiPoint(c[row]).buffer(d).union(grown(taken, 0.3 * d))
                disc = disc.buffer(d).buffer(-d).simplify(0.1 * d)  # straight along the row
                out += [x for r in rings(disc.intersection(inner))
                        for x in _parts(LineString(r.coords).difference(grown(taken, 0.2 * d)))]
            d *= self.VIA[1]
        return out

    def ring(self, lo, hi):
        """The ring for the frequencies from lo to hi."""
        q, h, lam0 = self.q, self.h, 2 * C0 / (lo + hi)
        x0, y0, x1, y1 = self.board.bounds
        width = min(0.19 * lam0, 0.6 * max(x1 - x0, y1 - y0))
        alone = self.all_hot.difference(unary_union(list(self.cold.values())))
        inner = least(*[grow(q * max(self.RING[0] * h, self.lam / self.RING[1]), x, g, q * lam0 / self.RING[3])
                        for x, g in zip((self.all_hot, alone), self.RING[2]) if not x.is_empty])
        out = min(q * lam0 / self.RING[4], width / 2)
        size = lambda p: np.where(shapely.distance(self.board, shapely.points(p)) < width / 2, inner(p), out)
        return Part(*triangulate(grown(self.board, width).difference(self.board), self.rows, size), open=True)


def _parts(x):
    """The lines that x consists of."""
    return [z for z in getattr(x, 'geoms', [x]) if z.geom_type == 'LineString' and not z.is_empty]
