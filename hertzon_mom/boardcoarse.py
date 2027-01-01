"""The mesh level 'coarse' of the board solver, for boards with all the copper of a real layout.

The other levels resolve the charge along every edge of the metal, because a resonance or a match depends on it. What a
board radiates and the inductance of its loops depend much less on it, and the copper of a real board has thousands of
short edges: pads, the clearances around vias and lines, thermal reliefs. Here

- short notches and holes narrower than `detail` within one piece of metal are closed, and the outlines follow the real
  ones within a third of it. Slots stay open however narrow they are, because the current has to flow around them, and
  pieces of metal stay apart from each other and from the vias that pass through them,
- small metal that no port reaches, neither directly nor over vias, is left out,
- vias have four sides, and there are no rows of narrow triangles along the edges,
- triangles are small at the ports, where the current is strongest, and grow with the distance from them and from the edges,
- two sheets close to each other have the same triangles, because their opposite currents nearly cancel: with different ones
  what is left, the field far away, comes out too low,
- the edges of long narrow gaps over other metal have short sides near the ports. The current of a loop flows around the end of
  such a slot; with long sides there its inductance and its field come out too high.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union

from .board import C0, Part, Star
from .boardmesh import SNAP, Layout, _parts, barrel, between, divide, filled, grow, grown, least, pieces, rings
from .mesh import port_frame

SLOT = 2.5e-3, 50                                # m, and the wavelength over this: length of the slots that stay open, at most
MOST = 18000                                     # unknowns, 11 GB of memory: boards with more get the next step
STEPS = [dict(DETAIL=(0.5e-3, 100), FAR=(0.1, 4), PORT=8, RATE=0.8, EDGE=0.15),  # see Coarse
         dict(DETAIL=(0.7e-3, 70), FAR=(0.15, 4), PORT=6, RATE=1.0, EDGE=0.2),
         dict(DETAIL=(1e-3, 50), FAR=(0.2, 4), PORT=5, RATE=1.3, EDGE=0.3)]


def closed(z, d, longest, others, vias, far):
    """The polygon z with its notches and holes narrower than d and shorter than longest closed where far, a function of
    parts, says so, but not where other metal (others) lies in them or a via, (point, radius), that z does not touch, and not
    where that would bridge a slot. Holes up to longest wide with nothing in them are closed as well."""
    q = grown(grown(z, d / 2), -d / 2).union(z)
    if others:
        q = q.difference(grown(unary_union(others), d / 4)).union(z)
    passing = [(p, r) for p, r in vias if q.distance(p) < 1.3 * r and not z.distance(p) < r]
    if passing:
        q = q.difference(unary_union([p.buffer(1.3 * r + d / 4, quad_segs=2) for p, r in passing])).union(z)
    new = [p for p in pieces(q.difference(z)) if p.area > (0.02 * d) ** 2]
    if new:                                      # what is new has one side at most towards the open: it ends a slot, not cuts it
        x0, y0, x1, y1 = shapely.bounds(new).T
        good, tree = (np.hypot(x1 - x0, y1 - y0) < longest) & far(new), shapely.STRtree(new)
        free = shapely.line_merge(q.boundary.difference(grown(z, 1e-7)))
        free = [s.interpolate(0.5, normalized=True) for s in _parts(free) if s.length > 0.02 * d]
        if free:
            good &= np.bincount(tree.query(free, 'dwithin', 1e-6)[1], minlength=len(new)) < 2
        z = max(pieces(unary_union([z, *(grown(p, 1e-8) for p, ok in zip(new, good) if ok)]).buffer(0)), key=lambda x: x.area)
    if not z.interiors:
        return z
    holes = np.array([Polygon(r) for r in z.interiors])
    x0, y0, x1, y1 = shapely.bounds(holes).T
    keep = (np.hypot(x1 - x0, y1 - y0) > longest) | ~far(holes)
    if others or passing:
        keep[shapely.STRtree([*others, *(p for p, _ in passing)]).query(holes, 'intersects')[0]] = True
    return Polygon(z.exterior, [r for r, k in zip(z.interiors, keep) if k])


def simplified(p, tolerance, vias, places):
    """The polygons p of one interface with fewer corners. A straight line takes the place of a part of the outline (Douglas and
    Peucker) if it is up to tolerance, a function of this part, away from it and leaves more than half of the distance to
    everything else: the other polygons, the opposite side of the own one and the vias, (point, radius), that pass through
    holes. The vias in the metal and the places, points, stay in it."""
    tree = shapely.STRtree(p)
    on = tree.query([q for q, _ in vias], 'dwithin', [r for _, r in vias])[0] if vias else []
    past = [q.buffer(1.3 * r, quad_segs=2) for k, (q, r) in enumerate(vias) if k not in on]
    inside = shapely.STRtree(places + [vias[k][0] for k in np.unique(on).astype(int)])
    loops = [np.asarray(r.coords)[:-1] for z in p + past for r in (z.exterior, *z.interiors)]
    n = np.array([len(x) for x in loops])
    start, X = np.cumsum(n) - n, np.concatenate(loops)
    after = np.arange(1, len(X) + 1)
    after[start + n - 1] = start
    sides = shapely.linestrings(np.stack([X, X[after]], 1))
    near = shapely.STRtree(sides)

    def free(ring, i, j, line, far):
        """The straight line from corner i to j may take the place of the outline between them."""
        o, m = start[ring], n[ring]
        body = Polygon(line)
        if len(inside.query(body, 'contains')):
            return False
        chord, k = LineString([line[0], line[-1]]), near.query(body, 'dwithin', 2.5 * far)
        at = np.where((k >= o) & (k < o + m), (k - o - i) % m, m)  # corners of the own outline from i on
        k, at = k[at >= j - i], at[at >= j - i]
        if not len(k):
            return True
        other = sides[k]
        for x, c in ((j - i, 1), (m - 1, 0)):    # of the two sides next to the line the half that is farther away
            for q in np.flatnonzero(at == x):
                e = X[[k[q], after[k[q]]]]
                other[q] = LineString([e.mean(0), e[c]])
        return not (shapely.contains_xy(body, *X[k[at != j - i]].T).any() or (
            shapely.distance(chord, other) < 0.6 * shapely.distance(LineString(line), other)).any())

    def fewer(ring):
        c, m = loops[ring], n[ring]
        if m < 5:
            return c
        box = np.asarray(Polygon(c).minimum_rotated_rectangle.exterior.coords)
        u, v = c @ (box[1] - box[0]), c @ (box[2] - box[1])
        u, v = u / max(np.ptp(u), 1e-30), v / max(np.ptp(v), 1e-30)
        first = sorted({int(np.argmax(a * u + b * v)) for a in (1, -1) for b in (1, -1)})  # the corners of the outline
        keep, todo = set(first), list(zip(first, first[1:] + [first[0] + m]))
        while todo:
            i, j = todo.pop()
            if j - i < 2:
                continue
            line = c[np.arange(i, j + 1) % m]
            d = line[-1] - line[0]
            along = np.clip((line - line[0]) @ d / max(d @ d, 1e-30), 0, 1)
            away = np.linalg.norm(line - line[0] - along[:, None] * d, axis=1)
            k = int(np.argmax(away))
            if away[k] > 1e-9 and (away[k] > tolerance(line) or not free(ring, i, j, line, away[k])):
                k = k if 0 < k < j - i else (j - i) // 2
                keep.add((i + k) % m)
                todo += [(i, i + k), (i + k, j)]
        return c[sorted(keep)]

    out, ring = [], 0
    for z in p:
        x = [fewer(ring + k) for k in range(1 + len(z.interiors))]
        ring += len(x)
        q = Polygon(x[0], x[1:])
        out.append(q if q.is_valid else z)
    return out


def largest(z):
    return max(pieces(z), key=lambda x: x.area)


class Foot:
    """Where a port begins on the metal of an interface: on a line with the middle q and half of its length t, from where
    the metal goes on in the direction s. at: a point of the metal behind it, `inside` metres from the line."""

    def __init__(self, layer, q, t, s, inside):
        self.layer, self.q, self.t, self.s, self.at = layer, q, t, s, Point(q + inside * s)

    def strip(self, e):
        """What is up to e behind the line."""
        q, t, s = self.q, self.t, self.s
        return Polygon([q - t, q + t, q + t + e * s, q - t + e * s])


def feet(p, metal):
    """The feet of the port p, and the length of its gap or None. metal: {interface: polygons}."""
    w, r, g = float(p['width']), np.asarray(p['ref'], float), p.get('gap')
    if g:
        d = np.asarray(p['dir'], float) / np.linalg.norm(p['dir'])
        t = np.array([-d[1], d[0]]) * w / 2
        return [Foot(p['layer'], r, t, -d, 0.02 * g), Foot(p['layer'], r + g * d, t, d, 0.02 * g)], g
    if p['to'] not in metal:
        return [], None
    d, t = port_frame(p, unary_union(metal[p['to']]))
    return [Foot(p[k], r, t * w / 2, s * d, 0.02 * w) for k in ('from', 'to') for s in (-1, 1)], None


class Coarse(Layout):
    """See Layout. step: number of the STEPS, by default the first one with up to MOST unknowns, or `room` of them where the memory
    has no more, else the last. notes: what was changed, for the log. Of a step
    DETAIL: width of the gaps in the metal that are closed at the ports (m), at most the wavelength over the second number,
    FAR: growth of this width with the distance from the ports, up to so many times as much,
    PORT: triangles at a port, its width over this,
    RATE: growth of the triangles with the distance from ports and edges,
    EDGE: longest side at the edges of slots over other metal, over the distance from the ports."""

    WIDE = 8e-3                                  # m, width of these slots, at most
    SIZE = 25, 8                                 # largest triangles: wavelength and diagonal of the board over these numbers
    SMALL = 20                                   # metal without a port and holes of the board: left out below the wavelength over
                                                 # this

    @np.errstate(divide='ignore', invalid='ignore')  # GEOS raises the flags of the processor without an effect on the result
    def __init__(self, geo, fmax, level='coarse', step=None, room=np.inf):
        lam = C0 / fmax / np.sqrt(max(geo['er'].real.max(), 1))
        self.slot, had = min(SLOT[0], lam / SLOT[1]), None
        for self.step in range(len(STEPS)) if step is None else [step]:
            vars(self).update(STEPS[self.step])
            self.detail = min(self.DETAIL[0], lam / self.DETAIL[1])
            super().__init__(self.tidy(geo, lam / self.SMALL), fmax, level)
            n = self.unknowns(self.ring(0.95 * fmax, fmax))
            if n <= min(MOST, room):
                break
            had = had or n
        if had and self.step:
            self.notes.insert(0, 'step %d of %d of the coarse mesh: with the first one there would be %d unknowns%s' % (
                self.step + 1, len(STEPS), had, ', too many for the free memory' if had <= MOST else ''))

    # ---- the metal --------------------------------------------------------------------------------------------------
    def tidy(self, geo, small):
        """The geometry dictionary without the details that this mesh does not follow. small: length of the metal without a
        port and of the holes in the board that are left out."""
        metal = {i: unary_union([x if isinstance(x, shapely.Geometry) else shape(x) for x in p]).buffer(0).simplify(self.detail / 50)
                 for i, p in geo['metal'].items() if len(p)}
        metal = {i: [z for z in pieces(p) if z.area > (0.1 * self.detail) ** 2] for i, p in metal.items()}
        metal = {i: p for i, p in metal.items() if p}
        every, layer = [z for p in metal.values() for z in p], np.array([i for i, p in metal.items() for z in p])
        first = {i: int(np.argmax(layer == i)) for i in metal}
        tree = {i: shapely.STRtree(p) for i, p in metal.items()}
        touch = lambda i, p, r: [first[i] + int(k) for k in tree[i].query(p, 'dwithin', r)] if i in tree else []
        ports = []                               # [((number of the piece, its foot), ..), gap]
        for p in geo['ports']:
            f, gap = feet(p, metal)
            ports.append(([(k, x) for x in f for k in touch(x.layer, x.at, 1e-6)[:1]], gap))
        self.places = shapely.MultiLineString([LineString([f.q - f.t, f.q + f.t]) for x, _ in ports for _, f in x])
        # pieces that vias connect make one conductor; those with a port count, the others only if they are large
        group = list(range(len(every)))

        def find(x):
            while group[x] != x:
                group[x] = x = group[group[x]]
            return x

        vias = []                                # (via, {interface: the pieces that it touches})
        for v in geo['vias']:
            on = {i: touch(i, Point(v['x'], v['y']), v['r']) for i in range(min(v['from'], v['to']), max(v['from'], v['to']) + 1)}
            vias.append((v, on))
            x = sum(on.values(), [])
            for a, b in zip(x[:-1], x[1:]):
                group[find(a)] = find(b)
        size = {}
        for k, z in enumerate(every):
            size.setdefault(find(k), []).append(z.bounds)
        size = {k: np.hypot(*(np.max(b, 0)[2:] - np.min(b, 0)[:2])) for k, b in size.items()}
        fed = {find(k) for f, _ in ports for k, _ in f}
        keep = np.array([find(k) in fed or size[find(k)] > small for k in range(len(every))], bool)
        vias = [(v, on) for v, on in vias if any(keep[k] for x in on.values() for k in x)]
        board = filled(geo['board'], geo['vias'])
        for _ in range(5):                       # with half of the detail where metal would touch or come apart
            new = {}
            for i in metal:
                k = np.flatnonzero(keep & (layer == i)).tolist()
                on = [(Point(v['x'], v['y']), v['r']) for v, x in vias if i in x]
                new.update(zip(k, self.smooth(dict(zip(k, (every[q] for q in k))), ports, on)))
            if self.same(new, layer, ports, vias):
                break
            self.detail /= 2
        self.notes = ['short notches and holes of the metal narrower than %.2g mm at the ports and %.2g mm far from them are '
                      'closed, its outlines simplified by up to a third of it' % (1e3 * self.detail, 1e3 * self.FAR[1] * self.detail)]
        if not keep.all():
            self.notes.append('%d pieces of metal without a connection to a port, up to %.2g mm long, are left out' % (
                (~keep).sum(), 1e3 * max(size[find(k)] for k in np.flatnonzero(~keep))))
        return {**geo, 'board': self.around(board, unary_union(list(new.values())), small),
                'metal': {i: [z for k, z in new.items() if layer[k] == i] for i in metal if keep[layer == i].any()},
                'vias': [{**v, 'n': 4} for v, _ in vias]}

    def width(self, x):
        """The width of the gaps that are closed at x, which grows with the distance from the ports."""
        if self.places.is_empty:
            return self.detail * self.FAR[1]
        return np.minimum(self.detail + self.FAR[0] * shapely.distance(x, self.places), self.detail * self.FAR[1])

    def smooth(self, p, ports, vias):
        """The pieces p {number: polygon} of the metal on one interface without small details, as a list. At a port the metal
        ends over its whole width, and the gap of the port stays open."""
        d, names, out = self.detail, list(p), list(p.values())
        tree, at = shapely.STRtree(out), shapely.STRtree([x for x, _ in vias]) if vias else None
        far = 2 * max([r for _, r in vias], default=0) + 2 * self.FAR[1] * d
        near = [[k for k in tree.query(z, 'dwithin', 2 * self.FAR[1] * d) if k != i] for i, z in enumerate(out)]
        through = [[vias[k] for k in at.query(z, 'dwithin', far)] if vias else [] for z in out]
        own = {}                                 # gaps of the ports that begin and end on the same piece
        for f, g in ports:
            if g and len(f) == 2 and f[0][0] == f[1][0]:
                own[f[0][0]] = min(own.get(f[0][0], d), 0.9 * g)
        for i, k in enumerate(names):
            o = [out[j] for j in near[i]]
            for w in d * 2.0 ** np.arange(np.log2(self.FAR[1]) + 0.01):
                out[i] = closed(out[i], own.get(k, d) if w == d else w, min(3 * w, self.slot), o, through[i],
                                lambda x: shapely.distance(x, self.places) >= (w - d) / self.FAR[0])
        out = simplified(out, lambda x: self.width(LineString(x)) / 3, vias, [f.at for x, _ in ports for k, f in x if k in p])
        for k, f in ((k, f) for x, _ in ports for k, f in x if k in p):
            i = names.index(k)
            strip = f.strip(2 / 3 * d)
            for z in (out[j] for j in near[i]):
                strip = strip.difference(grown(z, min(d / 12, 0.5 * z.distance(out[i]))))
            out[i] = largest(unary_union([out[i], strip]))
        for f, g in ports:
            if g and f and f[0][0] in p:
                gap = f[0][1].strip(-g)
                out = [largest(z.difference(gap)) if z.intersects(gap) else z for z in out]
        return out

    @staticmethod
    def same(new, layer, ports, vias):
        """The pieces of metal are as separate as they were, and touch the same vias and ports."""
        tree = {}
        for i in set(layer[list(new)].tolist()):
            k = [k for k in new if layer[k] == i]
            tree[i] = k, shapely.STRtree([new[q] for q in k])
            a, b = tree[i][1].query([new[q] for q in k], 'dwithin', 1e-7)
            if (a != b).any():
                return False
        for v, on in vias:
            a = Polygon(barrel(v['x'], v['y'], v['r'], 4))
            for i, x in on.items():
                if i in tree and {tree[i][0][q] for q in tree[i][1].query(a, 'intersects')} != {k for k in x if k in new}:
                    return False
        return all(new[k].distance(f.at) == 0 for x, _ in ports for k, f in x if k in new)

    def around(self, board, metal, small):
        """The outline of the board with fewer corners, around the metal."""
        t = self.FAR[1] * self.detail / 3
        size = lambda r: np.hypot(r.bounds[2] - r.bounds[0], r.bounds[3] - r.bounds[1])
        holes = [r for z in pieces(board) for r in z.interiors if size(r) > small]
        while t > 1e-6:
            out = unary_union([Polygon(z.exterior.simplify(t)) for z in pieces(board)]).difference(
                unary_union([Polygon(r).simplify(t) for r in holes]))
            if out.covers(metal) or not board.covers(metal):
                return out
            t /= 2
        return board

    @staticmethod
    def outline(polys, h, longest):
        """The metal and the board are ready, see tidy."""
        return shapely.set_precision(unary_union(polys), SNAP)

    # ---- the mesh ---------------------------------------------------------------------------------------------------
    def strips(self):
        return dict.fromkeys(self.used, 0.0)

    def openings(self, i):
        return []

    def flush(self):
        """The skin of the ring matters for the resonances of thin plates only."""
        return None

    def plan(self, k):
        x0, y0, x1, y1 = self.board.bounds
        largest = min(self.lams[k] / self.SIZE[0], np.hypot(x1 - x0, y1 - y0) / self.SIZE[1])
        size = []
        for x, _ in self.near[k]:
            c = np.asarray(x.coords if x.geom_type == 'LineString' else x.exterior.coords)
            width = np.linalg.norm(np.diff(c, axis=0), axis=1).max()
            size.append(grow(np.clip(width / self.PORT, 0.6 * self.detail, largest), x, self.RATE, largest))
        return list(self.rects[k]), size, [], None, largest

    def slits(self, k, group):
        """The long narrow gaps within one piece of metal of sheet k that lie over the metal of the close sheets, as a list."""
        others, w, out = unary_union([self.metal[j] for j in group if j != k]), self.WIDE, []
        if others.is_empty or self.places.is_empty:
            return out
        for z in pieces(self.metal[k]):
            for x in pieces(grown(grown(z, w / 2), -w / 2).difference(self.metal[k])):
                x0, y0, x1, y1 = x.bounds
                if np.hypot(x1 - x0, y1 - y0) > self.slot and x.intersection(others).area > 0.5 * x.area:
                    out.append(x)
        return out

    def mesh(self, group):
        """{interface: Part} of the sheets in the group, see Layout.mesh. Every sheet has the lines of all, and its parts between
        the same lines get the same triangles."""
        plans = {k: self.plan(k) for k in group}
        lines = {k: [LineString(r.coords) for r in rings(self.metal[k]) + plans[k][0]] for k in group}
        for k in group:
            plans[k][0].extend(r for j in group if j != k for r in lines[j])
        slots = unary_union([x for k in group for x in self.slits(k, group)])
        largest = min(plans[k][4] for k in group)
        size = least(lambda p: np.full(len(p), largest), *(f for k in group for f in plans[k][1]))

        def sides(p):
            """The longest sides of the triangles on the lines."""
            q, s = shapely.points(p), size(p)
            if slots.is_empty:
                return s
            short = np.maximum(self.detail / 2, self.EDGE * shapely.distance(self.places, q))
            return np.where(shapely.distance(slots, q) < 1e-6, np.minimum(s, short), s)

        stars = {k: self.stars([k], {k: plans[k]}) for k in group}
        good = False
        while not good:                          # without those whose sides did not stay in one piece
            faces, number, of, single = [], {}, {}, []
            for k in group:
                taken = {x[0] for x in stars[k]}
                once = [p.exterior for p, x in zip(self.posts[k], self.holes[k]) if x[0] not in taken]
                once += [x[2].exterior for x in stars[k]]
                once += [LineString([x[0], c]) for x in stars[k] for c in x[2].exterior.coords[:-1]]
                once = [LineString(x.coords) for x in once]
                lines = [LineString(r.coords) for r in rings(self.metal[k]) + plans[k][0]]
                single += once
                of[k] = []
                for f in between(self.metal[k], lines + once):
                    n = number.setdefault(f.normalize().wkb, len(faces))
                    if n == len(faces):
                        faces.append(f)
                    of[k].append(n)
            v, t, face = divide(faces, sides, whole=True, single=single, field=(self.RATE, size))
            good, own = True, {}
            for k in group:
                own[k] = t[np.isin(face, of[k])]
                ok = self.complete(v, own[k], stars[k])
                stars[k], good = [x for x, y in zip(stars[k], ok) if y], good and all(ok)
        out = {}
        for k in group:
            used, n = np.unique(own[k], return_inverse=True)
            vk, tk, webs = self.web(v[used], n.reshape(-1, 3), stars[k])
            out[k] = Part(vk, tk, cuts=self.cuts[k], stars=[Star(*w, x[4].get(k)) for x, w in zip(stars[k], webs)])
        return out
