"""Triangulate planar metal (shapely polygons, metres) with port feed lines and embedded delta-gap lines (gmsh)."""
import numpy as np
import gmsh
from shapely.geometry import box, shape, Polygon, MultiPolygon, Point
from shapely.ops import unary_union


def port_frame(port, metal):
    """Outward unit vector d and transverse unit t of a port at the edge of the metal.

    An explicit outward direction port['dir'] ([dx, dy], along x or y) wins; otherwise the side of the metal's
    bounding box nearest to the port's reference point gives it."""
    if port.get('dir') is not None:
        d = np.asarray(port['dir'], float); d = d / np.linalg.norm(d)
        if min(abs(d[0]), abs(d[1])) > 1e-9:
            raise ValueError(f"port {port.get('name', '')}: the direction must be along x or y")
        return d, np.array([-d[1], d[0]])
    x, y = port['ref']; bx0, by0, bx1, by1 = metal.bounds
    if port['axis'] == 'X':
        d = np.array([-1.0, 0.0]) if abs(x - bx0) < abs(x - bx1) else np.array([1.0, 0.0])
    else:
        d = np.array([0.0, -1.0]) if abs(y - by0) < abs(y - by1) else np.array([0.0, 1.0])
    return d, np.array([-d[1], d[0]])


RING_TOL = 1e-7   # m: vertices closer than this are one (gmsh merges points within its own tolerance, 1e-8 m,
                  # and then cannot create the edge between them)


def clean_ring(coords, tol: float = RING_TOL) -> list:
    """Vertices of a closed ring without the repeated last one, without vertices closer than tol to the previous
    one and without collinear ones."""
    pts = [np.asarray(c[:2], float) for c in list(coords)[:-1]]
    out = []
    for q in pts:
        if not out or np.hypot(*(q - out[-1])) >= tol:
            out.append(q)
    while len(out) > 1 and np.hypot(*(out[0] - out[-1])) < tol:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            ab, bc, ac = b - a, c - b, c - a
            if ab @ bc > 0 and abs(ac[0] * ab[1] - ac[1] * ab[0]) <= 1e-2 * tol * np.hypot(*ac):   # b on a-c
                out.pop(i)
                changed = True
                break
    return [(float(x), float(y)) for x, y in out]


def build(polys, ports, feed_len, gap_from_end, edge_cell, max_cell, growth_dist=None, structured_feeds=True, n_across=None, feed_cell=None,
          gap_width=None, gap_cell=None, gap_growth=None, vias=None, attach=True):
    metal = unary_union([shape(p) if not isinstance(p, (Polygon, MultiPolygon)) else p for p in polys])
    via_polys = [via_polygon(v) for v in (vias or [])]
    if via_polys:
        metal = metal.difference(unary_union(via_polys)).buffer(0)   # the barrel is the wall of a polygonal hole
    feeds, gaps = [], []
    for p in ports:
        d, t = port_frame(p, metal)
        r = np.array(p['ref']); w = p['width']
        a = r - t * w / 2; b = r + t * w / 2 + d * feed_len
        feeds.append(box(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])))
        g = r + d * (feed_len - gap_from_end)
        gaps.append((g - t * w / 2, g + t * w / 2))
        p['d'], p['t'] = d, t
    allm = unary_union([metal] + feeds).buffer(0)
    if structured_feeds:
        circ = metal.difference(unary_union(feeds)).buffer(0)
        geoms = (list(circ.geoms) if circ.geom_type == 'MultiPolygon' else [circ]) + feeds
    else:
        geoms = list(allm.geoms) if allm.geom_type == 'MultiPolygon' else [allm]

    # inside a program that already uses gmsh (Hertzon's solver process) the mesh gets its own model, and the
    # caller's model and gmsh itself stay as they were
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
        caller = None
    else:
        caller = gmsh.model.getCurrent()
        saved = {k: gmsh.option.getNumber(k) for k in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints',
                                                     'Mesh.MeshSizeFromCurvature', 'Mesh.Algorithm')}
    gmsh.model.add('hertzon_mom'); occ = gmsh.model.occ
    surfs = []
    for g in geoms:
        loops = []
        for ring in [g.exterior] + list(g.interiors):
            pts = clean_ring(ring.coords)
            if len(pts) < 3:
                continue
            pid = [occ.addPoint(x, y, 0) for x, y in pts]
            lid = [occ.addLine(pid[i], pid[(i + 1) % len(pid)]) for i in range(len(pid))]
            loops.append(occ.addCurveLoop(lid))
        surfs.append(occ.addPlaneSurface(loops))
    glines = []
    for a, b in gaps:
        pa = occ.addPoint(a[0], a[1], 0); pb = occ.addPoint(b[0], b[1], 0)
        glines.append(occ.addLine(pa, pb))
    occ.fragment([(2, s) for s in surfs], [(1, l) for l in glines])
    occ.removeAllDuplicates()
    occ.synchronize()
    if via_polys:
        # one segment per via-wall facet, so the facets are identical on every layer the via touches
        vb = unary_union([vp.exterior for vp in via_polys])
        for _, c in gmsh.model.getEntities(1):
            x, y, _ = occ.getCenterOfMass(1, c)
            if vb.distance(Point(x, y)) < 1e-9:
                gmsh.model.mesh.setTransfiniteCurve(c, 2)
    fsurf = []
    if structured_feeds:
        for dim, tag in gmsh.model.getEntities(2):
            cx, cy, _ = occ.getCenterOfMass(2, tag)
            if any(fb.buffer(-1e-9).contains(Point(cx, cy)) for fb in feeds):
                fsurf.append(tag)
        na = n_across or 3
        fc = feed_cell or max_cell
        for tag in fsurf:
            cs = gmsh.model.getBoundary([(2, tag)], oriented=False)
            for _, c in cs:
                c = abs(c); b = gmsh.model.getBoundingBox(1, c)
                L = max(b[3] - b[0], b[4] - b[1])
                # transverse edges (length = feed width) get na cells, longitudinal ones ~fc
                wmin = min(p['width'] for p in ports)
                n = na if abs(L - wmin) < 1e-9 or L < 1.5 * wmin else max(2, int(np.ceil(L / fc)))
                gmsh.model.mesh.setTransfiniteCurve(c, n + 1)
            gmsh.model.mesh.setTransfiniteSurface(tag)
    # boundary curves (edges of the copper) for the size field: all curves on surface boundaries
    bnd = gmsh.model.getBoundary(gmsh.model.getEntities(2), oriented=False, combined=True)
    fcurves = set(abs(c[1]) for c in gmsh.model.getBoundary([(2, t) for t in fsurf], oriented=False, combined=False)) if fsurf else set()
    bcurves = [abs(c[1]) for c in bnd if abs(c[1]) not in fcurves]
    fld = gmsh.model.mesh.field
    f1 = fld.add('Distance'); fld.setNumbers(f1, 'CurvesList', bcurves); fld.setNumber(f1, 'Sampling', 200)
    f2 = fld.add('Threshold'); fld.setNumber(f2, 'InField', f1)
    fld.setNumber(f2, 'SizeMin', edge_cell); fld.setNumber(f2, 'SizeMax', max_cell)
    fld.setNumber(f2, 'DistMin', 0.0); fld.setNumber(f2, 'DistMax', growth_dist or 4 * max_cell)
    bg = f2
    if gap_width and gap_cell:
        # narrow slots between conductors (width < gap_width): finer cells along the facing copper edges
        r = gap_width / 2
        slots = metal.buffer(r, join_style=2).buffer(-r, join_style=2).difference(metal).buffer(0)
        if not slots.is_empty:
            pts = []
            for g in (list(metal.geoms) if metal.geom_type == 'MultiPolygon' else [metal]):
                for ring in [g.exterior] + list(g.interiors):
                    L = ring.length; n = int(np.ceil(L / (gap_cell / 2)))
                    for s_ in np.linspace(0, L, n, endpoint=False):
                        p = ring.interpolate(s_)
                        if slots.distance(p) < 1e-7: pts.append((p.x, p.y))
            if pts:
                pid = [occ.addPoint(x, y, 0) for x, y in pts]; occ.synchronize()
                f3 = fld.add('Distance'); fld.setNumbers(f3, 'PointsList', pid)
                f4 = fld.add('Threshold'); fld.setNumber(f4, 'InField', f3)
                fld.setNumber(f4, 'SizeMin', gap_cell); fld.setNumber(f4, 'SizeMax', max_cell)
                fld.setNumber(f4, 'DistMin', gap_cell); fld.setNumber(f4, 'DistMax', gap_growth or 4 * max_cell)
                f5 = fld.add('Min'); fld.setNumbers(f5, 'FieldsList', [f2, f4]); bg = f5
    if via_polys:
        # cells along the via wall no larger than the wall facets
        pv = []
        for vp in via_polys:
            for x, y in list(vp.exterior.coords)[:-1]: pv.append(occ.addPoint(x, y, 0))
        occ.synchronize()
        side = min(vp.exterior.length / (len(vp.exterior.coords) - 1) for vp in via_polys)
        f6 = fld.add('Distance'); fld.setNumbers(f6, 'PointsList', pv)
        f7 = fld.add('Threshold'); fld.setNumber(f7, 'InField', f6)
        fld.setNumber(f7, 'SizeMin', side); fld.setNumber(f7, 'SizeMax', max_cell)
        fld.setNumber(f7, 'DistMin', side); fld.setNumber(f7, 'DistMax', 4 * edge_cell)
        f8 = fld.add('Min'); fld.setNumbers(f8, 'FieldsList', [bg, f7]); bg = f8
    fld.setAsBackgroundMesh(bg)
    gmsh.option.setNumber('Mesh.MeshSizeExtendFromBoundary', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromPoints', 0)
    gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 0)
    gmsh.option.setNumber('Mesh.Algorithm', 6)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    nodes = xyz.reshape(-1, 3)[:, :2]
    idx = {t: i for i, t in enumerate(tags)}
    tris = []
    for s in gmsh.model.getEntities(2):
        et, _, en = gmsh.model.mesh.getElements(2, s[1])
        for typ, conn in zip(et, en):
            if typ == 2: tris.append(np.vectorize(idx.get)(conn.reshape(-1, 3)))
    tris = np.vstack(tris)
    if own:
        gmsh.finalize()
    else:
        gmsh.model.remove()
        if caller:
            gmsh.model.setCurrent(caller)
        for k, v in saved.items():
            gmsh.option.setNumber(k, v)
    # drop unused nodes
    used = np.unique(tris); remap = -np.ones(len(nodes), int); remap[used] = np.arange(len(used))
    msh = Mesh(nodes[used], remap[tris], gaps, allm)
    if via_polys and attach: msh.attach_vias([(vp, 0, -1) for vp in via_polys])
    return msh


def merge(meshes):
    """One mesh from per-layer meshes (no shared nodes); lay[t] is the index of the layer mesh of triangle t."""
    nodes, tris, gaps, lay, off = [], [], [], [], 0
    for i, m in enumerate(meshes):
        nodes.append(m.nodes); tris.append(m.tris + off); gaps += list(m.gaps); lay.append(np.full(len(m.tris), i))
        off += len(m.nodes)
    out = Mesh(np.vstack(nodes), np.vstack(tris), gaps, unary_union([m.outline for m in meshes]))
    out.lay = np.concatenate(lay).astype(np.int64)
    return out


def via_polygon(v):
    """Regular n-gon with the same perimeter as the round barrel (keeps the wall inductance close)."""
    n = int(v.get('n', 8)); r = v['r'] * np.pi / n / np.sin(np.pi / n)
    a = np.arange(n) * 2 * np.pi / n + np.pi / n
    return Polygon(np.c_[v['x'] + r * np.cos(a), v['y'] + r * np.sin(a)])


class Mesh:
    def __init__(self, nodes, tris, gaps, outline):
        self.nodes, self.tris, self.gaps, self.outline = nodes, tris, gaps, outline
        P = nodes[tris]
        e1 = P[:, 1] - P[:, 0]; e2 = P[:, 2] - P[:, 0]
        cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        flip = cr < 0; tris[flip] = tris[flip][:, [0, 2, 1]]
        P = nodes[tris]
        self.area = 0.5 * np.abs(cr)
        self.cent = P.mean(1)
        self.diam = np.max([np.linalg.norm(P[:, i] - P[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
        # edges: edge opposite local vertex i = (i+1, i+2)
        ed = {}
        for t in range(len(tris)):
            for i in range(3):
                a, b = tris[t, (i + 1) % 3], tris[t, (i + 2) % 3]
                ed.setdefault((min(a, b), max(a, b)), []).append((t, i))
        E = [(k, v) for k, v in ed.items() if len(v) == 2]
        self.Ne = len(E)
        self.via_edges = np.zeros(0, int); self.via_of_edge = np.zeros(0, int)
        self.lay = np.zeros(len(tris), np.int64)
        self.edge_nodes = np.array([k for k, _ in E])
        self.tp = np.array([v[0][0] for _, v in E]); self.ip = np.array([v[0][1] for _, v in E])
        self.tm = np.array([v[1][0] for _, v in E]); self.im = np.array([v[1][1] for _, v in E])
        self.elen = np.linalg.norm(nodes[self.edge_nodes[:, 0]] - nodes[self.edge_nodes[:, 1]], axis=1)
        # per triangle: edge index and sign for each local vertex (-1 if boundary)
        self.tedge = -np.ones((len(tris), 3), int); self.tsign = np.zeros((len(tris), 3))
        self.tedge[self.tp, self.ip] = np.arange(self.Ne); self.tsign[self.tp, self.ip] = 1
        self.tedge[self.tm, self.im] = np.arange(self.Ne); self.tsign[self.tm, self.im] = -1
        # unit normal across edge from T+ to T-
        v = nodes[self.edge_nodes[:, 1]] - nodes[self.edge_nodes[:, 0]]
        n = np.stack([v[:, 1], -v[:, 0]], 1) / self.elen[:, None]
        s = np.sign(np.sum(n * (self.cent[self.tm] - self.cent[self.tp]), 1)); self.enorm = n * s[:, None]

    def attach_vias(self, vias, tol=1e-9):
        """One basis per via-wall facet. vias: list of (polygon, top layer, bottom layer or -1 for the ground plane).

        To ground: half-RWG on the copper triangle, flowing out through the hole edge and continuing as a uniform
        vertical strip current down to the ground plane. Between layers: half-RWG out of the upper copper, vertical
        strip, half-RWG back into the lower copper (a full RWG whose two halves sit on different layers).
        """
        def facets(vp, layer):
            out = {}
            for t in np.where(self.lay == layer)[0]:
                for i in range(3):
                    if self.tedge[t, i] >= 0: continue
                    a, b = self.tris[t, (i + 1) % 3], self.tris[t, (i + 2) % 3]
                    mid = 0.5 * (self.nodes[a] + self.nodes[b])
                    if vp.exterior.distance(Point(*mid)) < 1e-7 * vp.length + tol:
                        out[(round(mid[0] / 1e-9), round(mid[1] / 1e-9))] = (t, i, a, b)
            return out
        walls = []   # (t+, i+, a, b, t-, i-, via index)
        for k, (vp, top, bot) in enumerate(vias):
            ft = facets(vp, top)
            if not ft:
                raise ValueError(f'via {k} does not touch copper on its upper layer')
            if bot < 0:
                walls += [(t, i, a, b, -1, -1, k) for (t, i, a, b) in ft.values()]
                continue
            fb = facets(vp, bot)
            if set(ft) != set(fb):
                raise ValueError(f'via {k}: wall facets differ between its two layers (is there copper on both?)')
            walls += [(t, i, a, b, fb[key][0], fb[key][1], k) for key, (t, i, a, b) in ft.items()]
        n0 = self.Ne; nw = len(walls)
        self.Ne += nw
        self.edge_nodes = np.vstack([self.edge_nodes, np.array([[w[2], w[3]] for w in walls]).reshape(-1, 2)])
        L = np.linalg.norm(self.nodes[self.edge_nodes[n0:, 0]] - self.nodes[self.edge_nodes[n0:, 1]], axis=1)
        self.elen = np.concatenate([self.elen, L])
        self.tp = np.concatenate([self.tp, [w[0] for w in walls]]).astype(int)
        self.ip = np.concatenate([self.ip, [w[1] for w in walls]]).astype(int)
        self.tm = np.concatenate([self.tm, [w[4] for w in walls]]).astype(int)
        self.im = np.concatenate([self.im, [w[5] for w in walls]]).astype(int)
        self.enorm = np.vstack([self.enorm, np.zeros((nw, 2))])
        for k, w in enumerate(walls):
            self.tedge[w[0], w[1]] = n0 + k; self.tsign[w[0], w[1]] = 1.0
            if w[4] >= 0:
                self.tedge[w[4], w[5]] = n0 + k; self.tsign[w[4], w[5]] = -1.0
        self.via_edges = np.arange(n0, n0 + nw); self.via_of_edge = np.array([w[6] for w in walls], int)

    def gap_edges(self, k, tol=1e-9, layer=None):
        a, b = map(np.asarray, self.gaps[k]); u = (b - a) / np.linalg.norm(b - a)
        P = self.nodes[self.edge_nodes]
        def online(p):
            q = p - a; along = q @ u; perp = np.abs(q[:, 0] * u[1] - q[:, 1] * u[0])
            return (perp < tol + 1e-6 * np.linalg.norm(b - a)) & (along > -tol) & (along < np.linalg.norm(b - a) + tol)
        ok = online(P[:, 0]) & online(P[:, 1])
        if layer is not None:
            ok &= self.lay[self.tp] == layer
        return np.where(ok)[0]

    def current_density(self, coef, pts, layer=0):
        """J at points (M,2) on metal layer ``layer`` from RWG coefficients (Ne,) or (Ne,K); returns (M,2[,K])."""
        on = np.where(self.lay == layer)[0]
        P = self.nodes[self.tris[on]]
        out = np.zeros((len(pts), 2) + coef.shape[1:], complex)
        # locate triangles (vectorised barycentric)
        for j, r in enumerate(pts):
            d = P - r
            c0 = d[:, 1, 0] * d[:, 2, 1] - d[:, 1, 1] * d[:, 2, 0]
            c1 = d[:, 2, 0] * d[:, 0, 1] - d[:, 2, 1] * d[:, 0, 0]
            c2 = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
            ins = np.where((c0 >= -1e-18) & (c1 >= -1e-18) & (c2 >= -1e-18))[0]
            if len(ins) == 0: continue
            t = on[ins[0]]; Pt = self.nodes[self.tris[t]]
            for i in range(3):
                e = self.tedge[t, i]
                if e < 0: continue
                f = self.tsign[t, i] * self.elen[e] / (2 * self.area[t]) * (r - Pt[i])
                out[j] += f[:, None] * coef[e] if coef.ndim > 1 else f * coef[e]
        return out
