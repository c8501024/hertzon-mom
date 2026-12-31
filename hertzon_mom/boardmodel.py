"""Planar circuits and antennas on a board of finite size, with one or more layers: from a geometry dictionary to
S-parameters, power balance, currents and far field.

    model = BoardModel(geo, eps_r=4.4, tand=0.02, sigma=5.8e7, fmax=2.7e9)
    result = model.sweep(np.linspace(2.2e9, 2.7e9, 201))
    result.s, result.balance['radiated'], result.far_field(100, theta, phi)
"""
import json
import time

import numpy as np

from .board import C0, ETA0, Board, blas, far_fields, nodes
from .boardcoarse import Coarse
from .boardmesh import LEVELS, Layout, layered
from .solver import _free_memory

REACH = 1.7                                      # half of the phase (rad) across the board that one band may change by
START = 3.0                                      # and the phase that the band from zero on reaches
LOW = 2 / 3                                      # a sweep that starts above this part of it does without this band
UNSURE = 5e-3                                    # estimated error of S from which on the log says so


class BoardModel:
    """Metal on the layers of a dielectric board that ends at its outline, as does the ground.

    geo of a board with one layer: 'h' thickness of the board (m), 'board' its outline, 'polys' the metal on top, 'ground'
    the metal on the bottom (polygons, GeoJSON or shapely, m), 'vias' [{'x', 'y', 'r', 'n': corners, 8}] between the two
    faces, and 'ports':

    - from the ground on the bottom up to the end of a line on top: {'name', 'ref': middle of the end of the line,
      'width', 'dir': [dx, dy] outwards, or 'axis' 'X' or 'Y' where the line ends at the outer edge of the metal}. The
      port may also lie across a line that goes on.
    - across a gap in the metal of one face: {'name', 'ref': middle of the edge on the reference side, 'width',
      'dir': [dx, dy] from there to the driven metal, 'gap': length of the gap, 'layer': 'top' or 'bottom'}

    geo of a board with several layers: 'layers' [{'h', 'er', 'tand'}] from the bottom up, 'board', 'metal' {interface:
    polygons}, with the interfaces numbered from 0, the underside, to the number of layers, the top. Grounds and planes are
    metal like any other, on any interface. 'vias' have the ends 'from' and 'to', interfaces (default: the whole board), and
    connect with all metal in between that they touch. Ports from a ground to a line: 'from' the interface of the ground,
    'to' that of the line (default 0 and the top), 'invert': true turns the voltage of the port around. Ports across a gap:
    'layer' is an interface.

    Ports are lumped: they are referred to the impedance given to sweep. sigma: conductivity of the metal (S/m), None:
    ideal; thickness: its thickness (m), for the loss only. fmax: highest frequency of interest, for the mesh, by default
    the highest one of the first sweep. mesh_level: 'fast', 'accurate' (40 % finer) or 'coarse', for what a board with all
    the copper of a real layout radiates and for its inductances (see boardcoarse; layout.notes says what it left out).
    """

    def __init__(self, geo, eps_r=None, tand=0.0, sigma=None, fmax=None, mesh_level='fast', thickness=35e-6):
        if isinstance(geo, str):
            with open(geo) as fh:
                geo = json.load(fh)
        for k in ('layers', 'metal', 'board', 'ports') if 'layers' in geo else ('h', 'board', 'polys', 'ports'):
            if k not in geo:
                raise ValueError("the geometry of a board needs '%s'" % k)
        if mesh_level not in LEVELS:
            raise ValueError("mesh_level must be 'fast', 'accurate' or 'coarse'")
        self.geo, self.level, self.fmax = layered(geo, eps_r, tand), mesh_level, fmax
        self.copper = (sigma, thickness) if sigma else None
        self.layout = None
        if fmax:
            self.mesh()

    def mesh(self):
        t, free = time.time(), _free_memory()
        if self.level == 'coarse':
            self.layout = o = Coarse(self.geo, self.fmax, room=np.sqrt(0.9 * free / 34) if free else np.inf)
        else:
            self.layout = o = Layout(self.geo, self.fmax, self.level)
        self.names = o.names
        self.gaps = [(o.sheets[k], np.flatnonzero(_inside(rect, o.sheets[k].c)), d, g) for k, rect, d, g in o.gaps]
        kinds = np.array([k == 'gap' for k, _ in o.order])
        self.order = np.array([i if k == 'wall' else i + (~kinds).sum() for k, i in o.order])
        self.t_mesh = time.time() - t

    def bands(self, f):
        """Frequency bands [(lo, hi)] with all frequencies f, each narrow enough for one Board. Low frequencies are in one
        that starts at zero: in the others, which are faster, currents in closed loops drown in the rounding errors of single
        precision there. On thin layers these reach further up."""
        x0, y0, x1, y1 = self.layout.board.bounds
        out, f, a, b = [], np.unique(f), np.hypot(x1 - x0, y1 - y0), max(x1 - x0, y1 - y0)
        top = START * C0 / (2 * np.pi * (a + 2 ** 1.5 * 0.6 * b))
        if f[0] < (1 if self.layout.far else LOW) * top:
            out, f = [(0.0, top)], f[f > top]
        while len(f):
            lo = f[0]
            size = a + 2 ** 1.5 * min(0.19 * C0 / lo, 0.6 * b)
            width = max(2 * REACH * C0 / (2 * np.pi * size), 0.04 * lo)
            n = max(1, int(np.ceil((f[f < lo + 4 * width].max() - lo) / width - 1e-9)))  # bands of equal width at the end
            hi = f[f <= lo + min(width, (f[f < lo + 4 * width].max() - lo) / n) * (1 + 1e-9)].max()
            f = f[f > hi]
            mid, half = (lo + hi) / 2, max((hi - lo) / 2, 0.02 * lo)
            out.append((mid - half, mid + half))
        return out

    def sweep(self, freqs, z0=50.0, power=True, tol=None, log=None, warn=None):
        """Solves at the frequencies (Hz). z0: reference impedance, one or one per port. power=False: S only, which is
        faster. tol: error of S allowed in the solution, by default 2e-4, with power 1e-6 (1e-5 at low frequencies). log is
        called with lines about the progress, warn (by default log) with those about results that may be wrong. Returns a
        BoardSweep."""
        warn = warn or log
        f = np.atleast_1d(np.asarray(freqs, float))
        if self.layout is None:
            self.fmax = f.max()
            self.mesh()
        if f.max() > self.fmax * 1.1:
            raise ValueError('the mesh was made for frequencies up to %.4g GHz: give fmax' % (self.fmax / 1e9))
        o, P = self.layout, len(self.names)
        z0 = np.broadcast_to(np.asarray(z0, float), P)
        inside = np.argsort(self.order)          # ports of the Board: walls first, then gaps
        out = BoardSweep(self, f, z0)
        with blas(1):
            for lo, hi in self.bands(f):
                t = time.time()
                k = np.flatnonzero((f >= lo * (1 - 1e-12)) & (f <= hi * (1 + 1e-12)) & (out.band < 0))
                if not len(k):
                    continue
                ring = o.ring(lo, hi)
                own = list(o.sheets.values())
                N, metal = o.unknowns(ring), o.unknowns()
                need = 26.0 * N * N + 3e8        # half of the matrix at four frequencies and its factor, the program itself
                need += 16.0 * N * (6 * P + 5 * 2 * max(80, 10 * P))  # and the reduced basis, see Board.sweep
                if self.copper:                  # and the loss of the currents that face each other
                    need += sum(8.0 * len(p.spots[1]) * (metal - p.T.shape[1]) for p in own)
                free = _free_memory()
                if free and need > 0.9 * free:
                    raise MemoryError('%d unknowns need %.1f GB of memory' % (N, need * 1e-9))
                board = Board(self.geo['h'], self.geo['er'], o.sheets, ring, nodes(lo, hi) if lo else hi, o.walls, o.vias,
                              self.gaps, self.copper, o.bare, o.far, o.skin)
                fine = tol or (2e-4 if not power else 1e-6 if lo else 1e-5)
                out.s[k] = board.sweep(f[k], z0[inside], fine)[:, self.order][:, :, self.order]
                if power:
                    for name, x in board.balance().items():
                        out.balance.setdefault(name, np.zeros((len(f), P)))[k] = x[:, self.order]
                board.drop()
                out.band[k], out.at[k], out.error[k] = len(out.boards), np.arange(len(k)), board.error
                out.boards.append(board)
                out.unknowns = max(out.unknowns, N)
                if log:
                    log('%.4g to %.4g GHz: %d unknowns, %d solutions, %.2f s' % (lo / 1e9, hi / 1e9, N, board.steps,
                                                                                 time.time() - t))
                if warn and (bad := board.error > UNSURE).any():
                    warn('%.4g to %.4g GHz: S may be off by %.1g, %s' % (
                        f[k][bad].min() / 1e9, f[k][bad].max() / 1e9, board.error.max(), 'the solution has not converged'
                        if board.left.max() > UNSURE else 'single precision is too coarse for it'))
        return out


def _inside(rect, c):
    x0, y0, x1, y1 = rect.bounds
    if abs(rect.area - (x1 - x0) * (y1 - y0)) < 1e-6 * rect.area:
        return (abs(c - [(x0 + x1) / 2, (y0 + y1) / 2]) < [(x1 - x0) / 2, (y1 - y0) / 2]).all(1)
    from shapely import contains_xy
    return contains_xy(rect, c[:, 0], c[:, 1])


class BoardSweep:
    """Results of BoardModel.sweep.

    f: frequencies (Hz), s: S-parameters (f, port, driven port), names: the ports, balance: where the power goes that a
    matched source offers to a port while the other ports are matched, parts of 1, each (f, port): 'radiated' (the total
    efficiency), 'copper', 'substrate', 'reflected', 'ports' (into the other ports). error (f): estimated error of S from
    the iteration and from the matrix in single precision, not that of the mesh."""

    def __init__(self, model, f, z0):
        self.model, self.f, self.z0, self.names = model, f, z0, model.names
        self.s = np.zeros((len(f), len(z0), len(z0)), complex)
        self.balance, self.boards, self.unknowns = {}, [], 0
        self.band, self.at, self.error = np.full(len(f), -1), np.zeros(len(f), int), np.zeros(len(f))

    def _board(self, k):
        return self.boards[self.band[k]], self.at[k]

    def currents(self, k, port=0, sheet='top', power=1.0):
        """Current density on one sheet of metal ('top', 'bottom' or the number of an interface) at frequency number k with
        `power` watts offered to a port, the others matched: nodes (m), tris, area (m^2), J (tris, 2) in A/m at the
        centroids and ComplexMag_J, as currents.surface_currents gives them (plot_currents and write_vtk draw them)."""
        board, i = self._board(k)
        p = board.sheets[board.level[{'top': -1, 'bottom': 0}.get(sheet, sheet)]]
        x, y, _ = p.currents(board.solution([i])[0, self.model.order[port]][:, None])
        J = np.concatenate([x, y], 1) / p.area[:, None] * power ** 0.5
        mag = np.sqrt((abs(J) ** 2).sum(1))
        sums = [np.bincount(p.t.ravel(), np.repeat(w, 3), len(p.v)) for w in (mag * p.area, p.area)]
        return dict(nodes=p.v, tris=p.t, area=p.area, J=J, ComplexMag_J=mag,
                    node_ComplexMag_J=sums[0] / np.maximum(sums[1], 1e-30), f=self.f[k], port=port)

    def sources(self, k=None, ports=slice(None)):
        """What radiates at the frequencies number k (increasing, all by default) for 1 W offered to each port, for
        board.far_fields: a few arrays per band, so a program can store them and evaluate any pattern later."""
        k = np.arange(len(self.f)) if k is None else np.atleast_1d(k)
        if (np.diff(self.band[k]) < 0).any():
            raise ValueError('the frequencies must increase')
        return [self.boards[b].sources(self.at[k[self.band[k] == b]], self.model.order[ports])
                for b in np.unique(self.band[k])]

    def far_field(self, k, theta, phi, port=0):
        """E_theta and E_phi (V) times r exp(j k0 r) in the directions theta (0 to pi, also below the board), phi (rad)
        at frequency number k for 1 W offered to a port. For many frequencies: board.far_fields(result.sources(), ...)."""
        th, ph = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        return tuple(E.reshape(th.shape) for E in far_fields(self.sources(k, [port]), th.ravel(), ph.ravel()))

    def magnetic_field(self, k, points, port=0):
        """H (n, 3) in A/m at the points (n, 3) in m around the board at frequency number k for 1 W offered to a port, z from
        the lower face of the board. For several ports or waves at all of them: boardnear.magnetic_field(result.sources(), ...)."""
        from .boardnear import magnetic_field
        return magnetic_field(self.sources(k, [port]), self.f[k], points)[..., 0]

    def antenna_parameters(self, k, port=0, ntheta=91, nphi=73):
        """Pattern over the whole sphere and the usual figures at frequency number k, names as in
        farfield.antenna_parameters."""
        th, ph = np.linspace(0, np.pi, ntheta), np.linspace(0, 2 * np.pi, nphi)
        Et, Ep = self.far_field(k, *np.meshgrid(th, ph, indexing='ij'), port)
        U = (abs(Et) ** 2 + abs(Ep) ** 2) / (2 * ETA0)
        rad = np.trapezoid(np.trapezoid(U, ph, axis=1) * np.sin(th), th)
        other = np.arange(len(self.names)) != port
        acc = 1 - abs(self.s[k, port, port]) ** 2
        i = np.unravel_index(U.argmax(), U.shape)
        db = lambda x: 10 * np.log10(np.maximum(x, 1e-30))
        return dict(f=self.f[k], theta=th, phi=ph, E_theta=Et, E_phi=Ep, directivity_dBi=db(4 * np.pi * U / rad),
                    gain_dBi=db(4 * np.pi * U / acc), max_directivity_dBi=float(db(4 * np.pi * U.max() / rad)),
                    max_gain_dBi=float(db(4 * np.pi * U.max() / acc)),
                    max_realized_gain_dBi=float(db(4 * np.pi * U.max())), radiation_efficiency=float(rad / acc),
                    total_efficiency=float(rad), P_accepted=float(acc), P_radiated=float(rad),
                    P_ports=float((abs(self.s[k, other, port]) ** 2).sum()),
                    max_direction_deg=(float(np.degrees(th[i[0]])), float(np.degrees(ph[i[1]]))))
