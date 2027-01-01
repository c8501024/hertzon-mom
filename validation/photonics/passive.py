"""Taper, MMI, Y splitter and gratings against 3D FEM (Hertzon): silicon (3.4777), 220 nm high, in silica (1.444).

Run: python validation/photonics/passive.py"""
import time

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from hertzon_mom.photonics import Layer, PhotonicModel, Port


def outline(xs, ws):
    xs, ws = np.asarray(xs), np.asarray(ws)
    return Polygon(np.concatenate([np.stack([xs, ws / 2], 1), np.stack([xs, -ws / 2], 1)[::-1]]))


def sbend(x0, x1, y0, y1, w, n=40):
    """Guide with the centre line y0 + (y1-y0)(1-cos)/2, w measured across the guide."""
    t = np.linspace(0, 1, n + 1)
    c = np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * (1 - np.cos(np.pi * t)) / 2], 1)
    s = (y1 - y0) / (x1 - x0) * np.pi / 2 * np.sin(np.pi * t)
    nrm = np.stack([-s, np.ones_like(s)], 1) / np.hypot(1, s)[:, None]
    return Polygon(np.concatenate([c + nrm * w / 2, (c - nrm * w / 2)[::-1]]))


def taper():
    """500 nm to 1000 nm over 2 um: ports in, out (two modes)."""
    return unary_union([box(0, -.25, .4001, .25), outline([.4, 2.4], [.5, 1.0]), box(2.3999, -.5, 2.8, .5)]), [(0, 0, "-x", .5, 1), (2.8, 0, "+x", 1.0, 1)]


def mmi():
    """1 x 2 MMI: body of 1.5 um, outputs 0.4 um off the axis."""
    L, W, o = 2.0, 1.5, .4
    s = unary_union([box(0, -.25, .5, .25), box(.5, -W / 2, .5 + L, W / 2), *(box(.5 + L, y - .25, 1.0 + L, y + .25) for y in (-o, o))])
    return s, [(0, 0, "-x", .5, 1), (1.0 + L, -o, "+x", .5, 1), (1.0 + L, o, "+x", .5, 1)]


def splitter():
    """Y junction after Zhang et al. 2013: 13 widths over 2 um, then two bent arms of 500 nm."""
    w = [.5, .5, .6, .7, .9, 1.26, 1.4, 1.4, 1.4, 1.4, 1.31, 1.2, 1.2]
    x = np.linspace(.4, 2.4, 13)
    arms = [sbend(2.4, 4.4, s * .35, s * .75, .5) for s in (-1, 1)]
    return unary_union([box(0, -.25, .4001, .25), outline(x, w), *arms, *(box(2.3, s * .35 - .25, 2.4001, s * .35 + .25) for s in (-1, 1)),
                        *(box(4.3999, s * .75 - .25, 4.7, s * .75 + .25) for s in (-1, 1))]), [(0, 0, "-x", .5, 1), (4.7, -.75, "+x", .5, 1), (4.7, .75, "+x", .5, 1)]


def grating():
    """Bragg grating: 12 periods of 320 nm, widths 400 and 600 nm."""
    a, n = .32, 12
    s = [box(0, -.25, .4, .25)]
    for i in range(n):
        s += [box(.4 + i * a, -.3, .4 + i * a + a / 2, .3), box(.4 + i * a + a / 2, -.2, .4 + (i + 1) * a, .2)]
    e = .4 + n * a
    return unary_union([*s, box(e, -.25, e + .4, .25)]), [(0, 0, "-x", .5, 1), (e + .4, 0, "+x", .5, 1)]


def bragg():
    """Bragg grating: 20 periods of 320 nm, widths 500 and 400 nm."""
    a, n, d = .32, 20, .5
    e = d + n * a
    return unary_union([box(0, -.25, d, .25), *(box(d + i * a, -.25, d + i * a + a / 2, .25) for i in range(n)), box(d, -.2, e, .2),
                        box(e, -.25, e + d, .25)]), [(0, 0, "-x", .5, 1), (e + d, 0, "+x", .5, 1)]


if __name__ == "__main__":
    # the FEM with edges of 65 nm in the core (taper: 90 nm)
    for part, lam, ref in ((taper, 1.55, "0.001 0.999"), (mmi, 1.55, "0.069 0.679 0.679"), (splitter, 1.55, "0.038 0.698 0.698"),
                           (grating, 1.55, "0.089 0.989 (90 nm)"), (bragg, 1.51, "0.403 0.910")):
        start = time.time()
        shape, ports = part()
        model = PhotonicModel([Layer(shape, -0.11, 0.11, 3.4777)], [Port(x, y, o, w + 0.2, n) for x, y, o, w, n in ports], 1.444)
        r = model.solve(lam)
        print(f"{part.__name__}: |S| {' '.join(f'{v:.3f}' for v in abs(r.S[:, 0]))}, FEM {ref}, {time.time() - start:.0f} s")
