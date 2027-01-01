"""Bends and a directional coupler against 3D FEM (Hertzon) and FDTD (MEEP): silicon, 220 nm high, in silica, 1550 nm.

Run: python validation/photonics/components.py"""
import time

import numpy as np
from shapely.affinity import scale
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from hertzon_mom.photonics import Layer, PhotonicModel, Port, silica, silicon


def band(path, normal, w):
    return Polygon(np.concatenate([path + normal * w / 2, (path - normal * w / 2)[::-1]]))


def bend(radius, w=0.5, s=0.4):
    a = np.linspace(np.pi, np.pi / 2, 200)
    e = np.stack([np.cos(a), np.sin(a)], 1)
    parts = [box(-w / 2, 0, w / 2, s + 1e-6), band(radius * e + [radius, s], e, w),
             box(radius - 1e-6, s + radius - w / 2, radius + s, s + radius + w / 2)]
    return unary_union(parts), [Port(0, 0, "-y", 0.8), Port(radius + s, s + radius, "+x", 0.8)]


def coupler(length, w=0.45, gap=0.1, radius=3.0, angle=24.0, s=0.2):
    """Ports: 1 in, 2 through, 3 cross, 4 isolated."""
    t = np.linspace(0, np.radians(angle), 80)
    x0 = (gap + w) / 2
    x1, y1 = x0 + 2 * radius * (1 - np.cos(t[-1])), length / 2 + 2 * radius * np.sin(t[-1])
    first = np.stack([x0 + radius * (1 - np.cos(t)), length / 2 + radius * np.sin(t)], 1)
    path = np.concatenate([first, ([x0 + x1, length / 2 + y1] - first)[::-1][1:]])
    n = np.stack([np.cos(t), -np.sin(t)], 1)
    arm = band(path, np.concatenate([n, n[::-1][1:]]), w)
    ends = [box(x1 - w / 2, y1 - 1e-6, x1 + w / 2, y1 + s), box(x1 - w / 2, -y1 - s, x1 + w / 2, -y1 + 1e-6)]
    right = unary_union([arm, scale(arm, 1, -1, origin=(0, 0)), box(x0 - w / 2, -length / 2 - 1e-6, x0 + w / 2, length / 2 + 1e-6), *ends])
    y = y1 + s
    return unary_union([right, scale(right, -1, 1, origin=(0, 0))]), [
        Port(-x1, -y, "-y", 0.8), Port(-x1, y, "+y", 0.8), Port(x1, y, "+y", 0.8), Port(x1, -y, "-y", 0.8)]


if __name__ == "__main__":
    for name, (shape, ports), ref in (("Bend, 1 um", bend(1.0), "FEM -0.45, FDTD -0.42"), ("Bend, 2 um", bend(2.0), "FEM -0.074, FDTD -0.067"),
                                      ("Coupler, 3 um", coupler(3.0), "FEM -2.77 / -3.62, FDTD -2.65 / -3.70")):
        start = time.time()
        model = PhotonicModel([Layer(shape, -0.11, 0.11, silicon)], ports, silica)
        r = model.solve(1.55)
        out = " / ".join(f"{20 * np.log10(abs(v)):.3f}" for v in r.S[1:3, 0])
        print(f"{name}: {out} dB ({ref}), {model.unknowns} unknowns, {time.time() - start:.0f} s")
