"""Ring resonator between two silicon waveguides: the spectrum from 1500 to 1600 nm, with every resonance.

Run: python examples/photonic_ring.py [radius in um]      (2.5 um: 2 minutes and 4 GB on 4 cores)
"""
import sys
import time

import numpy as np
from shapely.geometry import Point, box
from shapely.ops import unary_union

from hertzon_mom.photonics import Layer, PhotonicModel, Port, silica, silicon


def ring(radius, width=0.45, gap=0.1, side=0.9):
    """Cores and ports: 1 in, 2 through at the left guide, 3 and 4 (drop) at the right one. Lengths in um."""
    x, y = radius + width + gap, radius + width / 2 + side
    disc = Point(0, 0).buffer(radius + width / 2, 128).difference(Point(0, 0).buffer(radius - width / 2, 128))
    guides = [box(s * x - width / 2, -y, s * x + width / 2, y) for s in (-1, 1)]
    ports = [Port(-x, -y, "-y", width=0.8), Port(-x, y, "+y", width=0.8), Port(x, y, "+y", width=0.8), Port(x, -y, "-y", width=0.8)]
    return unary_union([disc, *guides]), ports


if __name__ == "__main__":
    start = time.time()
    shape, ports = ring(float(sys.argv[1]) if len(sys.argv) > 1 else 2.5)
    model = PhotonicModel([Layer(shape, -0.11, 0.11, silicon)], ports, silica)
    wavelengths = np.linspace(1.5, 1.6, 2001)
    S, neff, info = model.sweep(wavelengths, log=print)
    drop, through = abs(S[:, 3, 0]) ** 2, abs(S[:, 1, 0]) ** 2
    for i in range(1, len(drop) - 1):
        if drop[i] > max(drop[i - 1], drop[i + 1]):
            print(f"resonance at {wavelengths[i] * 1e3:.2f} nm: drop {drop[i]:.3f}, through {through[i]:.3f}")
    print(f"{model.unknowns} unknowns, {time.time() - start:.0f} s")
    np.savetxt("photonic_ring.csv", np.stack([wavelengths, through, drop], 1), delimiter=",",
               header="wavelength_um,through,drop", comments="")
