"""Ribs on a slab and silicon nitride against femwell (index) and 3D FEM (Hertzon), 1550 nm.

Run: python validation/photonics/ribs_nitride.py      (3 minutes)"""
import numpy as np
from components import bend
from passive import sbend
from shapely.geometry import box
from shapely.ops import unary_union

from hertzon_mom.photonics import Layer, PhotonicModel, Port, guide_modes

SI, NITRIDE, GLASS = 3.4777, 1.9963, 1.444
SLAB = [(0.09, SI), (0, GLASS)]


def splitter():
    """1 x 2 MMI of 3.2 x 7 um, whose outputs move apart to +-2 um over 12 um."""
    x = 7.8
    parts = [box(0, -.5, .8, .5), box(.8, -1.6, x, 1.6)]
    for v in (-1, 1):
        parts += [sbend(x, x + 12, v * .85, v * 2, 1.0), box(x + 12, v * 2 - .5, x + 12.4, v * 2 + .5)]
    return unary_union(parts), [Port(0, 0, "-x", 1.4), Port(x + 12.4, -2, "+x", 1.4), Port(x + 12.4, 2, "+x", 1.4)]


def show(name, shape, ports, z, index, ref, **layers):
    r = PhotonicModel([Layer(shape, *z, index)], ports, GLASS, **layers).solve(1.55)
    print(f"{name}: {' / '.join(f'{v:.2f}' for v in 20 * np.log10(abs(r.S[1:, 0])))} dB (FEM {ref})", flush=True)


if __name__ == "__main__":
    m, = guide_modes([[(0, .5)]], [(.09, .22)], SI, GLASS, 1.55, below=SLAB)
    print(f"Rib: index {m.beta.real * 1.55 / 2 / np.pi:.4f} (femwell 2.5693)")
    for radius, ref in ((1.0, "-7.87 to -7.94"), (2.0, "-2.97")):
        show(f"Rib, bend of {radius} um", *bend(radius), (.09, .22), SI, ref, below=SLAB)
    shape, _ = bend(4.0, w=1.0)
    show("Nitride, bend of 4 um", shape, [Port(0, 0, "-y", 1.4), Port(4.4, 4.4, "+x", 1.4)], (-.2, .2), NITRIDE, "-5.05")
    show("Nitride, splitter", *splitter(), (-.2, .2), NITRIDE, "-3.43 / -3.45")
