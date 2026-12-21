"""Two-layer validation cases (shared geometry for MoM and FEM). Lengths in metres.
Stack: ground, 0.508 mm (er 3.66), inner metal, 0.508 mm (er 3.66), top metal, air.
A: top through line, inner half-wave resonator crossing under it at right angles (cross-layer Green's functions).
B: top through line, via to an inner open stub (layer-to-layer via)."""
import numpy as np
from shapely.geometry import box, Point
H1, H2, ER, TD = 0.508e-3, 0.508e-3, 3.66, 0.0037
L, W = 40e-3, 2.2e-3
WR, LR, OFF = 1.0e-3, 14e-3, 2.0e-3      # resonator width, length, y offset of its centre
RP, RV, LS = 0.6e-3, 0.2e-3, 10e-3        # pad radius, via radius, inner stub length
NV = 8


def geometry(case):
    line = box(0, -W / 2, L, W / 2)
    if case == 'A':
        top = [line]; inner = [box(L / 2 - WR / 2, OFF - LR / 2, L / 2 + WR / 2, OFF + LR / 2)]; vias = []
    else:
        pad = Point(L / 2, 0).buffer(RP, 16)
        top = [line.union(pad)]; inner = [pad.union(box(L / 2 - WR / 2, -LS, L / 2 + WR / 2, 0))]
        vias = [(L / 2, 0)]
    return top, inner, vias
