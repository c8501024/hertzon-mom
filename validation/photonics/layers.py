"""Substrate and air: leakage against a 2D mode solver (femwell, absorber in the substrate) and bends against 3D FEM (Hertzon).

Strip of 500 x 220 nm, silicon 3.4777, glass 1.444, 1550 nm. Run: python validation/photonics/layers.py"""
import numpy as np
from components import bend

from hertzon_mom.photonics import Layer, PhotonicModel, guide_modes

SI, GLASS, AIR = 3.4777, 1.444, 1.0

if __name__ == "__main__":
    for name, gap, z, clad, below, ref in (
            ("in glass", 0.5, (-0.11, 0.11), GLASS, [(-0.61, SI)], "2.4472, 28.5"),
            ("on glass, in air", 0.5, (0, 0.22), AIR, [(0, GLASS), (-0.5, SI)], "2.3864, 38.5"),
            ("on glass, in air", 1.0, (0, 0.22), AIR, [(0, GLASS), (-1.0, SI)], "2.3864, 0.013")):
        m, = guide_modes([[(0, 0.5)]], [z], SI, clad, 1.55, below=below)
        print(f"Strip {name}, {gap} um above silicon: index {m.beta.real * 1.55 / 2 / np.pi:.4f}, leakage {-8.686e4 * m.beta.imag:.3g} dB/cm "
              f"(femwell {ref})")
    for name, z, clad, below, ref in (("in glass, 0.5 um above silicon", (-0.11, 0.11), GLASS, [(-0.61, SI)], "0.455"),
                                      ("on glass, in air", (0, 0.22), AIR, [(0, GLASS)], "0.160")):
        shape, ports = bend(1.0)
        r = PhotonicModel([Layer(shape, *z, SI)], ports, clad, below=below).solve(1.55)
        print(f"Bend of 1 um {name}: {-20 * np.log10(abs(r.S[1, 0])):.3f} dB (FEM {ref} dB)")
