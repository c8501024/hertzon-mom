"""Field of a ring resonator at a resonance, in the middle of the silicon.

Run: python examples/photonic_fields.py      (20 s; writes photonic_fields.png)"""
import matplotlib.pyplot as plt
import numpy as np
from photonic_ring import ring

from hertzon_mom.photonics import Layer, PhotonicModel, silica, silicon

shape, ports = ring(2.5)
model = PhotonicModel([Layer(shape, -0.11, 0.11, silicon)], ports, silica)
result = model.solve(1.54665, currents=True)
f = model.fields(result, z=0.0)                       # 1 W into port 1, at the lower left

fig, axes = plt.subplots(1, 2, figsize=(9, 5.2), sharey=True, constrained_layout=True)
for ax, value, name, colours in ((axes[0], np.linalg.norm(f.E, axis=2) / 1e6, "|E| (V/µm)", "inferno"),
                                 (axes[1], f.H[..., 2].real / 1e6, "Hz at one instant (A/µm)", "RdBu_r")):
    top = np.percentile(np.abs(value), 99.8)
    im = ax.pcolormesh(f.x, f.y, value.T, cmap=colours, vmin=-top if colours != "inferno" else 0, vmax=top, rasterized=True)
    ax.set(aspect="equal", ylim=(-3.6, 3.6), xlabel="x (µm)")
    fig.colorbar(im, ax=ax, label=name, shrink=0.8)
axes[0].set_ylabel("y (µm)")
fig.savefig("photonic_fields.png", dpi=150)
