"""Draws docs/img/photonic_ring.png from photonic_ring.csv of examples/photonic_ring.py 5 and single FEM wavelengths.

Run: python validation/photonics/plot_ring.py photonic_ring.csv"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 3D FEM, half model, 136,000 tetrahedra: wavelength in nm, through, drop
FEM = np.array([(1535.0, 0.997, 0.002), (1544.1, 0.789, 0.201), (1544.7, 0.008, 0.943), (1545.3, 0.812, 0.178), (1562.7, 0.004, 0.941)])
lam, through, drop = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1).T
INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), width_ratios=(2.2, 1), sharey=True, facecolor="#fcfcfb")
for ax, (a, b), title in zip(axes, ((1500, 1600), (1542, 1548)), ("Whole sweep, 2001 wavelengths", "One resonance")):
    ax.set_facecolor("#fcfcfb")
    for y, k, color, name in ((through, 1, "#2a78d6", "Through"), (drop, 2, "#eb6834", "Drop")):
        ax.plot(lam * 1e3, y, color=color, lw=1.6, label=f"{name}, MoM")
        ax.plot(FEM[:, 0], FEM[:, k], "o", ms=7, color=color, mec="#fcfcfb", mew=1.5, label=f"{name}, 3D FEM", zorder=3)
    ax.set(xlim=(a, b), ylim=(-0.02, 1.04), xlabel="Wavelength in nm")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("Part of the power")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(Path(__file__).resolve().parents[2] / "docs/img/photonic_ring.png", dpi=170)
