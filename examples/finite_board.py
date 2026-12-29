"""Two antennas on small boards, BoardModel against 3D FEM: an inset-fed patch on 40 x 40 mm and an inverted-F antenna
1 mm from the edge of the board, both in copper. For the patch also the usual model with infinite ground and substrate. The
references are 3D FEM solutions on very fine meshes (107,734 and 126,337 tetrahedra); the inverted-F antenna is that of
Hertzon's example PlanarInvertedF_2G4.

    python examples/finite_board.py [picture.png]
"""
import os
import sys
import time

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from hertzon_mom import BoardModel, Model, rb_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
ER, TAND, H, SIGMA = 4.4, 0.02, 1.6e-3, 5.8e7


def patch(size=40e-3, W=37.3e-3, L=28.5e-3, line=3e-3, inset=8e-3, gap=1e-3):
    y = (size - L) / 2
    metal = unary_union([box(-W / 2, y, W / 2, y + L).difference(box(-line / 2 - gap, y, line / 2 + gap, y + inset)),
                         box(-line / 2, 0, line / 2, y + inset)])
    board = box(-size / 2, 0, size / 2, size)
    return dict(h=H, board=board, polys=[metal], ground=[board],
                ports=[dict(name='1', ref=[0, 0], axis='Y', width=line)])


def inverted_f(length=20.5e-3, spacing=2.8e-3, height=4e-3, width=0.8e-3, gap=0.5e-3, B=30e-3, G=40e-3, edge=1e-3):
    x0 = B - length - edge                       # shorting strip, feed at x1, arm on top; ground on the same face
    x1 = x0 + spacing
    metal = [box(0, 0, B, G), box(x0, G, x0 + width, G + height), box(x0, G + height - width, x0 + length, G + height),
             box(x1, G + gap, x1 + width, G + height - width)]
    return dict(h=H, board=box(0, 0, B, G + height + edge), polys=metal,
                ports=[dict(name='1', ref=[x1 + width / 2, G], dir=[0, 1], width=width, gap=gap)])


def main(png=None):
    curves = []
    for name, geo, band in (('patch', patch(), (2.2e9, 2.7e9)), ('inverted_f', inverted_f(), (2.0e9, 3.0e9))):
        f = np.linspace(*band, 201)
        ref = np.loadtxt(os.path.join(HERE, 'reference', 'board_%s_fem.csv' % name), delimiter=',')
        fem = np.interp(f, ref[:, 0], ref[:, 1]) + 1j * np.interp(f, ref[:, 0], ref[:, 2])
        BoardModel(geo, ER, TAND).sweep(f[:1])   # numba compiles once per machine
        t = time.perf_counter()
        r = BoardModel(geo, ER, TAND, SIGMA).sweep(f)
        t = time.perf_counter() - t
        s, k = r.s[:, 0, 0], abs(r.s[:, 0, 0]).argmin()
        a = r.antenna_parameters(k)
        print('%-10s %5d unknowns, %.2f s: |S11| lowest at %.3f GHz (FEM %.3f), largest difference of S11 %.3f; there '
              'efficiency %.0f %%, gain %.1f dBi' % (name, r.unknowns, t, f[k] / 1e9, f[abs(fem).argmin()] / 1e9,
                                                     abs(s - fem).max(), 100 * a['radiation_efficiency'],
                                                     a['max_gain_dBi']))
        line = [(fem, '3D FEM'), (s, 'MoM, board ends at its edge')]
        if name == 'patch':
            geo = {k: geo[k] for k in ('h', 'polys', 'ports')}
            line.append((rb_sweep(Model(geo, ER, TAND, sigma=SIGMA, fmin=band[0], fmax=band[1]), *band, freqs=f)[1][:, 0, 0],
                         'MoM, infinite board'))
        curves.append((f, line))
    if png:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        titles = 'Patch on a board of 40 × 40 mm', 'Inverted-F antenna 1 mm from the edge'
        for ax, (f, line), title in zip(axes, curves, titles):
            for (s, label), style in zip(line, (dict(color='#1baf7a', ls='--'), dict(color='#2a78d6'), dict(color='#8a8984', lw=1.4))):
                ax.plot(f / 1e9, 20 * np.log10(abs(s)), **{'lw': 2, 'label': label, **style})
            ax.set(title=title, xlabel='Frequency (GHz)', xlim=(f[0] / 1e9, f[-1] / 1e9), ylim=(-32, 0))
            ax.grid(color='#e6e6e3', lw=0.8)
            ax.spines[['top', 'right']].set_visible(False)
        axes[0].set_ylabel('|S11| (dB)')
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='lower center', ncols=3)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(png, dpi=150)


if __name__ == '__main__':
    main(*sys.argv[1:2])
