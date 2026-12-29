"""Run the three benchmark layouts, compare with the FEM reference and draw them.

python examples/run_examples.py [fast|accurate|both] [infinite|board|all]

"infinite" (default) solves them on an infinite board, "board" as in the FEM, on a board that ends at its edge.
The first picture of the README is results/edge_fast.png of "fast all".
"""
import os, sys, time
import numpy as np
from shapely.geometry import box, mapping, shape
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..'))
from hertzon_mom import load_geometry, sweep, write_touchstone

CASES = {   # eps_r, tan d, sigma (None = PEC), fmin, fmax, FEM reference, its name in the picture, GHz shown there, outline of the board in mm
    'patch':   (4.4, 0.02, None, 1.225e9, 3.675e9, 'patch_fem.s1p', '3D FEM, 111 s', (2.3, 2.8), (-30, -30, 30, 30)),
    'edge':    (3.66, 0.0037, 5.8e7, 2.5e9, 8.0e9, 'edge_fem.s2p', '3D FEM, 435 s', (4, 6), (0, -10.98181, 44.38088, 5.44122)),
    'hairpin': (3.66, 0.0037, 5.8e7, 2.0e9, 2.9e9, 'hairpin_fem_fine.s2p', '3D FEM, finest mesh', (2, 2.9), (-11.5, -11.5, 11.5, 11.5)),
}


def band(f, s21_db):
    """The edges of the band, 3 dB below the maximum."""
    g = s21_db.max() - 3
    pb = np.where(s21_db > g)[0]; i0, i1 = pb[0], pb[-1]
    lo = np.interp(g, [s21_db[i0 - 1], s21_db[i0]], [f[i0 - 1], f[i0]])
    hi = np.interp(g, [s21_db[i1 + 1], s21_db[i1]], [f[i1 + 1], f[i1]])
    return lo, hi


def main(levels, boards=('infinite',)):
    out = os.path.join(here, 'results'); os.makedirs(out, exist_ok=True); rows = []
    for case, (er, tand, sig, fmin, fmax, ref, fem, view, outline) in CASES.items():
        a = np.loadtxt(os.path.join(here, 'reference', ref), comments=['!', '#'])
        for level in levels:
            curves = []
            for board in boards:
                geo, lv = load_geometry(os.path.join(here, 'geometry', f'{case}.json')), level
                if board == 'board':
                    geo['board'] = mapping(box(*(x * 1e-3 for x in outline))); geo['ground'] = [geo['board']]
                    lv = level + '_board'
                sweep(geo, er, tand, fmin, fmin * 1.001, npoints=2)   # numba compiles once per machine
                t = time.time()
                f, S, info = sweep(geo, er, tand, fmin, fmax, sigma=sig, mesh_level=level)
                dt = time.time() - t
                write_touchstone(os.path.join(out, f'{case}_{lv}.s{S.shape[1]}p'), f, S)
                if S.shape[1] == 2:
                    lo, hi = band(f, 20 * np.log10(abs(S[:, 1, 0])))
                    flo, fhi = band(a[:, 0], 20 * np.log10(np.hypot(a[:, 3], a[:, 4])))
                    res = f'3-dB band {lo/1e9:.3f}-{hi/1e9:.3f} GHz (FEM {flo/1e9:.3f}-{fhi/1e9:.3f}, {100*(lo/flo-1):+.1f} % / {100*(hi/fhi-1):+.1f} %), insertion loss {-20*np.log10(abs(S[:, 1, 0]).max()):.2f} dB'
                else:
                    d = 20 * np.log10(abs(S[:, 0, 0])); dF = 20 * np.log10(np.hypot(a[:, 1], a[:, 2]))
                    res = f'resonance {f[d.argmin()]/1e9:.3f} GHz (FEM {a[dF.argmin(), 0]/1e9:.3f})'
                row = f'{case:8s} {lv:14s} N={info["unknowns"]:6d} {dt:6.1f} s  {res}'
                print(row, flush=True); rows.append(row)
                curves.append((board, f, S, dt))
            _plot(os.path.join(out, f'{case}_{level}.png'), geo['polys'], outline, view, (fem, a), curves)
    open(os.path.join(out, 'summary.txt'), 'w').write('\n'.join(rows) + '\n')


STYLE = {'fem': dict(color='#1baf7a', lw=2, ls='--'), 'board': dict(color='#2a78d6', lw=2), 'infinite': dict(color='#8a8984', lw=1.4)}
NAME = {'board': 'MoM, board ends at its edge', 'infinite': 'MoM, infinite board'}


def _plot(png, polys, outline, view, reference, curves):
    """|S21| and |S11| of the FEM and of each model in the range view (GHz), and the layout."""
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return
    from scipy.interpolate import CubicSpline
    fem, a = reference
    x = np.linspace(*view, 801)                                     # smooth curves through the 201 frequencies
    lines = [('fem', fem, CubicSpline(a[:, 0] / 1e9, a[:, 1::2] + 1j * a[:, 2::2])(x))]
    lines += [(b, f'{NAME[b]}, {dt:.0f} s', CubicSpline(f / 1e9, S[:, :, 0])(x)) for b, f, S, dt in sorted(curves, key=lambda c: c[0])]
    ports = curves[0][2].shape[1]
    fig, axes = plt.subplots(1, ports, figsize=(5.5 * ports, 4), squeeze=False)
    for ax, i in zip(axes[0], range(ports)[::-1]):                  # S21 first
        low = 0
        for kind, label, S in lines:
            y = 20 * np.log10(np.maximum(abs(S[:, i]), 1e-6)); low = min(low, y.min())
            ax.plot(x, y, label=label, **STYLE[kind])
        ax.set(title=('Reflection', 'Transmission')[i], xlabel='Frequency (GHz)', ylabel=f'|S{i + 1}1| (dB)', xlim=view,
               ylim=(max((-30, -50)[i], 5 * np.floor(low / 5)), 0))
        ax.grid(color='#e6e6e3', lw=0.8); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    x0, y0, x1, y1 = outline
    top = axes[0][-1].inset_axes((0.6, 0.06, 0.39, 0.36))
    top.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fc='#eef2ea', ec='#b9c2b2', lw=0.8))
    for p in polys:
        p = shape(p) if isinstance(p, dict) else p
        for q in getattr(p, 'geoms', [p]):
            top.fill(*(1e3 * np.array(q.exterior.coords).T), color='#c98a3a', lw=0)
    top.set(xlim=(x0, x1), ylim=(y0, y1), aspect='equal'); top.axis('off')
    rows = 1 if ports == 2 else len(lines)
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, loc='lower center', ncols=len(lines) if ports == 2 else 1)
    fig.tight_layout(rect=(0, 0.02 + 0.05 * rows, 1, 1)); fig.savefig(png, dpi=150); plt.close(fig)


if __name__ == '__main__':
    level, board = (sys.argv[1:] + ['fast', 'infinite'][len(sys.argv) - 1:])[:2]
    main(['fast', 'accurate'] if level == 'both' else [level], ['infinite', 'board'] if board == 'all' else [board])
