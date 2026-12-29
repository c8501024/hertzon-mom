"""Run the three benchmark layouts, compare with the FEM reference and write plots.

python examples/run_examples.py [fast|accurate|both] [infinite|board|all]

"infinite" (default) solves them on an infinite board, "board" as in the FEM, on a board that ends at its edge.
"""
import os, sys, time
import numpy as np
from shapely.geometry import box, mapping
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..'))
from hertzon_mom import load_geometry, sweep, write_touchstone

CASES = {   # eps_r, tan d, sigma (None = PEC), fmin, fmax, FEM reference, outline of the board in mm
    'patch':   (4.4, 0.02, None, 1.225e9, 3.675e9, 'patch_fem.s1p', (-30, -30, 30, 30)),
    'edge':    (3.66, 0.0037, 5.8e7, 2.5e9, 8.0e9, 'edge_fem.s2p', (0, -10.98181, 44.38088, 5.44122)),
    'hairpin': (3.66, 0.0037, 5.8e7, 2.0e9, 2.9e9, 'hairpin_fem_fine.s2p', (-11.5, -11.5, 11.5, 11.5)),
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
    for case, (er, tand, sig, fmin, fmax, ref, outline) in CASES.items():
        a = np.loadtxt(os.path.join(here, 'reference', ref), comments=['!', '#'])
        for board, level in [(b, lv) for b in boards for lv in levels]:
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
            row = f'{case:8s} {lv:14s} N={info["unknowns"]:6d} solves={info["full_solves"]:3d} {dt:6.1f} s  {res}'
            print(row, flush=True); rows.append(row)
            _plot(case, lv, f, S, a, info, dt)
    open(os.path.join(out, 'summary.txt'), 'w').write('\n'.join(rows) + '\n')


def _plot(case, lv, f, S, a, info, dt):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ff = a[:, 0] / 1e9
    ax.plot(ff, 20 * np.log10(np.hypot(a[:, 1], a[:, 2])), color='0.55', label='FEM |S11|')
    ax.plot(f / 1e9, 20 * np.log10(abs(S[:, 0, 0])), 'C1--', label='MoM |S11|')
    if S.shape[1] == 2:
        ax.plot(ff, 20 * np.log10(np.hypot(a[:, 3], a[:, 4])), 'k', label='FEM |S21|')
        ax.plot(f / 1e9, 20 * np.log10(abs(S[:, 1, 0])), 'C0--', label='MoM |S21|')
    ax.set_xlabel('f (GHz)'); ax.set_ylabel('dB'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title(f'{case} ({lv} mesh): {info["unknowns"]} unknowns, {info["full_solves"]} full solves, {dt:.0f} s')
    fig.tight_layout(); fig.savefig(os.path.join(here, 'results', f'{case}_{lv}.png'), dpi=110); plt.close(fig)


if __name__ == '__main__':
    level, board = (sys.argv[1:] + ['fast', 'infinite'][len(sys.argv) - 1:])[:2]
    main(['fast', 'accurate'] if level == 'both' else [level], ['infinite', 'board'] if board == 'all' else [board])
