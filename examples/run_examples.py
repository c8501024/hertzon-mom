"""Run the three benchmark layouts, compare with the FEM reference and write plots.

python examples/run_examples.py [fast|accurate|both]
"""
import os, sys, time, json
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..'))
from hertzon_mom import sweep, write_touchstone

CASES = {   # eps_r, tan d, sigma (None = PEC), fmin, fmax, FEM reference
    'patch':   (4.4, 0.02, None, 1.225e9, 3.675e9, 'patch_fem.s1p'),
    'edge':    (3.66, 0.0037, 5.8e7, 2.5e9, 8.0e9, 'edge_fem.s2p'),
    'hairpin': (3.66, 0.0037, 5.8e7, 2.0e9, 2.9e9, 'hairpin_fem_fine.s2p'),
}


def band(f, s21_db):
    pb = np.where(s21_db > -3)[0]; i0, i1 = pb[0], pb[-1]
    lo = np.interp(-3, [s21_db[i0 - 1], s21_db[i0]], [f[i0 - 1], f[i0]])
    hi = np.interp(-3, [s21_db[i1 + 1], s21_db[i1]], [f[i1 + 1], f[i1]])
    return lo, hi


def main(levels):
    out = os.path.join(here, 'results'); os.makedirs(out, exist_ok=True); rows = []
    for case, (er, tand, sig, fmin, fmax, ref) in CASES.items():
        a = np.loadtxt(os.path.join(here, 'reference', ref), comments=['!', '#'])
        for lv in levels:
            t = time.time()
            f, S, info = sweep(os.path.join(here, 'geometry', f'{case}.json'), er, tand, fmin, fmax, sigma=sig, mesh_level=lv)
            dt = time.time() - t
            write_touchstone(os.path.join(out, f'{case}_{lv}.s{S.shape[1]}p'), f, S)
            if S.shape[1] == 2:
                lo, hi = band(f, 20 * np.log10(abs(S[:, 1, 0])))
                flo, fhi = band(a[:, 0], 20 * np.log10(np.hypot(a[:, 3], a[:, 4])))
                res = f'3-dB band {lo/1e9:.3f}-{hi/1e9:.3f} GHz (FEM {flo/1e9:.3f}-{fhi/1e9:.3f}, {100*(lo/flo-1):+.1f} % / {100*(hi/fhi-1):+.1f} %)'
            else:
                d = 20 * np.log10(abs(S[:, 0, 0])); dF = 20 * np.log10(np.hypot(a[:, 1], a[:, 2]))
                res = f'resonance {f[d.argmin()]/1e9:.3f} GHz (FEM {a[dF.argmin(), 0]/1e9:.3f})'
            row = f'{case:8s} {lv:8s} N={info["unknowns"]:6d} solves={info["full_solves"]:3d} {dt:6.1f} s  {res}'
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
    arg = sys.argv[1] if len(sys.argv) > 1 else 'fast'
    main(['fast', 'accurate'] if arg == 'both' else [arg])
