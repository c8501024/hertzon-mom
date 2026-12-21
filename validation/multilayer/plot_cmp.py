import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, c, title in ((ax[0], 'A', 'A: resonator on inner layer crossing under the line'), (ax[1], 'B', 'B: via from top line to an inner open stub')):
    for fn, lab, sty in ((f'fem_{c}_fine.json', 'FEM (adaptive, converged)', 'k-'), (f'mom_{c}_fast.json', 'MoM fast', 'C3--'), (f'mom_{c}_fine.json', 'MoM fine mesh', 'C0:')):
        d = json.load(open(fn)); f = np.array(d['f']); S = np.array(d['S_re']) + 1j * np.array(d['S_im'])
        a.plot(f / 1e9, 20 * np.log10(abs(S[:, 1, 0])), sty, label=lab)
    lo, hi = (4.8, 6.2) if c == 'A' else (3.4, 4.8)
    a.set_xlim(lo, hi); a.set_xlabel('f (GHz)'); a.set_ylabel('|S21| (dB)'); a.set_title(title, fontsize=9); a.grid(alpha=.3); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig('vergleich_mehrlagen.png', dpi=110)
