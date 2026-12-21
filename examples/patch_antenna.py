"""Inset-fed rectangular patch antenna for 2.45 GHz on 1.6 mm FR4: inset-depth sweep, then gain and pattern.

The patch size comes from the usual transmission-line model; the inset depth that matches the 50-ohm feed is
found by simulation, which is where a fast planar solver pays off: every design point is a full-wave sweep.

python examples/patch_antenna.py            # inset sweep + best design, writes results/patch_antenna*.s1p/.png/_current.vtk
"""
import os, sys, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..'))
from shapely.geometry import box, mapping
from hertzon_mom import sweep, write_touchstone, zc_hj, Model
from hertzon_mom.farfield import antenna_parameters
from hertzon_mom.currents import surface_currents, plot_currents, write_vtk

C0 = 299792458.0
F0, ER, TAND, H = 2.45e9, 4.4, 0.02, 1.6e-3
SIGMA = 5.8e7                      # copper; use None for PEC
FMIN, FMAX = 2.1e9, 2.8e9


def patch_size(f0=F0, er=ER, h=H):
    """Width and length from the transmission-line model (Hammerstad fringing length)."""
    W = C0 / (2 * f0) * np.sqrt(2 / (er + 1))
    ee = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 12 * h / W)
    dL = 0.412 * h * (ee + 0.3) * (W / h + 0.264) / ((ee - 0.258) * (W / h + 0.8))
    return W, C0 / (2 * f0 * np.sqrt(ee)) - 2 * dL


def feed_width(z0=50.0, er=ER, h=H):
    lo, hi = 0.05 * h, 20 * h       # bisection on the closed-form line impedance
    for _ in range(60):
        w = 0.5 * (lo + hi)
        lo, hi = (w, hi) if zc_hj(w, h, er)[0] > z0 else (lo, w)
    return w


def geometry(inset, W=None, L=None, wf=None, gap=1.0e-3, feed_len=15e-3):
    """Patch centred on x = 0, feed along +y from the board edge at y = 0 into a notch of depth `inset`."""
    W0, L0 = patch_size(); W = W or W0; L = L or L0; wf = wf or feed_width()
    y0 = feed_len                                   # bottom radiating edge of the patch
    patch = box(-W / 2, y0, W / 2, y0 + L).difference(box(-wf / 2 - gap, y0, wf / 2 + gap, y0 + inset))
    metal = patch.union(box(-wf / 2, 0.0, wf / 2, y0 + inset))
    return {'h': H, 'polys': [mapping(metal)], 'ports': [{'name': '1', 'ref': [0.0, 0.0], 'axis': 'Y', 'width': wf}]}


def run(inset, mesh_level='fast', npoints=141):
    f, S, info = sweep(geometry(inset), ER, TAND, FMIN, FMAX, sigma=SIGMA, mesh_level=mesh_level, npoints=npoints)
    s11 = 20 * np.log10(np.abs(S[:, 0, 0]))
    return f, S, s11, info


def main():
    out = os.path.join(here, 'results'); os.makedirs(out, exist_ok=True)
    W, L = patch_size(); wf = feed_width()
    print(f'patch W = {W*1e3:.2f} mm, L = {L*1e3:.2f} mm, 50-ohm feed {wf*1e3:.2f} mm wide')
    curves = {}; t_all = time.time()
    for inset in np.array([0.0, 4.0, 7.0, 9.0, 11.0, 13.0]) * 1e-3:
        t = time.time(); f, S, s11, info = run(inset)
        i = s11.argmin(); curves[inset] = (f, s11)
        print(f'inset {inset*1e3:5.1f} mm: min |S11| {s11[i]:6.1f} dB at {f[i]/1e9:.3f} GHz '
              f'({info["unknowns"]} unknowns, {info["full_solves"]} full solves, {time.time()-t:.1f} s)', flush=True)
    best = min(curves, key=lambda k: curves[k][1].min())
    f, S, s11, info = run(best)
    write_touchstone(os.path.join(out, 'patch_antenna.s1p'), f, S)
    bw = f[s11 < -10]
    print(f'best inset {best*1e3:.1f} mm: {s11.min():.1f} dB at {f[s11.argmin()]/1e9:.3f} GHz, '
          f'-10 dB band {bw.min()/1e9:.3f}-{bw.max()/1e9:.3f} GHz' if len(bw) else '', f'(all designs {time.time()-t_all:.0f} s)')
    f_res = f[s11.argmin()]
    ant = antenna_parameters(info['model'], f_res)
    print(f'at {f_res/1e9:.3f} GHz: directivity {ant["max_directivity_dBi"]:.1f} dBi, gain {ant["max_gain_dBi"]:.1f} dBi, '
          f'realized gain {ant["max_realized_gain_dBi"]:.1f} dBi, radiation efficiency {100*ant["radiation_efficiency"]:.0f} %')
    cur = surface_currents(info['model'], f_res)
    write_vtk(os.path.join(out, 'patch_antenna_current.vtk'), cur)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from matplotlib.patches import Polygon as Poly
    except ImportError:
        return
    fig = plt.figure(figsize=(18, 4.2)); a0 = fig.add_subplot(1, 4, 1); a1 = fig.add_subplot(1, 4, 2)
    a2 = fig.add_subplot(1, 4, 3, projection='polar'); a3 = fig.add_subplot(1, 4, 4)
    g = geometry(best); xy = np.array(g['polys'][0]['coordinates'][0]) * 1e3
    a0.add_patch(Poly(xy, closed=True, fc='#c98a3c', ec='k')); a0.set_aspect('equal'); a0.autoscale()
    a0.annotate('port', (0, 0), (8, -4), fontsize=8, arrowprops={'arrowstyle': '->'})
    a0.set_title(f'inset {best*1e3:.0f} mm'); a0.set_xlabel('x (mm)'); a0.set_ylabel('y (mm)')
    for k, (ff, s) in curves.items():
        a1.plot(ff / 1e9, s, lw=2 if k == best else 1, label=f'inset {k*1e3:.0f} mm')
    a1.axhline(-10, color='0.6', ls=':'); a1.set_xlabel('f (GHz)'); a1.set_ylabel('|S11| (dB)'); a1.grid(alpha=.3)
    a1.legend(fontsize=8); a1.set_title('2.45 GHz patch, 1.6 mm FR4')
    th = ant['theta']; g = ant['gain_dBi']; ip = {n: int(np.argmin(abs(ant['phi'] - a))) for n, a in (('H', 0), ('E', np.pi / 2))}
    for n, sty in (('E', 'C3'), ('H', 'C0')):
        cut = np.concatenate([g[::-1, (ip[n] + len(ant['phi']) // 2) % (len(ant['phi']) - 1)], g[1:, ip[n]]])
        ang = np.concatenate([-th[::-1], th[1:]])
        a2.plot(ang, np.maximum(cut, -20), sty, label=f'{n}-plane')
    a2.set_theta_zero_location('N'); a2.set_thetamin(-90); a2.set_thetamax(90); a2.set_rlim(-20, 8)
    a2.set_title(f'gain (dBi) at {f_res/1e9:.2f} GHz, efficiency {100*ant["radiation_efficiency"]:.0f} %', fontsize=9)
    a2.legend(fontsize=8, loc='lower left')
    plot_currents(cur, a3, range_db=30)
    a3.set_title(f'surface current at {f_res/1e9:.2f} GHz, 1 W incident', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'patch_antenna.png'), dpi=110)


if __name__ == '__main__':
    main()
