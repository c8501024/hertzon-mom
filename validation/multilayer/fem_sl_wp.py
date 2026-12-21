"""FEM reference for case C with wave ports at the board ends (x = 0, L) instead of lumped ports.
A lumped port in a stripline drives the parallel-plate mode (vertical current from the bottom ground);
a wave port launches the stripline TEM mode only. A plain wave port on the open board face also carries the
parallel-plate TEM mode (degenerate), so each port sits in a short shielded feed (PEC fences at |y| = YF, length PF)
in front of the board edge; the feed is de-embedded with beta = k0 sqrt(er). Other faces: absorbing.
python fem_sl_wp.py FMIN FMAX NF CONV TAG [modecheck]"""
import sys, time, json, os
import numpy as np
import emerge as em
from emerge._emerge.coord import Line
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from cases import *
FMIN, FMAX, NF = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); CONV = float(sys.argv[4]); TAG = sys.argv[5]
CHECK = len(sys.argv) > 6
metal, vias = geometry_c()
BY = 20e-3
PF, YF = 3e-3, 3e-3
from shapely.geometry import box as sbox
metal = [metal[0].union(sbox(-PF, -WS / 2, 0, WS / 2)).union(sbox(L, -WS / 2, L + PF, WS / 2))]
m = em.Simulation('slCwp', save_file=False); m.__enter__()
mat = em.Material(er=ER, tand=TD, name='sub')
b1 = em.geo.Box(L + 2 * PF, 2 * BY, H1, position=(-PF, -BY, 0)).set_material(mat)
b2 = em.geo.Box(L + 2 * PF, 2 * BY, H2, position=(-PF, -BY, H1)).set_material(mat)
def poly(p, z, name):
    x, y = p.exterior.xy
    return em.geo.XYPolygon(list(x)[:-1], list(y)[:-1]).geo(em.XYPLANE.cs(0, 0, z), name=name)
strip = [poly(p, H1, f's{i}') for i, p in enumerate(metal)]
cyl = [em.geo.Cylinder(RV, H1, em.XYPLANE.cs(x, y, 0), Nsections=NV, compensate_radius=True, name=f'via{i}').set_material(mat)
       for i, (x, y) in enumerate(vias)]
fence = [em.geo.Plate((x0, y0, 0), (PF, 0, 0), (0, 0, H1 + H2), name=f'f{i}{j}')
         for i, x0 in enumerate((-PF, L)) for j, y0 in enumerate((-YF, YF))]
m.commit_geometry()
m.mw.set_frequency_range(FMIN, FMAX, NF)
m.mw.set_resolution(0.25); m.mw.set_basis_space(element_order=2)
m.generate_mesh()
bc = m.mw.bc
bc.PEC(b1.bottom); bc.PEC(b2.top)
for g in strip: bc.PEC(g)
for c in cyl: bc.PEC(c.shell)
for g in fence: bc.PEC(g)
inside = lambda x, y, z: abs(y) < 1.05 * YF
ports = []
for k, (face1, face2, x) in enumerate(((b1.left, b2.left, -PF), (b1.right, b2.right, L + PF)), start=1):
    p = bc.ModalPort((face1 + face2).constrain(inside), k, modetype='TEM', number_of_modes=1, impedance_definition='PV')
    p.voltage_integration_line.append(Line.from_points(np.array([x, 0, 0.0]), np.array([x, 0, H1]), 101))
    ports.append(p)
for b in (b1, b2):
    for f in (b.front, b.back):
        bc.AbsorbingBoundary(f)
    for f in (b.left, b.right):
        bc.AbsorbingBoundary(f.constrain(lambda x, y, z: abs(y) > 1.5 * YF, complete=False))
if CHECK:
    for p in ports:
        m.mw.modal_analysis(p, 2, direct=False, freq=(FMIN + FMAX) / 2, TEM=True)
    sys.exit()
t = time.time()
m.adaptive_mesh_refinement(max_steps=20, convergence=CONV, frequency=[FMIN, (FMIN + FMAX) / 2, FMAX], max_tets=600000)
d = m.mw.run_sweep(frequency_groups=2)
f = np.linspace(FMIN, FMAX, NF)
S = np.array([[np.ravel(d.scalar.grid.S(i, j)) for j in (1, 2)] for i in (1, 2)]).transpose(2, 0, 1)
S = S * np.exp(2j * 2 * np.pi * f * np.sqrt(ER) / 299792458.0 * PF)[:, None, None]   # de-embed both feeds
json.dump({'f': list(map(float, f)), 'S_re': S.real.tolist(), 'S_im': S.imag.tolist(), 't_total': time.time() - t},
          open(os.path.join(here, f'fem_C{TAG}.json'), 'w'))
s21 = 20 * np.log10(abs(S[:, 1, 0])); P = abs(S[:, 0, 0]) ** 2 + abs(S[:, 1, 0]) ** 2
from scipy.signal import argrelmin
print('C notches', [round(f[i] / 1e9, 3) for i in argrelmin(s21)[0]], 'min power', round(P.min(), 3), 'time %.0f s' % (time.time() - t))
