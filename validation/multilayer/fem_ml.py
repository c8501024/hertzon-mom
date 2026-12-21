"""FEM reference (EMerge, adaptive) for the two-layer cases. python fem_ml.py A|B"""
import sys, time, json
import numpy as np
import emerge as em
import os; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from cases import *

case = sys.argv[1]; res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
FMIN, FMAX, NF = (float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (2e9, 8e9, 49)
CONV = float(sys.argv[6]) if len(sys.argv) > 6 else 0.02; TAG = sys.argv[7] if len(sys.argv) > 7 else ''
top, inner, vias = geometry(case)
BY, PAD = 15e-3, 12e-3
HT = H1 + H2
m = em.Simulation('ml' + case, save_file=False); m.__enter__()

mat = em.Material(er=ER, tand=TD, name='sub') if hasattr(em, 'Material') else em.lib.DIEL_RO4350B
b1 = em.geo.Box(L, 2 * BY, H1, position=(0, -BY, 0)).set_material(mat)
b2 = em.geo.Box(L, 2 * BY, H2, position=(0, -BY, H1)).set_material(mat)
air = em.geo.Box(L + 2 * PAD, 2 * BY + 2 * PAD, HT + PAD, position=(-PAD, -BY - PAD, 0)).set_material(em.lib.AIR).background()
def poly(p, z, name):
    x, y = p.exterior.xy
    return em.geo.XYPolygon(list(x)[:-1], list(y)[:-1]).geo(em.XYPLANE.cs(0, 0, z), name=name)
tops = [poly(p, HT, f'top{i}') for i, p in enumerate(top)]
inns = [poly(p, H1, f'in{i}') for i, p in enumerate(inner)]
cyl = [em.geo.Cylinder(RV, H2, em.XYPLANE.cs(x, y, H1), Nsections=NV, compensate_radius=True, name=f'via{i}').set_material(mat)
       for i, (x, y) in enumerate(vias)]
p1 = em.geo.Plate((0, -W / 2, 0), (0, W, 0), (0, 0, HT), name='p1')
p2 = em.geo.Plate((L, -W / 2, 0), (0, W, 0), (0, 0, HT), name='p2')
m.commit_geometry()
m.mw.set_frequency_range(FMIN, FMAX, NF)
m.mw.set_resolution(res); m.mw.set_basis_space(element_order=2)
m.generate_mesh()
bc = m.mw.bc
bc.PEC(b1.bottom)
for g in tops + inns: bc.PEC(g)
for c in cyl: bc.PEC(c.shell)
bc.LumpedPort(p1, 1, width=W, height=HT, direction=em.ZAX, Z0=50)
bc.LumpedPort(p2, 2, width=W, height=HT, direction=em.ZAX, Z0=50)
for f in (air.top, air.left, air.right, air.front, air.back):
    bc.AbsorbingBoundary(f)
bc.PEC(air.bottom)
t = time.time()
m.adaptive_mesh_refinement(max_steps=20, convergence=CONV, frequency=[FMIN, (FMIN + FMAX) / 2, FMAX], max_tets=600000)
t1 = time.time() - t
d = m.mw.run_sweep(frequency_groups=4)
f = np.ravel(d.scalar.grid.freq) if hasattr(d.scalar.grid, 'freq') else np.linspace(FMIN, FMAX, NF)
S = np.array([[np.ravel(d.scalar.grid.S(i, j)) for j in (1, 2)] for i in (1, 2)]).transpose(2, 0, 1)
json.dump({'f': list(map(float, f)), 'S_re': S.real.tolist(), 'S_im': S.imag.tolist(), 't_amr': t1, 't_total': time.time() - t},
          open(os.path.join(here, f'fem_{case}{TAG}.json'), 'w'))
s21 = 20 * np.log10(abs(S[:, 1, 0])); i = s21.argmin()
print(case, 'notch %.3f GHz %.1f dB, time %.0f s, tets %d' % (f[i] / 1e9, s21[i], time.time() - t, m.mesh.n_tets if hasattr(m.mesh, 'n_tets') else -1))
