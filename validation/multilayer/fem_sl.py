"""FEM reference (EMerge, adaptive) for case C, stripline. python fem_sl.py FMIN FMAX NF CONV TAG"""
import sys, time, json, os
import numpy as np
import emerge as em
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from cases import *
FMIN, FMAX, NF = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); CONV = float(sys.argv[4]); TAG = sys.argv[5]
metal, vias = geometry_c()
PX, BY = 8e-3, 20e-3
m = em.Simulation('slC', save_file=False); m.__enter__()
mat = em.Material(er=ER, tand=TD, name='sub')
b1 = em.geo.Box(L + 2 * PX, 2 * BY, H1, position=(-PX, -BY, 0)).set_material(mat)
b2 = em.geo.Box(L + 2 * PX, 2 * BY, H2, position=(-PX, -BY, H1)).set_material(mat)
def poly(p, z, name):
    x, y = p.exterior.xy
    return em.geo.XYPolygon(list(x)[:-1], list(y)[:-1]).geo(em.XYPLANE.cs(0, 0, z), name=name)
strip = [poly(p, H1, f's{i}') for i, p in enumerate(metal)]
cyl = [em.geo.Cylinder(RV, H1, em.XYPLANE.cs(x, y, 0), Nsections=NV, compensate_radius=True, name=f'via{i}').set_material(mat)
       for i, (x, y) in enumerate(vias)]
p1 = em.geo.Plate((0, -WS / 2, 0), (0, WS, 0), (0, 0, H1), name='p1')
p2 = em.geo.Plate((L, -WS / 2, 0), (0, WS, 0), (0, 0, H1), name='p2')
m.commit_geometry()
m.mw.set_frequency_range(FMIN, FMAX, NF)
m.mw.set_resolution(0.25); m.mw.set_basis_space(element_order=2)
m.generate_mesh()
bc = m.mw.bc
bc.PEC(b1.bottom); bc.PEC(b2.top)
for g in strip: bc.PEC(g)
for c in cyl: bc.PEC(c.shell)
bc.LumpedPort(p1, 1, width=WS, height=H1, direction=em.ZAX, Z0=50)
bc.LumpedPort(p2, 2, width=WS, height=H1, direction=em.ZAX, Z0=50)
for b in (b1, b2):
    for f in (b.left, b.right, b.front, b.back):
        bc.AbsorbingBoundary(f)
t = time.time()
m.adaptive_mesh_refinement(max_steps=20, convergence=CONV, frequency=[FMIN, (FMIN + FMAX) / 2, FMAX], max_tets=600000)
d = m.mw.run_sweep(frequency_groups=2)
f = np.linspace(FMIN, FMAX, NF)
S = np.array([[np.ravel(d.scalar.grid.S(i, j)) for j in (1, 2)] for i in (1, 2)]).transpose(2, 0, 1)
json.dump({'f': list(map(float, f)), 'S_re': S.real.tolist(), 'S_im': S.imag.tolist(), 't_total': time.time() - t},
          open(os.path.join(here, f'fem_C{TAG}.json'), 'w'))
s21 = 20 * np.log10(abs(S[:, 1, 0]))
from scipy.signal import argrelmin
print('C notches', [round(f[i] / 1e9, 3) for i in argrelmin(s21)[0]], 'time %.0f s' % (time.time() - t))
