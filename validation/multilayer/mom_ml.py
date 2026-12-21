"""MoM (hertzon-mom) for the two-layer cases. python mom_ml.py A|B [fast|accurate]"""
import sys, time, json
import os; here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, '..', '..')]
import numpy as np
from shapely.geometry import mapping
from hertzon_mom import Model, rb_sweep
from cases import *
case = sys.argv[1]; lvl = sys.argv[2] if len(sys.argv) > 2 else 'fast'
top, inner, vias = geometry(case)
g = {'stack': [{'h': H1, 'er': ER, 'tand': TD}, {'h': H2, 'er': ER, 'tand': TD}],
     'layers': [{'name': 'in', 'interface': 1, 'polys': [mapping(p) for p in inner]},
                {'name': 'top', 'interface': 2, 'polys': [mapping(p) for p in top]}],
     'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W, 'layer': 'top'},
               {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W, 'layer': 'top'}],
     'vias': [{'x': x, 'y': y, 'r': RV, 'n': NV, 'from': 'top', 'to': 'in'} for x, y in vias]}
t = time.time(); kw = {'edge_cell': 0.25e-3, 'max_cell': 1.0e-3} if lvl == 'fine' else {}
m = Model(g, fmin=2e9, fmax=8e9, mesh_level='fast' if lvl == 'fine' else lvl, **kw)
f, S, snaps, tm, err = rb_sweep(m, 2e9, 8e9, ngrid=201)
tt = time.time() - t
s21 = 20 * np.log10(abs(S[:, 1, 0])); i = s21.argmin()
print(case, lvl, 'N', m.mesh.Ne, 'notch %.3f GHz %.1f dB, %.1f s' % (f[i] / 1e9, s21[i], tt))
json.dump({'f': f.tolist(), 'S_re': S.real.tolist(), 'S_im': S.imag.tolist(), 'N': int(m.mesh.Ne), 't': tt},
          open(os.path.join(here, f'mom_{case}_{lvl}.json'), 'w'))
