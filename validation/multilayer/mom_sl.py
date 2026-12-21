"""MoM for case C (stripline). python mom_sl.py [fast|fine]"""
import sys, time, json, os
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, '..', '..')]
import numpy as np
from shapely.geometry import mapping
from hertzon_mom import Model, rb_sweep
from cases import *
lvl = sys.argv[1] if len(sys.argv) > 1 else 'fast'
metal, vias = geometry_c()
g = {'stack': [{'h': H1, 'er': ER, 'tand': TD}, {'h': H2, 'er': ER, 'tand': TD}], 'planes': [2],
     'layers': [{'name': 's', 'interface': 1, 'polys': [mapping(p) for p in metal]}],
     'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': WS, 'layer': 's'},
               {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': WS, 'layer': 's'}],
     'vias': [{'x': x, 'y': y, 'r': RV, 'n': NV, 'from': 's', 'to': 'ground'} for x, y in vias]}
kw = {'edge_cell': WS / 4.5, 'max_cell': 1.2e-3} if lvl == 'fine' else {}
t = time.time(); m = Model(g, fmin=2e9, fmax=9e9, **kw)
f, S, snaps, tm, err = rb_sweep(m, 2e9, 9e9, ngrid=281)
s21 = 20 * np.log10(abs(S[:, 1, 0]))
from scipy.signal import argrelmin
print('C', lvl, 'N', m.mesh.Ne, 'notches', [round(f[i] / 1e9, 3) for i in argrelmin(s21)[0]], '%.1f s' % (time.time() - t))
json.dump({'f': f.tolist(), 'S_re': S.real.tolist(), 'S_im': S.imag.tolist(), 'N': int(m.mesh.Ne)}, open(os.path.join(here, f'mom_C_{lvl}.json'), 'w'))
