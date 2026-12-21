"""Surface currents for display: power scaling on a matched line, current continuity into a via."""
import numpy as np
from shapely.geometry import box, mapping

from hertzon_mom import Model, zc_hj
from hertzon_mom.currents import surface_currents, write_vtk

H, W, ER = 0.508e-3, 1.0814e-3, 3.66


def test_line_current_one_watt(tmp_path):
    L = 20e-3
    geo = {'h': H, 'polys': [mapping(box(0, -W / 2, L, W / 2))],
           'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}, {'name': '2', 'ref': [L, 0], 'axis': 'X', 'width': W}]}
    m = Model(geo, ER, 0.0, fmin=1e9, fmax=6e9)
    cur = surface_currents(m, 3e9)
    zc, _ = zc_hj(W, H, ER)
    c = cur['nodes'][cur['tris']].mean(1); area = cur['area']
    for x0 in (5e-3, 10e-3, 15e-3):
        band = abs(c[:, 0] - x0) < 1e-3
        I = np.sum(cur['J'][band, 0] * area[band]) / 2e-3
        assert abs(abs(I) / np.sqrt(2 / zc) - 1) < 0.05   # 1 W on a matched line
    assert abs(cur['P_accepted']) < 0.02
    assert cur['ComplexMag_J'].max() > 0 and np.all(np.isfinite(cur['node_ComplexMag_J']))
    write_vtk(tmp_path / 'j.vtk', cur)
    assert (tmp_path / 'j.vtk').stat().st_size > 1000


def test_via_carries_line_current():
    # electrically short line shorted by a via: the via current equals the current entering at the board edge
    L = 6e-3
    geo = {'h': H, 'polys': [mapping(box(0, -W / 2, L, W / 2))], 'ports': [{'name': '1', 'ref': [0, 0], 'axis': 'X', 'width': W}],
           'vias': [{'x': L - W / 2, 'y': 0, 'r': 0.2e-3}]}
    m = Model(geo, ER, 0.0, fmin=0.2e9, fmax=1e9)
    S, _, _, X = m.solve(0.3e9)
    cur = surface_currents(m, 0.3e9, X=X)
    x, b, zc = m.port_drive(X, 0)
    I_port = (1 - b[0]) * np.sqrt(2 / zc[0])          # incident minus reflected current wave at the board edge
    assert abs(abs(cur['via_current'][0]) / abs(I_port) - 1) < 0.05
