"""Surface current density on the board for display: per-triangle vectors, via currents, VTK export and a plot.

Names follow Hertzon's field plots: ``ComplexMag_J`` is the phase-independent magnitude
sqrt(|Jx|^2 + |Jy|^2), ``Mag_J`` the instantaneous magnitude at a given phase.
The driven port gets 1 W incident power (``power`` changes that) and every other port is terminated in its line
impedance, so different designs and frequencies can be compared directly. Only the board is returned, not the feed-line extensions.
"""
import numpy as np
from shapely import contains_xy


def surface_currents(model, f, port=0, power=1.0, X=None, layer=0):
    """Current density on metal layer ``layer`` at f with ``power`` watts incident at port ``port``, the other ports
    matched.

    Returns a dict with
      nodes (Nn,2) m, tris (Nt,3) board triangles, area (Nt,) m^2, J (Nt,2) complex A/m at the centroids,
      ComplexMag_J (Nt,) A/m, node_ComplexMag_J (Nn,) area-weighted average at the nodes (smooth colouring),
      via_current (n_vias,) complex A flowing down each via, P_accepted (W), f, port.
    If X (Ne, P) from ``model.solve(f)`` is given, the solve is skipped (the port waves must be from that solve).
    """
    if X is None:
        X = model.solve(f)[3]
    else:
        model.waves(X)
    x, b, zc = model.port_drive(X, port)
    scale = np.sqrt(2 * power / zc[port]); x = x * scale
    p_acc = power * (1 - np.sum(zc * abs(b) ** 2) / zc[port])
    m = model.mesh; P = m.nodes[m.tris]; c = P.mean(1)
    J = np.zeros((len(m.tris), 2), complex)
    for i in range(3):
        e = m.tedge[:, i]; ok = e >= 0
        k = np.where(ok, m.tsign[:, i] * m.elen[np.maximum(e, 0)] / (2 * m.area) * x[np.maximum(e, 0)], 0)
        J += k[:, None] * (c - P[:, i, :])
    on = contains_xy(model.board_layers[layer].buffer(1e-9), c[:, 0], c[:, 1]) & (m.lay == layer)
    tris = m.tris[on]; J = J[on]; area = m.area[on]
    used = np.unique(tris); remap = -np.ones(len(m.nodes), int); remap[used] = np.arange(len(used))
    nodes = m.nodes[used]; tris = remap[tris]
    mag = np.sqrt(np.sum(abs(J) ** 2, 1))
    acc = np.zeros(len(nodes)); wsum = np.zeros(len(nodes))
    for i in range(3):
        np.add.at(acc, tris[:, i], mag * area); np.add.at(wsum, tris[:, i], area)
    nv = int(m.via_of_edge.max()) + 1 if len(m.via_edges) else 0
    via = np.zeros(nv, complex)
    if nv:
        np.add.at(via, m.via_of_edge, x[m.via_edges] * m.elen[m.via_edges])
    return {'nodes': nodes, 'tris': tris, 'area': area, 'J': J, 'ComplexMag_J': mag, 'node_ComplexMag_J': acc / wsum,
            'via_current': via, 'P_accepted': float(p_acc), 'f': f, 'port': port}


def at_phase(J, phase_deg):
    """Instantaneous current vectors Re(J e^{j phase}) (Nt,2) and their magnitude Mag_J (Nt,)."""
    Jt = (J * np.exp(1j * np.deg2rad(phase_deg))).real
    return Jt, np.hypot(Jt[:, 0], Jt[:, 1])


def write_vtk(path, cur):
    """Legacy ASCII VTK (unstructured grid, z = 0) with J_real, J_imag and ComplexMag_J per triangle."""
    n, t, J = cur['nodes'], cur['tris'], cur['J']
    with open(path, 'w') as fh:
        fh.write('# vtk DataFile Version 3.0\nhertzon-mom surface current\nASCII\nDATASET UNSTRUCTURED_GRID\n')
        fh.write(f'POINTS {len(n)} double\n')
        np.savetxt(fh, np.c_[n, np.zeros(len(n))], fmt='%.9g')
        fh.write(f'CELLS {len(t)} {4 * len(t)}\n')
        np.savetxt(fh, np.c_[np.full(len(t), 3), t], fmt='%d')
        fh.write(f'CELL_TYPES {len(t)}\n'); np.savetxt(fh, np.full(len(t), 5), fmt='%d')
        fh.write(f'CELL_DATA {len(t)}\n')
        for name, v in (('J_real', J.real), ('J_imag', J.imag)):
            fh.write(f'VECTORS {name} double\n'); np.savetxt(fh, np.c_[v, np.zeros(len(v))], fmt='%.6g')
        fh.write('SCALARS ComplexMag_J double 1\nLOOKUP_TABLE default\n'); np.savetxt(fh, cur['ComplexMag_J'], fmt='%.6g')


def plot_currents(cur, ax=None, db=True, range_db=40, arrows=True, phase=None, cmap='inferno'):
    """Colour map of the current density (ComplexMag_J, or Mag_J at ``phase`` degrees) on the board, in mm.

    With db=True the colours span ``range_db`` below the maximum. Arrows show Re(J e^{j phase}) (phase 0 if None).
    """
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    if ax is None:
        ax = plt.gca()
    n = cur['nodes'] * 1e3; tri = Triangulation(n[:, 0], n[:, 1], cur['tris'])
    if phase is None:
        v = cur['node_ComplexMag_J']; shading = 'gouraud'; label = 'ComplexMag_J'
    else:
        v = at_phase(cur['J'], phase)[1]; shading = 'flat'; label = f'Mag_J at {phase:g}°'
    if db:
        v = 20 * np.log10(np.maximum(v, v.max() * 10 ** (-range_db / 20)))
        pc = ax.tripcolor(tri, v, shading=shading, cmap=cmap, vmin=v.max() - range_db, vmax=v.max())
        unit = 'dB(A/m)'
    else:
        pc = ax.tripcolor(tri, v, shading=shading, cmap=cmap); unit = 'A/m'
    if arrows:
        c = n[cur['tris']].mean(1); Jt = at_phase(cur['J'], phase or 0.0)[0]
        mag = np.hypot(Jt[:, 0], Jt[:, 1]); keep = _thin(c, max(len(c) // 150, 1))
        keep = keep[mag[keep] > 0.05 * mag.max()]
        ax.quiver(c[keep, 0], c[keep, 1], Jt[keep, 0], Jt[keep, 1], color='w', alpha=0.8, width=0.005, pivot='mid')
    ax.set_aspect('equal'); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
    plt.colorbar(pc, ax=ax, label=f'{label} ({unit})', shrink=0.8)
    return pc


def _thin(c, step):
    """Indices of about len(c)/step centroids spread over the board (grid binning), for readable arrows."""
    span = c.max(0) - c.min(0); nb = max(int(np.sqrt(len(c) / step)), 1)
    cell = span.max() / nb if span.max() > 0 else 1.0
    key = np.floor((c - c.min(0)) / cell).astype(int); key = key[:, 0] * 100000 + key[:, 1]
    _, idx = np.unique(key, return_index=True)
    return idx
