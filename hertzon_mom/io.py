"""Geometry input, Touchstone output and a one-call sweep."""
import json
import numpy as np


def load_geometry(path_or_dict):
    """Geometry dict: {'h': substrate height (m), 'polys': [GeoJSON polygons in m], 'ports': [...]}.

    Each port: {'name', 'ref': [x, y] at the board edge (m), 'axis': 'X' or 'Y', 'width': line width (m)}.
    Optional 'vias': [{'x', 'y', 'r' (m), 'n' (polygon sides, default 8)}], plated holes to the ground plane.
    With 'board', the outline, and 'ground', the metal on the bottom, it is a board of finite size: see BoardModel.
    'layers' and 'metal' instead of 'h', 'polys' and 'ground': such a board with several layers.
    """
    g = json.load(open(path_or_dict)) if not isinstance(path_or_dict, dict) else dict(path_or_dict)
    if 'h' not in g and 'h_mm' in g:      # early files stored metres under this key
        g['h'] = g.pop('h_mm')
    return g


def sweep(geometry, eps_r, tand, fmin, fmax, sigma=None, mesh_level='fast', npoints=201, tol=1e-3, gpu=None, log=None):
    """S-parameters (renormalised to 50 ohm) on npoints between fmin and fmax.

    mesh_level: 'fast' (default cells) or 'accurate' (extra refinement along narrow slots between conductors), with 'board' also
    'coarse', see BoardModel.
    Returns (f, S, info) with S of shape (npoints, P, P).
    A geometry with the outline of the board under 'board' is solved with BoardModel, the board ends there; with 'layers' in the
    geometry eps_r and tand are not used.
    """
    geometry = load_geometry(geometry)
    if 'board' in geometry:
        from .boardmodel import BoardModel
        m = BoardModel(geometry, eps_r, tand, sigma=sigma, fmax=fmax, mesh_level=mesh_level)
        r = m.sweep(np.linspace(fmin, fmax, npoints), power=False, log=log)
        return r.f, r.s, {'unknowns': r.unknowns, 'full_solves': sum(b.steps for b in r.boards), 'model': m, 'result': r}
    if eps_r is None:
        raise ValueError('the permittivity eps_r is missing')
    from .solver import Model, rb_sweep
    m = Model(geometry, eps_r, tand, sigma=sigma, fmin=fmin, fmax=fmax, mesh_level=mesh_level)
    f, S, snaps, tm, err = rb_sweep(m, fmin, fmax, tol=tol, ngrid=npoints, gpu=gpu, log=log)
    info = {'unknowns': int(m.mesh.Ne), 'full_solves': len(snaps), 'snapshot_freqs': snaps,
            'timings': {k: v for k, v in tm.items() if not isinstance(v, list)}, 'model': m}
    return f, S, info


def write_touchstone(path, f, S, z0=50.0, comment="hertzon-mom"):
    """Write .sNp in RI format, Hz. Two-port data in the standard S11 S21 S12 S22 order."""
    S = np.asarray(S); n = S.shape[1]
    with open(path, 'w') as fh:
        fh.write(f"! {comment}\n# HZ S RI R {z0:g}\n")
        for k, fk in enumerate(f):
            if n == 2:
                vals = [S[k, 0, 0], S[k, 1, 0], S[k, 0, 1], S[k, 1, 1]]
            else:
                vals = list(S[k].reshape(-1))   # row-major
            fh.write(f"{fk:.10e} " + " ".join(f"{v.real:.10e} {v.imag:.10e}" for v in vals) + "\n")
