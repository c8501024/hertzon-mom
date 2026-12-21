"""Outlines from CAD carry vertices a few nm apart and collinear ones; the mesher drops them."""
from shapely.geometry import Polygon

from hertzon_mom import mesh as M


def test_close_and_collinear_vertices_are_dropped():
    ring = [(0, 0), (1e-3, 0), (1e-3 + 1e-8, 0), (2e-3, 0), (2e-3, 1e-3), (2e-3, 1e-3 + 5e-9), (0, 1e-3), (0, 0)]
    pts = M.clean_ring(ring)
    assert pts == [(0.0, 0.0), (2e-3, 0.0), (2e-3, 1e-3), (0.0, 1e-3)]


def test_mesh_of_an_outline_with_close_vertices():
    poly = Polygon([(0, 0), (10e-3, 0), (10e-3 + 1e-8, 1e-9), (10e-3, 2e-3), (0, 2e-3)])
    tri = M.build([poly], [dict(ref=(0.0, 1e-3), width=2e-3, dir=(-1.0, 0.0))], 3e-3, 0.4e-3, 0.5e-3, 1e-3)
    assert len(tri.tris) > 10
