# hertzon-mom

A 2.5D method-of-moments (MoM) solver for planar circuits and antennas on a grounded dielectric substrate.
It is meant to fill the gap in [Hertzon](https://github.com/c8501024/hertzon) between circuit simulation
(analytic models, milliseconds) and 3D FEM (whole structures, minutes). It computes planar layouts such as
filters, couplers and feed networks with full electromagnetic coupling in seconds.

> **Status: 0.1, experimental.** Several metal layers, ground planes (stripline), vias, lumped edge ports,
> far field and surface currents, validated against Hertzon's 3D FEM. Hertzon uses it for its experimental
> solution type "Planar MoM": a 3D design of a layered board is solved with this package.

![Hairpin filter, MoM against 3D FEM](docs/img/hairpin_accurate.png)

## What it does

- **Exact layered-medium Green's functions** for a stack of dielectric layers on a ground plane, with complex
  permittivity and metal on any interface. Further solid ground planes can sit on any interface: a top plane
  gives stripline, an inner plane a reference plane that shields everything below it. The quasi-static part (direct term, ground image and the image series
  of the scalar potential) is extracted in closed form; the smooth Sommerfeld remainder is integrated numerically
  and tabulated over distance. For a single layer the image series is the classic closed form.
- **Mixed-potential integral equation with RWG basis functions** on a triangular mesh (gmsh). Analytic potential
  integrals handle the singular near terms. The frequency-independent part is computed only once.
- **Multiple metal layers:** any number of metal layers in the stack, ports on any layer, and vias between two
  layers or to the ground plane. A via between layers is one basis per wall facet whose halves sit on the two
  layers, joined by a vertical current.
- **Vias to ground:** each via is a polygonal hole in the copper. Every wall facet carries a half-RWG function on
  the copper that continues as a uniform vertical current down to the ground plane. The wall inductance comes
  from the partial inductance of these strips and their ground images, in closed form along z. It agrees with
  the exact tube formula within 1 % for 32 sides and within 2.5 % for the default 8. Between two ground planes
  (stripline) a via also radiates into the parallel-plate mode; this resistive part is added in closed form
  (ω μ0 h_m h_n J0(k ρ) / 4b between the wall strips, with the field weighted by 1/ε_r in layered fillings).
- **Losses:** conductor loss through the surface impedance, dielectric loss through the loss tangent.
- **Far field:** radiation pattern, directivity, gain, realized gain and radiation efficiency over the infinite
  ground plane (`hertzon_mom.farfield.antenna_parameters`). The accepted power is taken from the port waves, so
  the gain includes conductor, dielectric and surface-wave loss.
- **Surface currents** for display (`hertzon_mom.currents`): current density per triangle for 1 W incident at
  one port with the other ports matched, the current through each via, a colour plot with arrows, and VTK
  export. Field names follow Hertzon: `ComplexMag_J` is the phase-independent magnitude, `Mag_J` the value at a
  phase.
- **E and H fields** in and above the board (`hertzon_mom.nearfield.near_fields`) on planes z = const, from the
  currents and the exact charges of the solution through the spectral Green's functions of the stack (FFT).
  On a matched microstrip the Poynting flux through a cross-section gives the 1 W fed in within 4 %, and the
  line voltage within 1 %.
- **Port line impedance** from a 2D static solution of the line cross-section in the stack (microstrip, embedded
  line, stripline, line over an inner plane); within 0.1 % of the exact stripline and closed-form microstrip
  values.
- **Ports:** each port is a feed line driven by a delta gap. The line current is fitted to forward and backward
  waves with a common propagation constant, and the reference plane is moved back to the board edge. S-parameters
  are renormalised to 50 Ω.
- **Fast frequency sweep:** ω·Z(ω) is interpolated from 3–9 Chebyshev fills, because it is nearly a polynomial in
  ω. A reduced-basis method then solves all 201 frequencies in the span of a few full solutions, and a greedy
  residual check picks where the next full solve is needed. A filter sweep typically needs 6–12 factorisations.
- **Symmetric fill and solve:** every pair of triangles is integrated once, for all fill frequencies in one pass, and
  the matrix is factorised as L·Lᵀ (half the work of an LU, which remains the fallback).
- **Single-precision factorisation with double-precision refinement,** on the GPU (CuPy, LU) when available,
  otherwise on the CPU.
- **Large boards** (`hertzon_mom.cbfm`): above 16,000 unknowns, or when the dense matrices do not fit into the free
  memory, the coupling of distant parts is compressed (adaptive cross approximation) and the system is solved
  iteratively with characteristic basis functions (CBFM) as preconditioner, with vias, several layers and a fast
  sweep. The result is that of the full matrix. An array of 32 patches (39,819 unknowns, 25 GB as a dense matrix)
  takes 38 s and 3 GB per frequency on 4 cores, 96 patches (118,262 unknowns) 272 s and 12.5 GB. `method='dense'` or
  `'cbfm'` in `Model.solve` and `rb_sweep` overrides the choice. The method follows
  [OpenCBFM](https://github.com/RobMaaskant/CAESAR-OpenCBFM) by Rob Maaskant (MIT, `LICENSE-OpenCBFM.txt`).
- **Two mesh levels:**
  - `fast`: the default cells.
  - `accurate`: extra refinement along copper edges that face a slot narrower than 3 h. This reaches the
    converged band edges with about a third of the unknowns of a global refinement.

## Installation

```bash
pip install -e .            # numpy, scipy, numba, shapely, gmsh<5
pip install -e .[gpu]       # optional: CuPy for the GPU LU (CUDA 12)
pip install -e .[plot,test]
```

Stay on gmsh 4.x for now. gmsh 5 changed meshing defaults that have not been checked yet.

## Quick start

```python
from hertzon_mom import sweep, write_touchstone

f, S, info = sweep("examples/geometry/hairpin.json", eps_r=3.66, tand=0.0037, sigma=5.8e7,
                   fmin=2.0e9, fmax=2.9e9, mesh_level="accurate")
write_touchstone("hairpin.s2p", f, S)
print(info["unknowns"], "unknowns,", info["full_solves"], "full solves")
```

For your own frequencies and references, use the model and the reduced-basis sweep directly:

```python
from hertzon_mom import Model, rb_sweep, load_geometry
m = Model(load_geometry("examples/geometry/hairpin.json"), 3.66, 0.0037, sigma=5.8e7, fmin=2e9, fmax=2.9e9)
f, S, snaps, timings, err = rb_sweep(m, 2e9, 2.9e9, freqs=[2.0e9, 2.45e9, 2.9e9], z0=None)
# z0=None: every port referred to its own line impedance, timings["zc"]; z0=50 (default) renormalises
```

Command line:

```bash
hertzon-mom examples/geometry/edge.json --er 3.66 --tand 0.0037 --sigma 5.8e7 \
            --fmin 2.5e9 --fmax 8e9 --mesh accurate --out edge.s2p
```

### Example: patch antenna

`examples/patch_antenna.py` builds an inset-fed patch for 2.45 GHz on 1.6 mm FR4. It takes the size from the
transmission-line model and then sweeps the inset depth. Each of the six designs is a full-wave sweep of about
1,800 unknowns and takes 2–3 s, so the whole study runs in about 25 s on four CPU cores. The best inset (9 mm)
reaches −20 dB at 2.450 GHz, with a −10 dB band from 2.425 to 2.470 GHz. At resonance the directivity is
6.4 dBi and the gain 2.3 dBi. The radiation efficiency is 40 %, mostly because of the FR4 loss: without loss
it is 97 %, and the remaining 3 % goes into surface waves. The last panel shows the surface current at
resonance, and the script also writes it as a VTK file for ParaView or PyVista.

![Inset-fed patch antenna, inset sweep](docs/img/patch_antenna.png)

The geometry is built in Python with shapely, so any parametric layout works the same way:

```python
from shapely.geometry import box, mapping
patch = box(-W/2, y0, W/2, y0 + L).difference(box(-wf/2 - g, y0, wf/2 + g, y0 + inset))
metal = patch.union(box(-wf/2, 0, wf/2, y0 + inset))
geo = {"h": 1.6e-3, "polys": [mapping(metal)], "ports": [{"name": "1", "ref": [0, 0], "axis": "Y", "width": wf}]}
f, S, info = sweep(geo, eps_r=4.4, tand=0.02, sigma=5.8e7, fmin=2.1e9, fmax=2.8e9)
```

As with every 2.5D model, the substrate and the ground are infinite here. A real board of finite size shifts the
resonance slightly, radiates into the lower half space and changes the pattern near the horizon.

### Geometry format

Single layer:

```json
{
  "h": 0.000508,
  "polys": [ { "type": "Polygon", "coordinates": [[[x, y], ...]] } ],
  "ports": [ { "name": "1", "ref": [x, y], "axis": "X", "width": 0.00108 } ],
  "vias": [ { "x": 0.015, "y": -0.012, "r": 0.0002, "n": 8 } ]
}
```

All lengths are in metres, and the polygons are GeoJSON. A port sits on the board edge at `ref`. `axis` is the
direction of the line, and `width` is the line width. An optional `"dir": [dx, dy]` (any direction in the plane) gives the
outward direction of the port explicitly, for a port that is not on the outer edge of the layout. The solver adds a feed line outside the board, and the
reference plane stays at `ref`. `tools/extract_hertzon.py` converts a planar Hertzon design (`.hzn`) into this
format.

## Validation against 3D FEM

The benchmark is three layouts from the Hertzon examples. The reference is Hertzon's adaptive 3D FEM with
the same materials, with the finest reference that fits in memory for the hairpin. Full sweep with 201 points, run
with `python examples/run_examples.py both` on a 4-core cloud VM (CPU only):

| Layout | Mesh | Unknowns | Full solves | Time | Result | FEM |
|---|---|---|---|---|---|---|
| Patch, 0.25 mm FR4 | fast | 2,771 | 10 | 7 s | resonance 2.548 GHz | 2.548 GHz, 95 s |
| Edge-coupled filter, 0.508 mm | fast | 2,647 | 9 | 6 s | 3-dB band −0.6 % / −0.5 % | 421 s |
| Edge-coupled filter | accurate | 5,796 | 9 | 25 s | −0.6 % / −0.2 % | |
| Hairpin filter, 0.508 mm | fast | 2,869 | 6 | 6 s | −0.4 % / −2.3 % | 458 s |
| Hairpin filter | accurate | 7,876 | 6 | 37 s | −0.4 % / −1.6 % | |

The MoM itself has converged here. A global refinement up to 20,000 unknowns moves the band edges by less than
0.2 % from the `accurate` result. The remaining difference on the hairpin's upper edge is still open, because
the FEM reference had not fully converged either and kept moving towards the MoM as its mesh was refined.
Missing ground loss explains about 0.2 dB less insertion loss on the edge-coupled filter.

**Two metal layers.** Two cases on a 2 × 0.508 mm stack (ε_r 3.66), compared with adaptive FEM converged to
ΔS < 0.005 (about 50,000–70,000 tetrahedra):

| Case | MoM unknowns | MoM time | MoM notch | FEM notch | FEM time |
|---|---|---|---|---|---|
| A: half-wave resonator on the inner layer crossing under the top line | 1,026 | 6 s | 5.510 GHz | 5.550 GHz (−0.7 %) | 527 s |
| B: via from the top line to an open stub on the inner layer | 1,343 | 6 s | 4.040 GHz | 4.075 GHz (−0.9 %) | 338 s |

A four times finer MoM mesh gives the same notches, so the MoM has converged. The FEM model has a finite board
(30 mm wide) and lumped ports, which explains part of the remaining offset.

**Stripline.** The same stack with a top ground plane: a 0.55 mm strip on the inner layer with an 8 mm open stub
and a 10 mm stub shorted to the bottom ground through a via. The FEM uses wave ports in short shielded feeds
(a lumped port in a stripline drives the parallel-plate mode and loses most of the power to the absorbing
sides). The open-stub notch is at 4.825 GHz in the MoM (6,161 unknowns, 40 s) and at 4.877 GHz in the FEM
(146,000 tetrahedra, 627 s), −1.1 %. Both lose 13–19 % of the power in 4.5–5.1 GHz, almost all of it to
parallel-plate radiation from the via (MoM 0.81–0.86 against FEM 0.83–0.89 for |S11|² + |S21|²); without the
via radiation term the MoM kept 0.96.

![Two metal layers against FEM](docs/img/multilayer_vs_fem.png)

Against a direct solve at every frequency, the reduced-basis sweep agrees to better than 1e-3 in S
(`tests/test_sweep.py`).

### GPU

On a Threadripper PRO 5965WX (24 cores) with an RTX 2080 Ti:

| Unknowns | CPU | GPU |
|---|---|---|
| 13,659 (hairpin, fine mesh, whole sweep) | 70 s | 38 s |
| 12,094 (edge filter, fine mesh, whole sweep) | 107 s | 41 s |
| 15,000 (single dense solve, CPU complex128 vs GPU complex64 + refinement) | 13.5 s | 1.7 s |

Below about 5,000 unknowns the GPU gains little, because filling the matrix dominates.

## Limitations

- Ground planes are solid and unbroken. A port line can run over any of them, but not over a finite, meshed
  copper area that ends at the board edge. A via cannot pass through a solid plane; vias of one model must sit
  in the same compartment between two planes.
- With a top ground plane nothing radiates, so there is no far field.
- Vias carry a uniform vertical current. Its reactive coupling to horizontal currents and the effect of the
  dielectric on its inductance are neglected, which is good for vias that are short compared with the
  wavelength. Radiation of vias into the parallel-plate mode is included between two ground planes, but not
  the surface-wave radiation of vias on a board without a top plane.
- The E and H fields are for display: the grid limits them close to metal edges, the dielectric gets a small
  extra loss (tan delta at least 0.002) against the periodic copies of the FFT, and via currents are left out.
- The far field includes the horizontal copper currents only. The vertical via currents are left out, which is
  a small error for thin substrates.
- The substrate and the ground plane are laterally infinite. Antennas at the board edge and finite ground planes
  are therefore outside the model.
- Enclosures and dielectric bodies outside the layer stack cannot be modelled. Use 3D FEM for those.
- Ports are lumped edge ports with a fixed 50 Ω renormalisation via the closed-form line impedance.
- Memory grows with N². Five interpolation matrices are kept in RAM, so 13,000 unknowns need about 20 GB.

## Layout

```
hertzon_mom/
  greens.py     grounded-slab Green's functions (image series + Sommerfeld remainder)
  stack.py      multilayer stack: transmission-line Green's functions, static image series, tabulation
  integrals.py  analytic triangle potentials, numba matrix fill, near-pair precomputation
  mesh.py       gmsh triangulation, feed lines, delta gaps, slot refinement, RWG bookkeeping
  symsolve.py   complex symmetric L·Lᵀ factorisation in single precision
  solver.py     Model, port wave fit, reduced-basis sweep, GPU/CPU solve
  farfield.py   radiation pattern, gain, directivity and efficiency
  currents.py   surface current density, via currents, plot and VTK export
  nearfield.py  E and H fields in and above the board (spectral domain, FFT)
  io.py         geometry loader, Touchstone writer, one-call sweep
  cli.py        command line
examples/       geometries, FEM reference data, run_examples.py, patch_antenna.py
tools/          extract_hertzon.py (Hertzon .hzn -> geometry JSON)
tests/          pytest
```

Run the tests with `pytest`. They take about 25 s.

## License

GPL-2.0-or-later, like Hertzon. See [LICENSE](LICENSE).
