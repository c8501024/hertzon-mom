# hertzon-mom

A 2.5D method-of-moments (MoM) solver for planar circuits and antennas on a grounded dielectric substrate.
It is meant to fill the gap in [Hertzon](https://github.com/c8501024/hertzon) between circuit simulation
(analytic models, milliseconds) and 3D FEM (whole structures, minutes). It computes planar layouts such as
filters, couplers and feed networks with full electromagnetic coupling in seconds.

> **Status: 0.3, experimental.** Several metal layers, ground planes (stripline), vias, lumped edge ports,
> far field and surface currents, and boards of finite size (since 0.3 with several layers), validated against Hertzon's 3D FEM. Hertzon
> uses it for its experimental solution type "Planar MoM": a 3D design of a layered board is solved with this package.

There are two solvers for boards, and one for [integrated optics](#integrated-optics-experimental-since-04):

| | `Model` | `BoardModel` |
|---|---|---|
| Substrate and ground | infinite | end at the edge of the board, any outline |
| Layers | several, with inner ground planes | several, metal of any shape on every interface |
| Good for | large arrays and feed networks, E and H fields in the layers | small antennas, antennas at the board edge, slotted grounds, patches fed through a slot, filters |
| Ports | feed line with its own impedance | lumped, from the ground to the line or across a gap |

![Edge-coupled filter, both models against 3D FEM](docs/img/edge_filter.png)

*A filter for 5 GHz with both models. The sweep has 201 frequencies on four cores; the time of the 3D FEM is that of the
whole analysis.*

![Patch and inverted-F antenna on small boards, MoM against 3D FEM](docs/img/finite_board.png)

*Two antennas on small boards, whose edge matters.*

## What it does

[Boards that end at their edge](#boards-that-end-at-their-edge) have their own section; this list is about the
infinite model.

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
- **Fast frequency sweep** (`hertzon_mom.bands`): ω·Z(ω) is nearly a polynomial in ω, and one pass of the fill writes
  its four to ten terms. Only the matrix in the middle of the band is factorised. This factor is applied to the
  residuals at the frequencies and ports that are worst, eight at a time, and the results form one basis of 40 to 200
  vectors in which every frequency of the sweep is solved. The sweep ends when the currents on the feed lines no longer
  change, and the polynomial gets more terms as long as they change S. 201 frequencies of a filter with 2,500 unknowns
  take 2 s on 4 cores, a single one 0.5 s. Electrically very long boards are split into several bands.
- **Symmetric fill and solve:** every pair of triangles is integrated once, for all fill frequencies in one pass, and
  the matrix is factorised as L·Lᵀ (half the work of an LU, which remains the fallback).
- **Single-precision factorisation** on the GPU (CuPy, LU) when available, otherwise on the CPU; the residuals are
  computed in double precision.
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

## Integrated optics (experimental, since 0.4)

`hertzon_mom.photonics` is a third solver, for silicon and silicon nitride waveguides in a cladding. There is no metal: the
unknowns are the polarisation currents inside the cores (volume integral equation). The cladding is in the Green's function, so
it needs no mesh, no open boundary and no distance to one. So are the layers below and above it, such as the substrate and the air.

![Ring resonator with a radius of 5 um, MoM against 3D FEM](docs/img/photonic_ring.png)

*Ring with a radius of 5 µm between two waveguides, all 2001 wavelengths in 4.8 minutes. The resonances are 0.1 to 0.5 nm above
those of the FEM with its usual mesh; see below for finer meshes.*

```python
from shapely.geometry import box
from hertzon_mom.photonics import Layer, PhotonicModel, Port, silica, silicon

core = Layer(box(0, -0.25, 10, 0.25), -0.11, 0.11, silicon)        # lengths in um
m = PhotonicModel([core], [Port(0, 0, "-x"), Port(10, 0, "+x")], silica)
r = m.solve(1.55)                                                  # r.S, r.neff
S, neff, info = m.sweep([1.50, 1.55, 1.60])

# 2 um of glass over the silicon substrate, air 1 um above the core
PhotonicModel([core], m.ports, silica, below=[(-2.11, silicon)], above=[(1.11, 1.0)])
# the same strip lying on the glass, in air: the cladding around the core is the air
PhotonicModel([Layer(core.shape, 0, 0.22, silicon)], m.ports, 1.0, below=[(0, silica), (-2, silicon)])
# a rib of 500 x 220 nm on a slab of 90 nm: only the rib is a core, the slab is a layer
PhotonicModel([Layer(core.shape, 0.09, 0.22, silicon)], m.ports, silica, below=[(0.09, silicon), (0, silica)])

f = m.fields(m.solve(1.55, currents=True), z=0.0)                  # f.E, f.H on the points f.x, f.y, for 1 W
```

![Field of a ring resonator](docs/img/photonic_fields.png)

*`examples/photonic_fields.py`: ring with a radius of 2.5 µm at 1546.65 nm, in the middle of the silicon. The field takes 3 s after the solution.*

- **Mesh:** square cells of about a quarter of the wavelength in the core with quadratic functions, and two or three polynomials
  over the height. Cells that a curved or slanted wall cuts are integrated over their filled part.
- **Ports** launch and receive the guided modes of the discretised waveguide. The model continues the guides outwards and absorbs
  the light there. A straight guide transmits 1.0000 and reflects −64 dB.
- **Solver:** recursive skeletonisation, a direct solver, as preconditioner of GMRES: 4 to 10 steps, also on a resonance.
- **Sweep:** all wavelengths are solved in one space of 100 to 300 vectors. The matrix is computed at 4 to 9 frequencies. The sweep
  ends when new vectors change no S-parameter by more than 0.001. On a resonance of 0.1 nm it is within 0.001 of a direct solution.
- **Layers** outside the cladding reflect light back to the cores and take the light that leaks into the substrate. The imaginary part of
  the propagation constant is that leakage.
- `guide_modes` gives the effective indices of a cross-section alone.

Silicon, 220 nm high, in silica at 1550 nm, on 4 cores. FEM and FDTD (MEEP) are the values of Hertzon's `docs/PHOTONICS.md`:

| | MoM | 3D FEM | FDTD | MoM: time, memory | FEM: time, memory |
|---|---|---|---|---|---|
| Strip 500 nm, effective index | 2.4466 | 2.4473 | | 0.3 s | |
| Strip of 40 µm | | | | 10 s, 0.6 GB | 55 s, 7.1 GB |
| Bend, radius 1 µm | 0.44 dB | 0.45 dB | 0.42 dB | | |
| Bend, radius 2 µm | 0.075 dB | 0.074 dB | 0.067 dB | 8 s, 0.7 GB | |
| Coupler of 3 µm, through / cross | −2.67 / −3.69 dB | −2.77 / −3.62 dB | −2.65 / −3.70 dB | 19 s, 1.1 GB | |
| Ring, radius 2.5 µm, 1500 to 1600 nm | 1511.9, 1546.7, 1583.1 nm | 1511.3, 1546.3, 1582.9 nm | | 131 s, 4.0 GB | 390 s, 4 GB |
| Ring, radius 5 µm, one wavelength | | | | 35 to 40 s, 1.6 GB | 80 to 90 s, 12 GB |
| Taper, 500 nm to 1 µm over 2 µm, transmission | −0.010 dB | −0.010 dB | | | |
| Y splitter of 2 µm with bent arms, each output | −3.13 dB | −3.12 dB | | | |
| MMI of 1.5 x 2 µm, each output | −3.37 dB | −3.36 dB | | | |
| MMI, reflection S11 | 0.053 | 0.069 | | | |
| Grating of 20 periods, 1510 nm, reflection S11 / transmission S21 | 0.395 / 0.913 | 0.403 / 0.910 | | | |

The resonances of a ring move up with finer meshes in both methods, towards about 1512.5 nm for the first one of the ring with
2.5 µm: MoM 1511.9 nm with the default cells of 113 nm and 1512.3 nm with 75 nm, FEM 1511.3 nm with edges of 90 nm in the core and
1512.0 nm with 72 nm. Small reflections differ most: 0.063 against 0.089 for a grating that hardly reflects.

The times were measured on different machines of the same kind, so they show the order of magnitude. `validation/photonics` has the
scripts.

Substrate and air (`validation/photonics/layers.py`), strip of 500 nm x 220 nm against the 2D mode solver femwell and the 3D FEM:

| | MoM | Reference |
|---|---|---|
| Leakage, in glass, substrate 0.5 µm below the core | 28.4 dB/cm | 28.5 dB/cm |
| Leakage, on glass in air, substrate 0.5 µm below | 38.6 dB/cm | 38.5 dB/cm |
| Leakage, on glass in air, substrate 1 µm below | 0.015 dB/cm | 0.013 dB/cm |
| Index, on glass in air | 2.3851 | 2.3864 |
| Bend, radius 1 µm, in glass, substrate 0.5 µm below | 0.446 dB | 0.455 dB |
| Bend, radius 1 µm, on glass in air | 0.157 dB | 0.160 dB |

A substrate or air at a distance costs about 15 % more time. A strip that touches the air or the glass needs about twice the unknowns and three to
six times the time.

Ribs and silicon nitride (`validation/photonics/ribs_nitride.py`):

| | MoM | Reference |
|---|---|---|
| Rib 500 nm x 220 nm on a slab of 90 nm, index | 2.5684 | 2.5693 |
| Rib, bend with a radius of 1 µm | 7.71 dB | 7.87 to 7.94 dB |
| Rib, bend with a radius of 2 µm | 2.87 dB | 2.97 dB |
| Nitride 1 µm x 400 nm, bend with a radius of 4 µm | 4.99 dB | 5.05 dB |
| Nitride, MMI 1 x 2 with outputs that move apart, each output | −3.43 dB | −3.43 / −3.45 dB |

**Limits:** the cores lie in one cladding between flat layers (a core cannot cross an interface), vertical side walls, waveguides along x or y at the ports,
no far field. Fields are
computed in horizontal planes in the cladding and the cores, not inside other layers. The slab of a rib has no edges; a slab with edges can
be a second core layer, which is slow. Guides that run side by side at the ports must be far enough apart not to couple, since they
are continued outwards: nitride guides 0.7 µm apart change S by 0.15 dB. Walls that
do not follow the grid add a loss of about 1.5 dB/cm, so the small leakage of curved guides cannot be read from S.

## Installation

```bash
pip install -e .            # numpy, scipy, numba, threadpoolctl, psutil, shapely, gmsh<5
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
print(info["unknowns"], "unknowns")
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
1,800 unknowns and takes just over a second, so the whole study runs in 11 s on four CPU cores. The best inset (9 mm)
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

The substrate and the ground are infinite here. A real board of finite size shifts the resonance, radiates into the
lower half space and changes the pattern near the horizon: `BoardModel` computes that, see the next section.

## Boards that end at their edge

`BoardModel` solves metal on a dielectric board of any outline with one or more layers. A ground is as large as it is
drawn, on any interface, or there is none at all: antennas on small boards, inverted-F antennas beside the ground, lines
over slots, boards with inner ground planes. The metal may
also be larger than the dielectric.

```python
import numpy as np
from shapely.geometry import box
from hertzon_mom import BoardModel

board = box(0, 0, 30e-3, 45e-3)
ground = box(0, 0, 30e-3, 40e-3)                       # the antenna sits beside the ground, 1 mm from the edge
arm = box(8.5e-3, 43.2e-3, 29e-3, 44e-3)
short = box(8.5e-3, 40e-3, 9.3e-3, 44e-3)
feed = box(11.3e-3, 40.5e-3, 12.1e-3, 43.2e-3)
geo = dict(h=1.6e-3, board=board, polys=[ground, arm, short, feed],
           ports=[dict(name="1", ref=[11.7e-3, 40e-3], dir=[0, 1], width=0.8e-3, gap=0.5e-3)])

r = BoardModel(geo, eps_r=4.4, tand=0.02, sigma=5.8e7).sweep(np.linspace(2e9, 3e9, 201))
k = abs(r.s[:, 0, 0]).argmin()
print(r.f[k], r.balance["radiated"][k, 0], r.balance["copper"][k, 0], r.balance["substrate"][k, 0])
print(r.antenna_parameters(k)["max_gain_dBi"])
r.currents(k, port=0)                                  # current density on the triangles
r.far_field(k, theta=np.radians([0, 90]), phi=0.0)     # E_theta, E_phi times the distance for 1 W
r.magnetic_field(k, [[15e-3, 20e-3, 6.6e-3]])          # H in A/m 5 mm above the board for 1 W
```

`python examples/finite_board.py` computes the two antennas of the picture above and compares them with 3D FEM.

**How it works.** The Green's functions are those of the infinite layers without a ground plane, so a ground is a sheet
of metal like any other and may have any shape. Around the board, a ring of polarisation currents cancels the layers that
go on there, which leaves a board that ends at its edge. Only the metal and the ring carry unknowns: there is no mesh
in the substrate or in the air. The matrix is symmetric, and one half of it is filled at four frequencies in one pass
(f · Z(f) is cubic in between). One factorisation L·Lᵀ in single precision serves the whole band as preconditioner of a
reduced basis, for all ports at once. A band is about 1.3 GHz wide on a board of 40 mm and 0.75 GHz on one of 100 mm; wider
sweeps are split.

**Low frequencies.** The magnetic field of a current in a closed loop falls with the square of the frequency against the field
of the charges. In single precision it drowns in the rounding errors, and until version 0.3.3 the results of antennas with a
shorted arm, loops and lines were wrong below about 100 MHz. A sweep that starts lower than about 0.7 GHz (board of 30 × 45 mm)
now begins with a band from zero on. The currents that leave charges on the metal and those in closed loops are separate
unknowns there, each with its own power of the frequency, and the resistance of the metal is a term of its own. The iteration
starts from the direct currents in the metal, so that the milliohms of a trace are right at any tolerance. S agrees with a dense
solution of the same matrix within 2e-4 from 1 kHz on. A ring of copper, 1 mm wide with a diameter of 20 mm, has 49.2 nH and
31.5 mΩ at 1 kHz (by formula, for a current spread evenly, 48.8 nH and 31.0 mΩ) and 48.0 nH at 30 MHz (47.4 nH for a current that
crowds at the edges), a printed coil with four turns on 40 × 40 mm 1.157 µH at 13.56 MHz (1.143 µH). The band takes 0.1 to 0.5 s
on such boards.

**Vias.** The current density around a via falls with the distance from it, which would take many small triangles on every
layer that the via passes. Large triangles that meet in the centre of the via surround it instead. They have the usual
functions between the vias, the exact current around a via for what flows into it, and a web of small triangles only for the
integrals. The metal of an inverted-F antenna on four copper layers with 8 vias has 3,100 unknowns this way instead of 7,000.
The error against a much finer mesh is not larger: 0.003 in S on average over 23 random boards with vias.

On a board much thinner than the triangles (less than 1/330 of the wavelength in the substrate, 0.2 mm at 2.4 GHz) the two
faces share one mesh. Their currents nearly cancel, and with different triangles on the two faces the rest that is left over
would store more energy than the board: a patch on 0.1 mm came out 1.6 % too low in frequency before version 0.2.2.

**Power balance.** `r.balance` has the parts of the offered power that are radiated, lost in copper, lost in the
substrate, reflected and passed to other ports. The radiated power comes from the far field of all currents including the
polarisation of the board, the copper loss from the currents with their growth towards the metal edges.

**Magnetic field around the board.** The currents that radiate, those in the metal and the polarisation of the board, give the
field at any point outside, with all terms of the near field. It needs no grid in the air and works from the stored sources of
a sweep. On the axis of a printed loop it agrees with the law of Biot and Savart within 1 %, far away with the far field
within 2 %. For a power board of 60 × 40 mm with 16 vias at 1 GHz, a 3D FEM with 5 mm elements around the board has the same field
within 10 % (rms over the board) 20 mm above and below it, where the FEM is smooth. Keep a distance of at least half a
triangle from the metal.

**Boards with all their copper.** The copper of a real board, from a layout program, has thousands of short edges: pads, the
clearances around vias, thermal reliefs. With `mesh_level="coarse"` the mesh does not follow all of them. It is meant for what
such a board radiates and for the inductance of its loops, which depend little on them, and not for antennas or filters.
Notches and holes narrower than 0.5 mm at the ports and 2 mm far from them are closed, but slots stay open however narrow they
are, and pieces of metal stay apart from each other and from the vias that pass through them. Metal that no port reaches is
left out if it is short against the wavelength. The triangles are small at the ports and grow with the distance from them.
`BoardModel.layout.notes` says what was changed, and there are two more steps with larger triangles for boards with more than
18,000 unknowns or a computer with little memory. A motor controller of 38 × 65 mm with four layers of copper and 18 ports has 17,000
unknowns and takes 5 minutes and 10 GB for 30 MHz to 1 GHz.

Compared with `fast` for a loop over a plane, 20 × 14 mm on 0.3 mm: the inductance is within 5 % and the largest field within
0.2 dB. With a slit of 0.3 to 5 mm in the plane below the loop both come out too high: up to 300 MHz the inductance by 6 to 10 %
and the field by 0.6 to 1.5 dB, at 1 GHz by up to 18 % and 2 dB. The capacitance of a patch is about 5 % too low.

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

All lengths are in metres, and the polygons are GeoJSON (in Python also shapely objects). A port sits on the board edge at `ref`. `axis` is the
direction of the line, and `width` is the line width. An optional `"dir": [dx, dy]` (any direction in the plane) gives the
outward direction of the port explicitly, for a port that is not on the outer edge of the layout. The solver adds a feed line outside the board, and the
reference plane stays at `ref`. `tools/extract_hertzon.py` converts a planar Hertzon design (`.hzn`) into this
format.

With an outline `"board"` the dictionary describes a board of finite size, and `sweep` and the command line solve it with
`BoardModel`:

```json
{
  "h": 0.0016,
  "board": { "type": "Polygon", "coordinates": [[[x, y], ...]] },
  "polys": [ ... ],
  "ground": [ ... ],
  "vias": [ { "x": 0.015, "y": 0.012, "r": 0.0002 } ],
  "ports": [ { "name": "1", "ref": [x, y], "width": 0.003, "dir": [0, -1] },
             { "name": "2", "ref": [x, y], "width": 0.0008, "dir": [0, 1], "gap": 0.0005, "layer": "top" } ]
}
```

`polys` is the metal on top, `ground` the metal on the bottom. A port without `gap` goes from the ground up to the line on
top at `ref`, the middle of the end of the line; `dir` points out of the line. A port with `gap` lies in the metal of
one face: `ref` is the middle of its edge on the reference side and `dir` points across the gap to the driven metal. Vias
connect the two faces.

A board with several layers has them under `"layers"`, from the bottom up, and its metal by interface, numbered from 0 for
the underside to the number of layers for the top. Vias and ports from a ground to a line go `"from"` one interface `"to"`
another (by default from 0 to the top), and a port across a gap has its interface as `"layer"`. A via connects all metal
that it touches on its way; where it shall not, draw a hole around it.

```json
{
  "layers": [ { "h": 0.000508, "er": 3.55, "tand": 0.0027 }, { "h": 0.0016, "er": 2.2, "tand": 0.0009 } ],
  "board": { "type": "Polygon", "coordinates": [[[x, y], ...]] },
  "metal": { "0": [ line ], "1": [ ground with a slot ], "2": [ patch ] },
  "vias": [ { "x": 0.015, "y": 0.012, "r": 0.0002, "from": 0, "to": 1 } ],
  "ports": [ { "name": "1", "ref": [x, y], "width": 0.00113, "dir": [0, -1], "from": 1, "to": 0 } ]
}
```

## Validation against 3D FEM

### Boards of finite size

Antennas on 1.6 mm FR4 (ε_r 4.4, tan δ 0.02) with 35 µm copper and a lumped port, 201 frequencies including the power
balance, on four cores of a cloud computer. The ground covers the whole board under the patches and ends beside the
inverted-F antenna. *FEM* is the adaptive 3D FEM of Hertzon 0.5 with ΔS = 0.02; its time is that of the whole analysis,
the time of the MoM that of the sweep. *Fine FEM* is a mesh refined far beyond that, with 87,000 to 126,000 tetrahedra:

| Antenna | Unknowns | Time, MoM / FEM | Resonance, MoM / FEM / fine FEM | Largest difference of S11 from the fine FEM | Radiation efficiency at 2.45 GHz, MoM / FEM / fine FEM |
|---|---|---|---|---|---|
| Patch, board 40 × 40 mm | 2,562 | 0.5 / 46 s | 2.439 / 2.432 / 2.435 GHz | 0.07 | 54.1 / 52.4 / 52.4 % |
| Patch, board 60 × 60 mm | 2,124 | 0.4 / 45 s | 2.473 / 2.466 / 2.469 GHz | 0.06 | 47.1 / 46.8 / 47.0 % |
| Patch, substrate 40 × 40 mm on a ground of 60 × 60 mm | 2,745 | 0.5 / 54 s | 2.475 / 2.467 / 2.470 GHz | 0.07 | 48.4 / 47.8 / 48.2 % |
| Inverted-F antenna 1 mm from the edge of 30 × 45 mm | 1,223 | 0.2 / 22 s | 2.444 / 2.454 / 2.450 GHz | 0.08 | 89.1 / 90.3 / 90.3 % |

With an infinite board the resonance of the first patch comes out at 2.476 GHz. The far field of all four antennas, E_θ
and E_φ, lies within 2 % of its peak from that of the FEM in every direction, also below the board and along it. The
conductor loss of microstrip lines, strip and ground together, is 3 to 12 % above the exact static solution (four lines
on substrates of 0.25 to 1.6 mm).

### Boards with several layers

A patch fed through a slot (line on the underside of 0.508 mm, slotted ground, patch on 1.6 mm above it, board 50 × 50 mm) and
an inverted-F antenna on a board of four metal layers (30 × 45 mm, 0.2 + 1.1 + 0.2 mm, ground on all layers, joined by vias).
The FEM is that of Hertzon at ΔS = 0.02 to 0.09, the fine FEM has 58,000 and 124,000 tetrahedra:

| Antenna | Unknowns | Time, MoM / FEM | Best match, MoM / FEM / fine FEM | Largest difference of S11 from the fine FEM | Radiation efficiency, MoM / fine FEM |
|---|---|---|---|---|---|
| Patch over a slot, 4.2–5.6 GHz | 3,502 | 1 / 40 s | 4.585 / 4.501 / 4.585 GHz | 0.09 | 89.7 / 90.4 % at 4.9 GHz |
| Inverted-F, four layers, 2–3 GHz | 5,158 | 3 / 138 s | 2.398 / 2.405 / 2.405 GHz | 0.07 | 87.9 / 88.5 % at 2.4 GHz |

The slot is hard for the FEM: its adaptive result at ΔS = 0.09 is up to 0.25 away from that of the fine mesh, which had small
tetrahedra at the slot from the start.

A via that takes a line from the top through two grounds to the underside (14 × 8 mm, 0.25 + 0.8 + 0.25 mm) has S11 and S21 within
0.05 of the FEM (81,977 tetrahedra) from 3 to 3.75 GHz. Above that the two grounds resonate, see [Limitations](#limitations).

### Filters and a thin patch, with both models

Three layouts from Hertzon with one dielectric layer. The infinite `Model` and the `BoardModel`, which ends at the edge
of the board like the 3D FEM, are compared with Hertzon's adaptive 3D FEM (materials and layout are the same). Sweeps
with 201 points on four cores of a cloud computer, run with `python examples/run_examples.py both all`. The band is
taken 3 dB below its maximum; in brackets the deviation of its lower and upper edge from the FEM, then the insertion
loss:

| Layout | Model | Mesh | Unknowns | Time | Result |
|---|---|---|---|---|---|
| Patch, 0.25 mm FR4 | `Model` | fast | 2,771 | 1.8 s | 2.548 GHz |
|  | `BoardModel` | fast | 3,379 | 1.3 s | 2.548 GHz |
| Edge-coupled filter, 0.508 mm | `Model` | fast | 2,517 | 2.0 s | 4.773–5.106 GHz (−0.2 % / −0.7 %), 1.85 dB |
|  | `Model` | accurate | 5,767 | 5.2 s | 4.771–5.118 GHz (−0.3 % / −0.5 %), 1.78 dB |
|  | `BoardModel` | fast | 3,230 | 1.9 s | 4.788–5.140 GHz (+0.1 % / −0.1 %), 1.84 dB |
|  | `BoardModel` | accurate | 5,242 | 4.3 s | 4.782–5.132 GHz (0.0 % / −0.2 %), 1.81 dB |
| Hairpin filter, 0.508 mm | `Model` | fast | 2,869 | 1.5 s | 2.362–2.616 GHz (−0.5 % / −2.3 %), 1.43 dB |
|  | `Model` | accurate | 7,876 | 7.0 s | 2.361–2.635 GHz (−0.6 % / −1.5 %), 1.38 dB |
|  | `BoardModel` | fast | 2,673 | 0.4 s | 2.351–2.632 GHz (−1.0 % / −1.7 %), 1.30 dB |
|  | `BoardModel` | accurate | 3,383 | 0.6 s | 2.356–2.638 GHz (−0.8 % / −1.4 %), 1.28 dB |

The 3D FEM gives 2.548 GHz for the patch (111 s), 4.783–5.144 GHz and 1.82 dB for the edge-coupled filter (435 s). For
the hairpin filter it gives 2.394–2.700 GHz and 1.14 dB (392 s), and 2.375–2.676 GHz on the finest mesh that fits into
15 GB, the reference of the table.

The board with its edge is the closer model here: clearly for the edge-coupled filter, where the largest difference of
|S21| from the FEM is 0.04 instead of 0.23, and slightly for the hairpin filter. The MoM itself has
converged here: a global refinement of the infinite model up to 20,000 unknowns moves the band edges by less than 0.2 %
from the `accurate` result. The remaining difference on the hairpin filter is still open. Its FEM reference has not
fully converged either and keeps moving towards the MoM as its mesh is refined.

**Two metal layers.** Two cases on a 2 × 0.508 mm stack (ε_r 3.66), compared with adaptive FEM converged to
ΔS < 0.005 (about 50,000–70,000 tetrahedra):

| Case | MoM unknowns | MoM time | MoM notch | FEM notch | FEM time |
|---|---|---|---|---|---|
| A: half-wave resonator on the inner layer crossing under the top line | 1,026 | 4 s | 5.510 GHz | 5.550 GHz (−0.7 %) | 527 s |
| B: via from the top line to an open stub on the inner layer | 1,343 | 4 s | 4.040 GHz | 4.075 GHz (−0.9 %) | 338 s |

A four times finer MoM mesh gives the same notches, so the MoM has converged. The FEM model has a finite board
(30 mm wide) and lumped ports, which explains part of the remaining offset.

**Stripline.** The same stack with a top ground plane: a 0.55 mm strip on the inner layer with an 8 mm open stub
and a 10 mm stub shorted to the bottom ground through a via. The FEM uses wave ports in short shielded feeds
(a lumped port in a stripline drives the parallel-plate mode and loses most of the power to the absorbing
sides). The open-stub notch is at 4.825 GHz in the MoM (6,161 unknowns, 23 s) and at 4.877 GHz in the FEM
(146,000 tetrahedra, 627 s), −1.1 %. Both lose 13–19 % of the power in 4.5–5.1 GHz, almost all of it to
parallel-plate radiation from the via (MoM 0.81–0.86 against FEM 0.83–0.89 for |S11|² + |S21|²); without the
via radiation term the MoM kept 0.96.

![Two metal layers against FEM](docs/img/multilayer_vs_fem.png)

Against a direct solution at single frequencies the sweep agrees to better than 1e-4 in S on 18 filters, couplers, feed
networks and antennas with 600 to 8,900 unknowns (`tests/test_sweep.py` and `tests/test_bands.py` check it on small ones).

### GPU (infinite model)

On a Threadripper PRO 5965WX (24 cores) with an RTX 2080 Ti, with version 0.2, whose sweeps needed 6 to 12
factorisations. Since version 0.3.1 it is one per band, so the GPU matters less:

| Unknowns | CPU | GPU |
|---|---|---|
| 13,659 (hairpin, fine mesh, whole sweep) | 70 s | 38 s |
| 12,094 (edge filter, fine mesh, whole sweep) | 107 s | 41 s |
| 15,000 (single dense solve, CPU complex128 vs GPU complex64 + refinement) | 13.5 s | 1.7 s |

Below about 5,000 unknowns the GPU gains little, because filling the matrix dominates.

## Limitations

Boards of finite size (`BoardModel`):

- All layers have the outline of the board, which must be thin compared with the wavelength: the field in the ring around
  the board is taken as constant over the thickness of all layers.
- Where two planes both end at the edge of the board, the resonances of the space between them come out up to 1 % too low.
  Planes of 14 × 8 mm on 0.8 mm, joined by two vias, have it at 4.163 GHz (FEM 4.193 GHz), between two more layers at
  4.147 GHz (4.180 GHz); with the planes 0.2 mm inside the edge at 4.098 (4.108) and 4.056 GHz (4.065 GHz), 3 mm inside at
  4.070 (4.074) and 3.986 GHz (3.983 GHz). Until version 0.3.1 the error was up to 3 %: the current in the layers around the
  board now differs from layer to layer in a narrow strip along such edges, which takes about 10 % more unknowns there.
- Ports are lumped, without a feed line that is taken out of the result. Vias are ideal conductors.
- S11 of the antennas above is within 0.09 of the fine FEM over the whole band, resonances within about 0.3 %. `mesh_level="accurate"`
  changes S11 by about 0.02. Without loss, the radiated power is within 1 % of the accepted power.
- The loss in the metal is that of a current that crowds at the edges of a trace. For a line over a ground it is within about
  10 % of a calculation with the current resolved over the cross-section, from 1 kHz to 30 MHz. For a trace far from all other
  metal, such as a ring, it is right up to 3 MHz and 12 to 18 % too low between 10 and 30 MHz.
- `BoardSweep.error` estimates the error of S from the iteration and from the matrix in single precision, and the log of a sweep
  says where it is larger than 0.005. It does not contain the error of the mesh.
- Memory grows with N²: 5,000 unknowns need 0.7 GB, 10,000 need 2.7 GB. With the loss in the copper of planes that lie close to
  each other it is up to a third more.

Infinite model (`Model`):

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
- The substrate and the ground plane are laterally infinite. For antennas at the board edge and finite ground planes use
  `BoardModel`.
- Enclosures and dielectric bodies outside the layer stack cannot be modelled. Use 3D FEM for those.
- Ports are lumped edge ports with a fixed 50 Ω renormalisation via the closed-form line impedance.
- Memory grows with N². With five terms of the polynomial in RAM, 13,000 unknowns need about 10 GB.

## Layout

```
hertzon_mom/
  greens.py     grounded-slab Green's functions (image series + Sommerfeld remainder)
  stack.py      multilayer stack: transmission-line Green's functions, static image series, tabulation
  integrals.py  analytic triangle potentials, numba matrix fill, near-pair precomputation
  mesh.py       gmsh triangulation, feed lines, delta gaps, slot refinement, RWG bookkeeping
  symsolve.py   complex symmetric L·Lᵀ factorisation in single precision
  solver.py     Model, port wave fit, GPU/CPU solve of single frequencies
  bands.py      frequency sweep: polynomial of the matrix, one factorisation and one basis for a whole band
  farfield.py   radiation pattern, gain, directivity and efficiency
  currents.py   surface current density, via currents, plot and VTK export
  nearfield.py  E and H fields in and above the board (spectral domain, FFT)
  io.py         geometry loader, Touchstone writer, one-call sweep
  boardmodel.py BoardModel: boards of finite size, sweep, power balance, currents, far field
  boardmesh.py  their mesh: rows along the metal edges, ring around the board, ports and vias
  boardcoarse.py  their mesh with large triangles for boards with all the copper of a layout
  boardkernels.py  their Green's functions: layers with air on both sides, tables over the distance
  board.py      their solver: matrix, reduced basis, radiated power, losses
  boardfill.py  their matrix fill (numba)
  boardnear.py  magnetic field around them from the radiating sources
  simd.py       vector types, pointers and atomic counters for numba
  cli.py        command line
examples/       geometries, FEM reference data, run_examples.py, patch_antenna.py, finite_board.py
tools/          extract_hertzon.py (Hertzon .hzn -> geometry JSON)
tests/          pytest
```

Run the tests with `pytest`. They take about five minutes.

## License

GPL-2.0-or-later, like Hertzon. See [LICENSE](LICENSE).
