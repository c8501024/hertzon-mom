"""Photonics: the kernel against direct integration, modes and components against FEM and FDTD (see validation/photonics)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from hertzon_mom.photonics import Layer, PhotonicModel, Port, guide_modes, silica, silicon
from hertzon_mom.photonics.kernel import Kernel, bases, poly


def test_kernel_against_direct_integration():
    h, d, k = (-0.11, 0.11), 0.1, 5.85
    funcs = bases([h], (0, 1, 2), None, 2)
    T = Kernel(d, [h], funcs, k).table(8, 8)
    u, w = np.polynomial.legendre.leggauss(5)
    z, wz = np.polynomial.legendre.leggauss(7)
    plane = np.array([np.outer(poly(u / 2, -.5, .5, f.px) * w, poly(u / 2, -.5, .5, f.py) * w) for f in funcs]) * d / 4
    height = np.array([poly(z * .11, *h, f.order) for f in funcs]) * wz * .11
    B = np.einsum("fij,fk->fijk", plane, height).reshape(len(funcs), -1)
    X = np.stack(np.meshgrid(u * d / 2, u * d / 2, z * .11, indexing="ij"), -1).reshape(-1, 3)
    comp = np.array([f.comp for f in funcs])
    for m, n in ((5, 3), (0, 6)):
        R = X[:, None] - X[None] + [m * d, n * d, 0]
        r = np.linalg.norm(R, axis=-1)
        g, R = np.exp(-1j * k * r) / (4 * np.pi * r) * k ** 2, R / r[..., None]
        a, b = g * (1 - 1j / (k * r) - 1 / (k * r) ** 2), -g * (1 - 3j / (k * r) - 3 / (k * r) ** 2)
        for p in range(3):
            for q in range(3):
                ref = B[comp == p] @ ((p == q) * a + b * R[..., p] * R[..., q]) @ B[comp == q].T
                assert np.abs(T[np.ix_(comp == p, comp == q)][:, :, m, n] - ref).max() < 1e-7


def test_static_self_term():
    """The depolarisation factors of a cell add up to one for every polynomial."""
    funcs = bases([(-.11, .11)], (0, 1, 2), None, 1)
    diag = Kernel(.1, [(-.11, .11)], funcs, 1e-6).table(2, 2)[:, :, 0, 0].diagonal().real
    total = {}
    for f, v in zip(funcs, diag):
        total.setdefault((f.order, f.px, f.py), []).append(v)
    for v in total.values():
        assert sum(v) == pytest.approx(-1, abs=1e-9)


@pytest.mark.parametrize("width, height, n, lam, pol, ref", [
    (0.5, 0.22, 3.4777, 1.55, "TE", 2.4473), (0.4, 0.22, 3.5039, 1.31, "TE", 2.5621),
    (1.0, 0.4, 1.9963, 1.55, "TE", 1.6380), (1.0, 0.4, 1.9963, 1.55, "TM", 1.5671)])
def test_index(width, height, n, lam, pol, ref):
    """Effective index against the mode solver femwell."""
    mode, = guide_modes([[(0, width)]], [(-height / 2, height / 2)], n, silica(lam), lam, polarisation=pol)
    assert mode.beta.real * lam / (2 * np.pi) == pytest.approx(ref, abs=1.5e-3)
    assert abs(mode.beta.imag) < 1e-3


def straight(layers, **kw):
    return PhotonicModel(layers, [Port(0, 0, "-x"), Port(2, 0, "+x")], 1.444, **kw)


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_straight_guide(pol):
    r = straight([Layer(box(0, -.25, 2, .25), -.11, .11, 3.4777)], polarisation=pol, cell=0.125).solve(1.55)
    phase = np.exp(-2j * np.pi / 1.55 * r.neff[0].real * 2)
    assert abs(r.S[1, 0] - phase) < 3e-3
    assert np.abs(r.S.diagonal()).max() < 3e-3
    assert r.S[1, 0] == pytest.approx(r.S[0, 1], abs=1e-4)


def test_two_layers_are_one():
    """The strip of 220 nm made of two layers of 110 nm."""
    core = box(0, -.25, 2, .25)
    r = straight([Layer(core, -.11, 0, 3.4777), Layer(core, 0, .11, 3.4777)], cell=0.17, heights=(0, 1, 2)).solve(1.55)
    assert r.neff[0].real == pytest.approx(2.447, abs=5e-3)
    assert abs(abs(r.S[1, 0]) - 1) < 3e-3


def bend(radius, w=0.5, s=0.4):
    a = np.linspace(np.pi, np.pi / 2, 100)
    e = np.stack([np.cos(a), np.sin(a)], 1)
    arc = Polygon(np.concatenate([(radius + w / 2) * e, ((radius - w / 2) * e)[::-1]]) + [radius, s])
    shape = unary_union([box(-w / 2, 0, w / 2, s + 1e-6), arc, box(radius - 1e-6, s + radius - w / 2, radius + s, s + radius + w / 2)])
    return [Layer(shape, -.11, .11, silicon)], [Port(0, 0, "-y"), Port(radius + s, s + radius, "+x")]


def test_bend_and_sweep():
    """Loss of a bend with a radius of 1 um: FEM 0.45 dB, FDTD 0.42 dB. The sweep gives the values of single wavelengths."""
    m = PhotonicModel(*bend(1.0), silica, cell=0.125)
    r = m.solve(1.55)
    assert -20 * np.log10(abs(r.S[1, 0])) == pytest.approx(0.44, abs=0.03)
    assert abs(r.S[0, 0]) < 3e-3
    S, neff, info = m.sweep([1.54, 1.55, 1.56])
    assert info["converged"]
    assert np.abs(S[1] - r.S).max() < 2e-3
    assert neff[1, 0] == pytest.approx(r.neff[0], abs=1e-4)


def test_sweep_at_a_narrow_resonance():
    """A weakly coupled ring, 1.5 um: the sweep must not stop before it has the height of the resonance."""
    from shapely.geometry import Point
    disc = Point(0, 0).buffer(1.725, 64).difference(Point(0, 0).buffer(1.275, 64))
    guide = box(-2.4, -2.6, -1.95, 2.6)
    m = PhotonicModel([Layer(unary_union([disc, guide]), -.11, .11, silicon)], [Port(-2.175, -2.6, "-y", .8), Port(-2.175, 2.6, "+y", .8)],
                      silica, cell=0.15)
    lam = np.linspace(1.5, 1.6, 401)
    S, _, info = m.sweep(lam)
    i = np.abs(S[:, 1, 0]).argmin()
    assert info["converged"] and np.abs(S[i, 1, 0]) < 0.9
    assert np.abs(S[i] - m.solve(lam[i]).S).max() < 3e-3
    assert (np.abs(S) ** 2).sum(1).max() < 1.003


def test_grating_against_fem():
    """20 periods of 320 nm, 500 and 400 nm wide, at 1510 nm: FEM |S11| 0.403, |S21| 0.910."""
    teeth = [box(.5 + .32 * i, -.25, .66 + .32 * i, .25) for i in range(20)]
    shape = unary_union([box(0, -.25, .5, .25), *teeth, box(.5, -.2, 6.9, .2), box(6.9, -.25, 7.4, .25)])
    r = PhotonicModel([Layer(shape, -.11, .11, 3.4777)], [Port(0, 0, "-x", .7), Port(7.4, 0, "+x", .7)], 1.444, cell=0.1).solve(1.51)
    assert abs(r.S[0, 0]) == pytest.approx(0.403, abs=0.02)
    assert abs(r.S[1, 0]) == pytest.approx(0.910, abs=0.01)


def test_reflection_of_a_mirror():
    """Layers with a huge index act like image charges, which the kernel computes in another way; also with a second interface."""
    from hertzon_mom.photonics import stack
    h, k0 = [(-.11, .11)], 2 * np.pi / 1.55
    funcs = bases(h, (0, 1, 2), None, 2)
    for z, name in ((-.5, "below"), (.6, "above")):
        ker = stack.LayeredKernel(.1, h, funcs, k0, 1.444, **{name: stack.Side.of([(z, 1e5)], 1.55)})
        ref = stack._Image(.1, h, funcs, ker.k, z, -1.0).table(12, 30)
        assert np.abs(ker.reflected(12, 30) - ref).max() < 1e-6 < 1e-3 < np.abs(ref).max()


def test_close_interface(monkeypatch):
    """The same with and without separate image charges."""
    from hertzon_mom.photonics import stack
    h, funcs = [(-.11, .11)], bases([(-.11, .11)], (0, 1, 2), None, 2)
    sides = stack.Side.of([(-.35, silica), (-.9, silicon)], 1.55), stack.Side.of([(1.0, 1.0)], 1.55)
    with_image = stack.LayeredKernel(.1, h, funcs, 2 * np.pi / 1.55, 1.0, *sides)
    monkeypatch.setattr(stack, "NEAR", 0.0)
    without = stack.LayeredKernel(.1, h, funcs, 2 * np.pi / 1.55, 1.0, *sides)
    assert len(with_image.images) == 1 and not without.images
    a = with_image.images[0].table(15, 8) + with_image.reflected(15, 8)
    assert np.abs(a - without.reflected(15, 8)).max() < 1e-6


def test_leakage_into_the_substrate():
    """Strip of 500 nm, 0.5 um above silicon: 28.5 dB/cm with the mode solver femwell and an absorber in the substrate."""
    strip, core = [[(0, .5)]], [(-.11, .11)]
    loss = [-8.686e4 * guide_modes(strip, core, 3.4777, 1.444, 1.55, polarisation="TE", below=b, above=[(1.1, 1.0)])[0].beta.imag
            for b in ([(-.61, 3.4777)], [(-2.11, 3.4777)])]
    assert loss[0] == pytest.approx(28.5, rel=0.03)
    assert abs(loss[1]) < 0.02


def test_strip_on_glass_in_air():
    """Index against femwell, and the loss of a bend with a radius of 1 um against FEM (0.160 dB)."""
    layers, ports = bend(1.0)
    layers = [Layer(layers[0].shape, 0, .22, 3.4777)]
    m = PhotonicModel(layers, ports, 1.0, cell=0.125, below=[(0, 1.444), (-2, 3.4777)])
    r = m.solve(1.55)
    assert r.neff[0].real == pytest.approx(2.3864, abs=3e-3)
    assert -20 * np.log10(abs(r.S[1, 0])) == pytest.approx(0.160, abs=0.02)
    with pytest.raises(ValueError, match="must lie in the cladding"):
        PhotonicModel(layers, ports, 1.0, below=[(.1, 1.444)])


def test_sweep_with_layers():
    m = PhotonicModel(*bend(1.0), silica, cell=0.17, below=[(-.61, silicon)], above=[(.6, 1.0)])
    S, _, info = m.sweep([1.5, 1.55, 1.6])
    assert info["converged"]
    assert np.abs(S[1] - m.solve(1.55).S).max() < 1e-3


RIB = dict(below=[(.09, 3.4777), (0, 1.444)])         # slab of 90 nm on glass


def test_slab_mode_is_the_floor():
    """Light can escape into the slab beside a rib: index of its TE mode from the equation of the symmetric slab, 2.1044."""
    from hertzon_mom.photonics.stack import LayeredKernel, Side
    k0 = 2 * np.pi / 1.55
    ker = LayeredKernel(.1, [(.09, .22)], bases([(.09, .22)], (0,), None, 0), k0, 1.444, Side.of(RIB["below"], 1.55))
    assert ker.floor(3.4777 * k0) / k0 == pytest.approx(2.1044, abs=3e-3)


def test_rib():
    """Rib of 500 nm x 220 nm on a slab of 90 nm: femwell 2.5693."""
    mode, = guide_modes([[(0, .5)]], [(.09, .22)], 3.4777, 1.444, 1.55, **RIB)
    assert mode.beta.real * 1.55 / (2 * np.pi) == pytest.approx(2.5693, abs=2e-3)
    assert abs(mode.beta.imag) < 1e-5


def test_nitride_bend():
    """Silicon nitride, 1 um x 400 nm, radius 4 um: FEM 5.05 dB."""
    layers, _ = bend(4.0, w=1.0)
    m = PhotonicModel([Layer(layers[0].shape, -.2, .2, 1.9963)], [Port(0, 0, "-y", 1.4), Port(4.4, 4.4, "+x", 1.4)], 1.444)
    assert -20 * np.log10(abs(m.solve(1.55).S[1, 0])) == pytest.approx(5.0, abs=0.1)


@pytest.mark.parametrize("layers", [{}, dict(below=[(-.5, silicon)], above=[(.5, 1.0)])])
def test_fields(layers):
    """Ampere's view of Faraday's law: H from the numerical curl of E; and the power through a section is 1 W."""
    m = straight([Layer(box(0, -.25, 2, .25), -.11, .11, 3.4777)], cell=0.17, **layers)
    r = m.solve(1.55, currents=True)
    lo, f, hi = (m.fields(r, z) for z in (.295, .3, .305))
    dx, dy = (np.gradient(f.E, f.x[1] - f.x[0], axis=a) for a in (0, 1))
    dz = (hi.E - lo.E) / .01
    H = np.stack([dy[..., 2] - dz[..., 1], dz[..., 0] - dx[..., 2], dx[..., 1] - dy[..., 0]], -1) * 1j / (2 * np.pi / 1.55 * 376.73)
    part = np.s_[np.searchsorted(f.x, .5):np.searchsorted(f.x, 1.5), 3:-3]
    assert np.abs(H[part] - f.H[part]).max() < 0.1 * np.abs(f.H[part]).max()
    power = 0
    for a, b, n in ((-.49, -.11, 4), (-.11, .11, 4), (.11, .49, 4)):
        for t, w in zip(*np.polynomial.legendre.leggauss(n)):
            g = m.fields(r, (a + b) / 2 + (b - a) / 2 * t)
            power += w * (b - a) / 2 * g.poynting[np.searchsorted(g.x, 1.0), :, 0].sum() * (g.y[1] - g.y[0]) * 1e-12
    assert power == pytest.approx(1, abs=0.05)
    with pytest.raises(ValueError, match="currents=True"):
        m.fields(m.solve(1.55))


def test_factorisation_against_dense():
    m = PhotonicModel(*bend(1.0), silica, cell=0.17, order=1)
    sys = m.prepare(1.55)
    b = np.stack([v for _, vecs in m.port_modes(sys) for v in vecs], 1)
    apply, n = m.operator(sys), m.unknowns
    A = np.concatenate([apply(np.eye(n, dtype=np.complex64)[:, i:i + 400]) for i in range(0, n, 400)], 1)
    assert np.abs(A - A.T).max() < 1e-4
    x, approx = np.linalg.solve(A, b), m.factor(sys, dense=200).solve(b)
    assert np.linalg.norm(x - approx) < 0.05 * np.linalg.norm(x)
    assert np.abs(b.T @ x - m.solve(1.55).S).max() < 1e-4


def test_errors():
    core = [Layer(box(0, -.25, 2, .25), -.11, .11, 3.4777)]
    with pytest.raises(ValueError, match="No waveguide at the port"):
        PhotonicModel(core, [Port(0, 3, "-x")], 1.444)
    with pytest.raises(ValueError, match="guided mode"):
        PhotonicModel(core, [Port(0, 0, "-x", modes=9)], 1.444)


def test_space_of_the_sweep_stays_orthonormal():
    """Nearly equal solutions must not enter the space as rounding errors (a ring gave |S| > 10 that way)."""
    from hertzon_mom.photonics.sweep import _extend
    rng = np.random.default_rng(0)
    V = np.linalg.qr(rng.standard_normal((500, 20)) + 1j * rng.standard_normal((500, 20)))[0].astype(np.complex64)
    Z = V @ rng.standard_normal((20, 3)) + np.array([1e-4, 1e-9, 0]) * rng.standard_normal((500, 3))
    Q = _extend(V, Z.astype(np.complex64))
    both = np.concatenate([V, Q], 1)
    assert Q.shape[1] == 1
    assert np.abs(both.conj().T @ both - np.eye(21)).max() < 1e-5
