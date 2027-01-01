"""Command line: hertzon-mom GEOMETRY.json --er 3.66 --tand 0.0037 --fmin 2e9 --fmax 3e9 [--sigma 5.8e7] [--mesh accurate]"""
import argparse
import time


def main(argv=None):
    from .io import sweep, write_touchstone
    p = argparse.ArgumentParser(prog='hertzon-mom', description=__doc__)
    p.add_argument('geometry')
    p.add_argument('--er', type=float, help="relative permittivity of the substrate (not with 'layers' in the geometry)")
    p.add_argument('--tand', type=float, default=0.0, help='loss tangent')
    p.add_argument('--sigma', type=float, default=None, help='metal conductivity in S/m (omit for PEC)')
    p.add_argument('--fmin', type=float, required=True)
    p.add_argument('--fmax', type=float, required=True)
    p.add_argument('--points', type=int, default=201)
    p.add_argument('--mesh', choices=['fast', 'accurate', 'coarse'], default='fast',
                   help='coarse: for boards with an outline and the copper of a whole layout')
    p.add_argument('--device', choices=['auto', 'cpu', 'gpu'], default='auto')
    p.add_argument('--out', default=None, help='Touchstone output (default: GEOMETRY.sNp)')
    a = p.parse_args(argv)
    t = time.time()
    gpu = None if a.device == 'auto' else a.device == 'gpu'
    f, S, info = sweep(a.geometry, a.er, a.tand, a.fmin, a.fmax, sigma=a.sigma, mesh_level=a.mesh,
                       npoints=a.points, gpu=gpu, log=print)
    out = a.out or a.geometry.rsplit('.', 1)[0] + f'.s{S.shape[1]}p'
    write_touchstone(out, f, S)
    print(f"{info['unknowns']} unknowns, {time.time() - t:.1f} s -> {out}")


if __name__ == '__main__':
    main()
