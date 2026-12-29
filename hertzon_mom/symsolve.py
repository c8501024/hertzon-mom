"""Factorisation of a complex symmetric matrix, A = L L^T (no conjugate), in single precision.

The Galerkin matrix is symmetric, so half the work of an LU is enough. There is no pivoting: the caller refines the
solution in double precision and falls back to a pivoted LU when that does not converge (solver._solve_mixed).
The recursion ends in small blocks (numba); everything else is trsm and syrk of the BLAS that scipy uses, called on
the matrix in place (the scipy.linalg.blas wrappers would copy every sub-block).
"""
import ctypes
import numba as nb
import numpy as np
from scipy.linalg import cython_blas

NB = 96


def _blas(name, nargs):
    cap = cython_blas.__pyx_capi__[name]
    get_name = ctypes.pythonapi.PyCapsule_GetName; get_name.restype = ctypes.c_char_p; get_name.argtypes = [ctypes.py_object]
    get = ctypes.pythonapi.PyCapsule_GetPointer; get.restype = ctypes.c_void_p; get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * nargs)(get(cap, get_name(cap)))


_trsm, _syrk = _blas('ctrsm', 11), _blas('csyrk', 10)
_ch = {c: ctypes.c_char(c.encode()) for c in 'LRTNU'}
_one, _mone = np.array([1], np.complex64), np.array([-1], np.complex64)


def _p(x):
    return ctypes.addressof(x)


@nb.njit(cache=True)
def _small(A):
    n = A.shape[0]
    for j in range(n):
        if A[j, j] == 0:
            A[j, j] = np.nan                  # no factor without pivoting: reported by SymFactor.ok
            return
        d = np.sqrt(A[j, j]); A[j, j] = d; d = 1 / d
        for i in range(j + 1, n):
            A[i, j] *= d
        for k in range(j + 1, n):
            c = A[k, j]
            for i in range(k, n):
                A[i, k] -= A[i, j] * c


def _factor(A, base, ld, i0, n):
    if n <= NB:
        _small(A[i0:i0 + n, i0:i0 + n])
        return
    k = (n // 2 + NB - 1) // NB * NB if n > 2 * NB else NB
    _factor(A, base, ld, i0, k)
    at = lambda i, j: base + 8 * (i + j * ld)
    m, kk, l = ctypes.c_int(n - k), ctypes.c_int(k), ctypes.c_int(ld)
    _trsm(_p(_ch['R']), _p(_ch['L']), _p(_ch['T']), _p(_ch['N']), _p(m), _p(kk), _one.ctypes.data, at(i0, i0), _p(l),
          at(i0 + k, i0), _p(l))
    _syrk(_p(_ch['L']), _p(_ch['N']), _p(m), _p(kk), _mone.ctypes.data, at(i0 + k, i0), _p(l), _one.ctypes.data,
          at(i0 + k, i0 + k), _p(l))
    _factor(A, base, ld, i0 + k, n - k)


class SymFactor:
    """Factor of the symmetric matrix W (complex, any precision); solve(b) returns complex128. overwrite: the memory of
    W, a complex64 matrix, may be used for the factor."""

    def __init__(self, W, overwrite=False):
        # W is symmetric: its transpose, column-major in memory, is the same matrix
        L = W.astype(np.complex64, copy=not overwrite).T if W.flags.c_contiguous else np.asfortranarray(W, np.complex64)
        with np.errstate(all='ignore'):
            _factor(L, L.ctypes.data, len(L), 0, len(L))
        self.L = L
        self.ok = bool(np.isfinite(np.diag(L)).all())

    def solve(self, b):
        x = np.array(b, np.complex64, order='F', ndmin=2 if np.ndim(b) == 2 else 1)
        shape = x.shape; x = x.reshape(shape[0], -1, order='F')
        n, m = ctypes.c_int(x.shape[0]), ctypes.c_int(x.shape[1])
        for tr in 'NT':
            _trsm(_p(_ch['L']), _p(_ch['L']), _p(_ch[tr]), _p(_ch['N']), _p(n), _p(m), _one.ctypes.data,
                  self.L.ctypes.data, _p(n), x.ctypes.data, _p(n))
        return x.reshape(shape, order='F').astype(complex)
