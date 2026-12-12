"""Experimental native KIR float maps. Build with cargo build -p kir-ffi."""
import ctypes as C
import os
import sys
from pathlib import Path

_libname = {"darwin": "libkir_ffi.dylib", "win32": "kir_ffi.dll"}.get(
    sys.platform, "libkir_ffi.so"
)
_path = Path(__file__).resolve().parents[3] / "target" / "debug" / _libname
_lib = C.CDLL(str(os.environ.get("KIR_LIBRARY", _path)))
_u, _id, _f = C.c_uint32, C.c_uint64, C.c_float
_ptr = C.POINTER(_f)


def _bind(fn, result, *args):
    fn.restype = result
    fn.argtypes = args
    return fn


_new = _bind(_lib.kir_map_new, _id, _u)
_free = _bind(_lib.kir_map_free, None, _id)
_op = _bind(_lib.kir_map_op, _u, _id, _u, _u, _u, _u)
_compile = _bind(_lib.kir_map_compile, _u, _id, _u)
_run = _bind(_lib.kir_map_run, _u, _id, _u, _f, _ptr, _ptr)


def _check(value):
    if not value:
        raise ValueError("Invalid native KIR map operation or execution failure")
    return value


class Map:
    """Use as a context manager on a single thread. Operands are local SSA IDs."""

    x, y, alpha = 1, 2, 3

    def __init__(self, target="g13-sim"):
        self._id = _check(_new({"cpu": 0, "g13-sim": 1}[target]))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _free(self._id)
        self._id = 0

    def add(self, a, b):
        return _check(_op(self._id, 1, a, b, 0))

    def mul(self, a, b):
        return _check(_op(self._id, 2, a, b, 0))

    def fma(self, a, b, c):
        return _check(_op(self._id, 3, a, b, c))

    def compile(self, result):
        _check(_compile(self._id, result))

    def run(self, x, y, alpha=1.0):
        if not 0 < len(x) == len(y) <= 2**31 - 256:
            raise ValueError("Expected equally sized nonempty x and y")
        array = _f * len(x)
        output = array(*y)
        _check(_run(self._id, len(x), alpha, array(*x), output))
        return list(output)
