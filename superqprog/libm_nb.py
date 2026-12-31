"""(fast-shape) the C library's cos, sin, pow, atan2, tanh for numba code: the same functions numpy calls for float64
scalars on this machine (checked: np.cos(x) == math.cos(x), np.float64(x) ** y == pow(x, y)), so numba code that uses
them gives the same numbers as the numpy code.  (numba's own math.cos may differ in the last bit; LLVM may rewrite
x ** 2.0 into x * x, which differs from pow in about 1 case in 1000.)  Bound by symbol name, so numba can cache."""
import ctypes, ctypes.util
from numba import types
ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6", mode=ctypes.RTLD_GLOBAL)
import llvmlite.binding as llvm
llvm.load_library_permanently(ctypes.util.find_library("m") or "libm.so.6")
_d = types.float64
cos = types.ExternalFunction("cos", _d(_d)); sin = types.ExternalFunction("sin", _d(_d)); tanh = types.ExternalFunction("tanh", _d(_d))
pow = types.ExternalFunction("pow", _d(_d, _d)); atan2 = types.ExternalFunction("atan2", _d(_d, _d))
_f = types.float32
powf = types.ExternalFunction("powf", _f(_f, _f))
