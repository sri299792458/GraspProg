"""(fast-shape) numba helpers that give bit-for-bit the same results as numpy's reductions.
pw_sum(a): numpy's float64 np.sum of a contiguous 1-D array (pairwise summation in blocks of 8 up to 128 values, the
array taken in buffer chunks of 8192 values)."""
import numpy as np
import numba as nb
from numba import types
from numba.extending import intrinsic
from llvmlite import ir
from numba.core import cgutils


@nb.njit(cache=True)
def _leaf(a, s, n):
    if n < 8:
        res = 0.0
        for i in range(n): res += a[s + i]
        return res
    r0 = a[s]; r1 = a[s + 1]; r2 = a[s + 2]; r3 = a[s + 3]; r4 = a[s + 4]; r5 = a[s + 5]; r6 = a[s + 6]; r7 = a[s + 7]
    i = 8; e = n - (n % 8)
    while i < e:
        r0 += a[s + i]; r1 += a[s + i + 1]; r2 += a[s + i + 2]; r3 += a[s + i + 3]; r4 += a[s + i + 4]; r5 += a[s + i + 5]; r6 += a[s + i + 6]; r7 += a[s + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[s + i]; i += 1
    return res


@nb.njit(cache=True)
def _pw(a, s, n):
    """numpy's pairwise sum of a[s:s+n] without recursion (a cached recursive njit function can crash when loaded):
    the split tree is walked with an explicit stack; each node's value is (left) + (right) as in numpy."""
    if n <= 128: return _leaf(a, s, n)
    # post-order walk: stack of (start, count, state); values stack
    S0 = np.empty(64, np.int64); S1 = np.empty(64, np.int64); St = np.empty(64, np.int64); V = np.empty(64); nv = 0; top = 0
    S0[0] = s; S1[0] = n; St[0] = 0; top = 1
    while top > 0:
        q = top - 1; ss = S0[q]; nn = S1[q]
        if nn <= 128:
            V[nv] = _leaf(a, ss, nn); nv += 1; top -= 1; continue
        n2 = nn // 2; n2 -= n2 % 8
        if St[q] == 0:
            St[q] = 1; S0[top] = ss; S1[top] = n2; St[top] = 0; top += 1
        elif St[q] == 1:
            St[q] = 2; S0[top] = ss + n2; S1[top] = nn - n2; St[top] = 0; top += 1
        else:
            r = V[nv - 1]; l = V[nv - 2]; nv -= 2; V[nv] = l + r; nv += 1; top -= 1
    return V[0]


@nb.njit(cache=True)
def pw_sum(a):
    n = a.shape[0]; res = 0.0; s = 0
    while s < n:
        m = min(8192, n - s); res += _pw(a, s, m); s += m
    return res


@intrinsic
def fma(typingctx, a, b, c):
    """a * b + c with one rounding (llvm.fma)."""
    sig = types.float64(types.float64, types.float64, types.float64)
    def codegen(context, builder, signature, args):
        d = ir.DoubleType(); f = cgutils.get_or_insert_function(builder.module, ir.FunctionType(d, [d, d, d]), "llvm.fma.f64"); return builder.call(f, args)
    return sig, codegen


@intrinsic
def fma32(typingctx, a, b, c):
    """float32 a * b + c with one rounding (llvm.fma.f32)."""
    sig = types.float32(types.float32, types.float32, types.float32)
    def codegen(context, builder, signature, args):
        f = ir.FloatType(); fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(f, [f, f, f]), "llvm.fma.f32"); return builder.call(fn, args)
    return sig, codegen
