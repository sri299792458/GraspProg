"""Compiled (numba) pieces of sqfit.py's Levenberg-Marquardt fit, with exactly the numbers of the numpy code.

Each kernel repeats sqfit's numpy expressions operation by operation (same order of operations, same rounding):
  - exp, log, log1p, sin, cos, pow are the C library's functions, bound by name: the ones numpy calls for float64 on
    this machine (no AVX-512, so numpy has no SIMD exp/log of its own here); np.logaddexp is numpy's npy_logaddexp;
  - a matrix product (n, 3) @ (3, 3) through BLAS rounds as fma(a2, b2, fma(a1, b1, a0 b0)) (one row: fma(a2, b2,
    fma(a0, b0, a1 b1))); np.einsum("ij,ij->i") on contiguous rows is (p2 + p0) + p1; a reduction over 3 is in order;
  - np.sum is numpy's pairwise sum (_pw64);
  - a NumPy scalar ** 2 is pow(x, 2), Python's x ** 0.5 is pow(x, 0.5); the exponents come in as data (PW = [2.0, 0.5]),
    because LLVM rewrites pow(x, 2.0) with a constant 2.0 into x * x (different in ~0.1% of cases) and pow(x, 0.5) into
    sqrt, even when pow is bound by name.
What stays in numpy: the BLAS products over the points (A = Jw @ J.T, g = Jw @ r), np.linalg.solve, the clipping of the
step; their sums cannot be reproduced exactly, and they are cheap.
"""
import ctypes, ctypes.util
import numpy as np
import numba as nb
from numba import types
import llvmlite.binding as llvm
from kern import _fma64, locked, knn_nb
from numba.extending import intrinsic
from numba.core import cgutils
from llvmlite import ir

_LIBM = ctypes.util.find_library("m") or "libm.so.6"
ctypes.CDLL(_LIBM, mode=ctypes.RTLD_GLOBAL); llvm.load_library_permanently(_LIBM)
_d = types.float64
c_exp = types.ExternalFunction("exp", _d(_d)); c_log = types.ExternalFunction("log", _d(_d))
c_log1p = types.ExternalFunction("log1p", _d(_d)); c_sin = types.ExternalFunction("sin", _d(_d))
c_cos = types.ExternalFunction("cos", _d(_d)); c_pow = types.ExternalFunction("pow", _d(_d, _d))
c_atan2 = types.ExternalFunction("atan2", _d(_d, _d))


@intrinsic
def _sincos(typingctx, x):
    """libm sincos(x) -> (sin, cos): what glibc's cexp uses (it differs from sin / cos in ~0.07% of values)."""
    sig = types.UniTuple(types.float64, 2)(types.float64)
    def codegen(context, builder, signature, args):
        dbl = ir.DoubleType(); fnty = ir.FunctionType(ir.VoidType(), [dbl, dbl.as_pointer(), dbl.as_pointer()])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "sincos")
        ps = cgutils.alloca_once(builder, dbl); pc = cgutils.alloca_once(builder, dbl)
        builder.call(fn, [args[0], ps, pc])
        return context.make_tuple(builder, signature.return_type, [builder.load(ps), builder.load(pc)])
    return sig, codegen

E_LO, E_HI = 0.1, 1.9
LOGE2 = 0.693147180559945309417232121458176568
PW = np.array([2.0, 0.5])         # pow exponents, passed as data (see above)


@nb.njit(cache=True, inline="always")
def _lae(x, y):
    """numpy's npy_logaddexp"""
    if x == y: return x + LOGE2
    tmp = x - y
    if tmp > 0: return x + c_log1p(c_exp(-tmp))
    elif tmp <= 0: return y + c_log1p(c_exp(tmp))
    return tmp


@nb.njit(cache=True, inline="always")
def _clip(x, lo, hi):
    return min(max(x, lo), hi)


@nb.njit(cache=True)
def _leaf(a, s, n):
    if n < 8:
        res = 0.0
        for i in range(s, s + n): res += a[i]
        return res
    r0 = a[s]; r1 = a[s + 1]; r2 = a[s + 2]; r3 = a[s + 3]; r4 = a[s + 4]; r5 = a[s + 5]; r6 = a[s + 6]; r7 = a[s + 7]
    i = 8
    while i < n - (n % 8):
        r0 += a[s + i]; r1 += a[s + i + 1]; r2 += a[s + i + 2]; r3 += a[s + i + 3]
        r4 += a[s + i + 4]; r5 += a[s + i + 5]; r6 += a[s + i + 6]; r7 += a[s + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[s + i]; i += 1
    return res


@nb.njit(cache=True)
def _pw(a, s, n):
    """numpy's float64 pairwise sum of a[s:s+n] (n <= 8192): blocks of <= 128 with 8 lanes, halves rounded down to a
    multiple of 8, summed as pw(left) + pw(right).  Iterative (a cached recursive numba function crashed here)."""
    if n <= 128: return _leaf(a, s, n)
    ss = np.empty(64, np.int64); sn = np.empty(64, np.int64); ph = np.empty(64, np.int64); lv = np.empty(64)
    top = 0; ss[0] = s; sn[0] = n; ph[0] = 0; ret = 0.0
    while top >= 0:
        cs = ss[top]; cnn = sn[top]
        if cnn <= 128:
            ret = _leaf(a, cs, cnn); top -= 1
            continue
        n2 = cnn // 2; n2 -= n2 % 8
        if ph[top] == 0:                       # go left
            ph[top] = 1; top += 1; ss[top] = cs; sn[top] = n2; ph[top] = 0
        elif ph[top] == 1:                     # left done: keep it, go right
            lv[top] = ret; ph[top] = 2; top += 1; ss[top] = cs + n2; sn[top] = cnn - n2; ph[top] = 0
        else:                                  # both done
            ret = lv[top] + ret; top -= 1
    return ret


@nb.njit(cache=True)
def pwsum(a):
    """np.sum of a 1-D contiguous float64 array (numpy adds buffers of 8192 in turn)."""
    n = a.shape[0]; res = 0.0; s = 0
    if n <= 8192: return _pw(a, 0, n) if n else 0.0
    while s < n:
        L = min(8192, n - s); res += _pw(a, s, L); s += L
    return res


@nb.njit(cache=True)
def mm33(A, B):
    """A @ B for 3 x 3 float64 (BLAS rule)."""
    C = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            C[i, j] = _fma64(A[i, 2], B[2, j], _fma64(A[i, 1], B[1, j], A[i, 0] * B[0, j]))
    return C


@nb.njit(cache=True)
def rot1(w0, w1, w2, PW):
    """sqfit._rot1 (Python floats, np.sin / np.cos)."""
    x = w0; y = w1; z = w2; th = c_pow((x * x + y * y) + z * z, PW[1])
    if th < 1e-12: return np.eye(3)
    x = x / th; y = y / th; z = z / th; sn = c_sin(th); c = c_cos(th); C = 1 - c
    R = np.empty((3, 3))
    R[0, 0] = c + (x * x) * C; R[0, 1] = (x * y) * C - z * sn; R[0, 2] = (x * z) * C + y * sn
    R[1, 0] = (y * x) * C + z * sn; R[1, 1] = c + (y * y) * C; R[1, 2] = (y * z) * C - x * sn
    R[2, 0] = (z * x) * C - y * sn; R[2, 1] = (z * y) * C + x * sn; R[2, 2] = c + (z * z) * C
    return R


@nb.njit(cache=True)
def _dec1(p, R0, PW):
    """sqfit._dec1 -> a (3,), e1, e2, R, t."""
    a = np.empty(3)
    for k in range(3): a[k] = c_exp(p[k])
    e1 = E_LO + (E_HI - E_LO) / (1 + c_exp(-p[3])); e2 = E_LO + (E_HI - E_LO) / (1 + c_exp(-p[4]))
    if p[5] != 0 or p[6] != 0 or p[7] != 0: R = mm33(rot1(p[5], p[6], p[7], PW), R0)
    else: R = R0
    return a, e1, e2, R, p[8:11]


@nb.njit(cache=True, inline="always")
def _xl(X, i, t, R, one):
    """row i of (X - t) @ R (BLAS; one: a single-row product)."""
    v0 = X[i, 0] - t[0]; v1 = X[i, 1] - t[1]; v2 = X[i, 2] - t[2]
    if one:
        x0 = _fma64(v2, R[2, 0], _fma64(v0, R[0, 0], v1 * R[1, 0]))
        x1 = _fma64(v2, R[2, 1], _fma64(v0, R[0, 1], v1 * R[1, 1]))
        x2 = _fma64(v2, R[2, 2], _fma64(v0, R[0, 2], v1 * R[1, 2]))
    else:
        x0 = _fma64(v2, R[2, 0], _fma64(v1, R[1, 0], v0 * R[0, 0]))
        x1 = _fma64(v2, R[2, 1], _fma64(v1, R[1, 1], v0 * R[0, 1]))
        x2 = _fma64(v2, R[2, 2], _fma64(v1, R[1, 2], v0 * R[0, 2]))
    return v0, v1, v2, x0, x1, x2


@nb.njit(cache=True)
def resid_cost(p, R0, X, haskind, cp, cn, w, rob, scale, s2, out, PW):
    """out[:] = sqfit._resid1(p, R0, X, kind, w); -> the cost of _lm (robust for rob points inside the part)."""
    n = X.shape[0]; a, e1, e2, R, t = _dec1(p, R0, PW); one = n == 1
    k2 = 2 / e2; k1 = 2 / e1; kx = e2 / e1; kh = e1 / 2
    for i in range(n):
        v0, v1, v2, x0, x1, x2 = _xl(X, i, t, R, one)
        l0 = c_log(_clip(abs(x0) / a[0], 1e-9, 1e4)); l1 = c_log(_clip(abs(x1) / a[1], 1e-9, 1e4)); l2 = c_log(_clip(abs(x2) / a[2], 1e-9, 1e4))
        lF = _lae(_lae(l0 * k2, l1 * k2) * kx, l2 * k1)
        r = np.sqrt((x2 * x2 + x0 * x0) + x1 * x1)
        d = r * (1.0 - c_exp(-lF * kh))
        if haskind: d = (d * (cp[i] if d > 0 else cn[i])) * w[i]
        out[i] = d
    m1 = 0; m2 = 0
    for i in range(n):
        if rob[i] and out[i] < 0: m1 += 1
        else: m2 += 1
    b1 = np.empty(m1); b2 = np.empty(m2); m1 = 0; m2 = 0
    for i in range(n):
        if rob[i] and out[i] < 0:
            q = out[i] / scale; b1[m1] = s2 * c_log1p(q * q); m1 += 1
        else:
            b2[m2] = out[i] * out[i]; m2 += 1
    return pwsum(b1) + pwsum(b2)


@nb.njit(cache=True)
def jac(p, R0, X, haskind, cp, cn, w, rob, scale, r_out, J, Jw, wr, PW):
    """sqfit._jac1 at p (zero rotation vector) -> r_out (n,), J (11, n) (both times the factors f), and the robust
    weights of _lm's next step wr = where(rob & (r < 0), 1 / (1 + (r / scale)^2), 1) and Jw = J * wr."""
    n = X.shape[0]; a, e1, e2, R, t = _dec1(p, R0, PW); one = n == 1
    k2 = 2 / e2; k1 = 2 / e1; kx = e2 / e1; kh = e1 / 2
    sg0 = 1 / (1 + c_exp(-p[3])); sg1 = 1 / (1 + c_exp(-p[4]))
    de0 = ((E_HI - E_LO) * sg0) * (1 - sg0); de1 = ((E_HI - E_LO) * sg1) * (1 - sg1)
    c_e2 = -(2 / c_pow(e2, PW[0])); c_e1a = -(e2 / c_pow(e1, PW[0])); p_e1 = c_pow(e1, PW[0])
    for i in range(n):
        v0, v1, v2, x0, x1, x2 = _xl(X, i, t, R, one)
        ax0 = abs(x0); ax1 = abs(x1); ax2 = abs(x2)
        u0 = c_log(_clip(ax0 / a[0], 1e-9, 1e4)); u1 = c_log(_clip(ax1 / a[1], 1e-9, 1e4)); u2 = c_log(_clip(ax2 / a[2], 1e-9, 1e4))
        l0 = u0 * k2; l1 = u1 * k2; l2 = u2 * k1
        lA = _lae(l0, l1); lxy = lA * kx; lF = _lae(lxy, l2)
        r = np.sqrt((x2 * x2 + x0 * x0) + x1 * x1); s = c_exp(-lF * kh); d = r * (1.0 - s)
        w0 = c_exp(l0 - lA); w1 = 1.0 - w0; sB = c_exp(lxy - lF); sC = 1.0 - sB
        q0 = sB * w0; q1 = sB * w1; q2 = sC
        rs = r * s
        f1 = (1 - s) / max(r, 1e-12)
        g0 = f1 * x0 + (rs * q0) / (max(ax0, 1e-12) * (-1.0 if x0 < 0 else 1.0))
        g1 = f1 * x1 + (rs * q1) / (max(ax1, 1e-12) * (-1.0 if x1 < 0 else 1.0))
        g2 = f1 * x2 + (rs * q2) / (max(ax2, 1e-12) * (-1.0 if x2 < 0 else 1.0))
        # G = g @ R.T (BLAS)
        if one:
            G0 = _fma64(g2, R[0, 2], _fma64(g0, R[0, 0], g1 * R[0, 1]))
            G1 = _fma64(g2, R[1, 2], _fma64(g0, R[1, 0], g1 * R[1, 1]))
            G2 = _fma64(g2, R[2, 2], _fma64(g0, R[2, 0], g1 * R[2, 1]))
        else:
            G0 = _fma64(g2, R[0, 2], _fma64(g1, R[0, 1], g0 * R[0, 0]))
            G1 = _fma64(g2, R[1, 2], _fma64(g1, R[1, 1], g0 * R[1, 0]))
            G2 = _fma64(g2, R[2, 2], _fma64(g1, R[2, 1], g0 * R[2, 0]))
        nrs = -rs
        J[0, i] = nrs * q0; J[1, i] = nrs * q1; J[2, i] = nrs * q2
        dlA_e2 = c_e2 * (w0 * u0 + w1 * u1)
        dlF_e1 = sB * (c_e1a * lA) + sC * ((-2 * u2) / p_e1)
        dlF_e2 = sB * (lA / e1 + kx * dlA_e2)
        J[3, i] = (rs * (lF / 2 + kh * dlF_e1)) * de0
        J[4, i] = ((rs * kh) * dlF_e2) * de1
        J[5, i] = G1 * v2 - G2 * v1; J[6, i] = G2 * v0 - G0 * v2; J[7, i] = G0 * v1 - G1 * v0
        J[8, i] = -G0; J[9, i] = -G1; J[10, i] = -G2
        if haskind:
            f = (cp[i] if d > 0 else cn[i]) * w[i]
            d = d * f
            for k in range(11): J[k, i] = J[k, i] * f
        r_out[i] = d
        if rob[i] and d < 0:
            q = d / scale; ww = 1.0 / (1 + q * q)
        else:
            ww = 1.0
        wr[i] = ww
        for k in range(11): Jw[k, i] = J[k, i] * ww


@nb.njit(cache=True, inline="always")
def _npow(x, ex):
    """numpy's array ** scalar: fast paths for the exponents 2, 1, 0.5 (x * x, x, sqrt), else pow."""
    if ex == 2.0: return x * x
    if ex == 1.0: return x
    if ex == 0.5: return np.sqrt(x)
    return c_pow(x, ex)


@nb.njit(cache=True)
def region_bad(Q, t, R, a, e1, e2, wp, tol, O):
    """decompose.Region's badness terms with the numbers of the numpy code:
    d = sqfit.radial_dist((Q - t) @ R, a, e);  n_bad = (wp clip(d / tol - 0.5, 0, 2)).sum() + 0.5 (wp clip(-d / tol - 0.5, 0, 2)).sum();
    inside = sqfit.implicit((O - t) @ R, a, e) < 1, counted.  -> n_bad, count."""
    m = Q.shape[0]; one = m == 1
    k2 = 2 / e2; k1 = 2 / e1; kx = e2 / e1
    b1 = np.empty(m); b2 = np.empty(m)
    for i in range(m):
        v0, v1, v2, x0, x1, x2 = _xl(Q, i, t, R, one)
        l0 = c_log(_clip(abs(x0) / a[0], 1e-9, 1e4)); l1 = c_log(_clip(abs(x1) / a[1], 1e-9, 1e4)); l2 = c_log(_clip(abs(x2) / a[2], 1e-9, 1e4))
        lF = _lae(_lae(l0 * k2, l1 * k2) * kx, l2 * k1)
        r = np.sqrt((x0 * x0 + x1 * x1) + x2 * x2)
        d = r * (1.0 - c_exp((-lF * e1) / 2))
        b1[i] = wp[i] * _clip(d / tol - 0.5, 0.0, 2.0); b2[i] = wp[i] * _clip(-d / tol - 0.5, 0.0, 2.0)
    nbad = pwsum(b1) + 0.5 * pwsum(b2)
    n = O.shape[0]; one = n == 1; cnt = 0
    for i in range(n):
        v0, v1, v2, x0, x1, x2 = _xl(O, i, t, R, one)
        u0 = _clip(abs(x0) / a[0], 1e-12, 1e6); u1 = _clip(abs(x1) / a[1], 1e-12, 1e6); u2 = _clip(abs(x2) / a[2], 1e-12, 1e6)
        if u0 >= 1.0 or u1 >= 1.0 or u2 >= 1.0: continue      # then F >= 1 (each power of a value >= 1 is >= 1): outside
        F = _npow(_npow(u0, k2) + _npow(u1, k2), kx) + _npow(u2, k1)
        cnt += F < 1
    return nbad, cnt


@nb.njit(cache=True)
def _cleaf(re, im, s, N):
    if N < 4:
        rr = 0.0; ri = 0.0
        for i in range(s, s + N): rr += re[i]; ri += im[i]
        return rr, ri
    a0 = re[s]; a1 = re[s + 1]; a2 = re[s + 2]; a3 = re[s + 3]; b0 = im[s]; b1 = im[s + 1]; b2 = im[s + 2]; b3 = im[s + 3]
    i = 4; e = N - N % 4
    while i < e:
        a0 += re[s + i]; a1 += re[s + i + 1]; a2 += re[s + i + 2]; a3 += re[s + i + 3]
        b0 += im[s + i]; b1 += im[s + i + 1]; b2 += im[s + i + 2]; b3 += im[s + i + 3]; i += 4
    rr = (a0 + a1) + (a2 + a3); ri = (b0 + b1) + (b2 + b3)
    while i < N:
        rr += re[s + i]; ri += im[s + i]; i += 1
    return rr, ri


@nb.njit(cache=True)
def _cpw(re, im, s, N):
    """numpy's complex128 pairwise sum of (re, im)[s:s+N] -> (real, imag): fewer than 4 in order; up to 64 in 4 lanes
    (complex index mod 4), combined ((l0 + l1) + (l2 + l3)), then the tail; else the first (N - N % 8) / 2 and the
    rest, added.  Iterative (explicit stack)."""
    if N <= 64: return _cleaf(re, im, s, N)
    ss = np.empty(64, np.int64); sn = np.empty(64, np.int64); ph = np.empty(64, np.int64); lr = np.empty(64); li = np.empty(64)
    top = 0; ss[0] = s; sn[0] = N; ph[0] = 0; rr = 0.0; ri = 0.0
    while top >= 0:
        cs = ss[top]; cn = sn[top]
        if cn <= 64:
            rr, ri = _cleaf(re, im, cs, cn); top -= 1
            continue
        n2 = (cn - cn % 8) // 2
        if ph[top] == 0:
            ph[top] = 1; top += 1; ss[top] = cs; sn[top] = n2; ph[top] = 0
        elif ph[top] == 1:
            lr[top] = rr; li[top] = ri; ph[top] = 2; top += 1; ss[top] = cs + n2; sn[top] = cn - n2; ph[top] = 0
        else:
            rr = lr[top] + rr; ri = li[top] + ri; top -= 1
    return rr, ri


@nb.njit(cache=True)
def _cexp4(th, sel, re, im):
    """np.exp(4j * th[sel]) as glibc's cexp computes it -> count; values in re, im."""
    m = 0
    for i in range(th.shape[0]):
        if sel[i]:
            y = 0.0 + 4.0 * th[i]                     # imaginary part of (0 + 4j) * (th + 0j); the real part is +-0
            if abs(y) > 2.2250738585072014e-308: sn, cs = _sincos(y)
            else: sn = y; cs = 1.0
            re[m] = cs; im[m] = sn; m += 1            # exp(+-0) = 1
    return m


@nb.njit(cache=True)
def cam_score(P, C, look, q, tol, PIXEL):
    """camera._score(P, C, look, q, tol) with the numbers of the numpy code -> (share of whole-pixel image vectors,
    median nearest-neighbour distance)."""
    n = P.shape[0]
    a0 = look[0] - C[0]; a1 = look[1] - C[1]; a2 = look[2] - C[2]
    nr = np.sqrt((a0 * a0 + a1 * a1) + a2 * a2); a0 = a0 / nr; a1 = a1 / nr; a2 = a2 / nr
    # camera.basis(a): e1 = cross(a, axis k = argmin |a|) / norm, e2 = cross(a, e1)
    b0 = abs(a0); b1 = abs(a1); b2 = abs(a2)
    k = 0 if (b0 <= b1 and b0 <= b2) else (1 if b1 <= b2 else 2)
    x0 = 1.0 if k == 0 else 0.0; x1 = 1.0 if k == 1 else 0.0; x2 = 1.0 if k == 2 else 0.0
    f0 = a1 * x2 - a2 * x1; f1 = a2 * x0 - a0 * x2; f2 = a0 * x1 - a1 * x0
    nf = np.sqrt((f0 * f0 + f1 * f1) + f2 * f2); f0 = f0 / nf; f1 = f1 / nf; f2 = f2 / nf
    g0 = a1 * f2 - a2 * f1; g1 = a2 * f0 - a0 * f2; g2 = a0 * f1 - a1 * f0
    I = np.empty((n, 2)); one = n == 1
    for i in range(n):
        d0 = P[i, 0] - C[0]; d1 = P[i, 1] - C[1]; d2 = P[i, 2] - C[2]
        if one:
            z = (d0 * a0 + d1 * a1) + d2 * a2; u = (d0 * f0 + d1 * f1) + d2 * f2; v = (d0 * g0 + d1 * g1) + d2 * g2
        else:                                         # (n, 3) @ (3,): dgemv
            z = _fma64(d2, a2, _fma64(d0, a0, d1 * a1)); u = _fma64(d2, f2, _fma64(d0, f0, d1 * f1)); v = _fma64(d2, g2, _fma64(d0, g0, d1 * g1))
        I[i, 0] = (u / z) / PIXEL; I[i, 1] = (v / z) / PIXEL
    nq = q.shape[0]; Q = np.empty((nq, 2))
    for e in range(nq): Q[e, 0] = I[q[e], 0]; Q[e, 1] = I[q[e], 1]
    D, J = knn_nb(I, Q, 5)
    m = 4 * nq; V0 = np.empty(m); V1 = np.empty(m); L = np.empty(m)
    for e in range(nq):
        for c in range(4):
            V0[4 * e + c] = I[J[e, c + 1], 0] - Q[e, 0]; V1[4 * e + c] = I[J[e, c + 1], 1] - Q[e, 1]; L[4 * e + c] = D[e, c + 1]
    th = np.empty(m); sa = np.empty(m, np.bool_); sd = np.empty(m, np.bool_)
    for e in range(m):
        th[e] = c_atan2(V1[e], V0[e])
        sa[e] = (abs(L[e] - 1) < 0.15) | (abs(L[e] - 2) < 0.25); sd[e] = abs(L[e] - 1.414) < 0.2
    re = np.empty(m); im = np.empty(m)
    k1 = _cexp4(th, sa, re, im); r1, i1 = _cpw(re, im, 0, k1)
    k2 = _cexp4(th, sd, re, im); r2, i2 = _cpw(re, im, 0, k2)
    zr = (0.0 + r1) - (0.0 + r2); zi = (0.0 + i1) - (0.0 + i2)
    phi = c_atan2(zi, zr) / 4 if (zr != 0 or zi != 0) else 0.0
    c = c_cos(phi); s = c_sin(phi); tt = 2 * tol; nok = 0; nuse = 0
    for e in range(m):
        w0 = _fma64(V1[e], s, V0[e] * c); w1 = _fma64(V1[e], c, V0[e] * (-s))      # V @ [[c, -s], [s, c]] (dgemm)
        u = L[e] < 4.6
        nuse += u
        nok += u and (abs(w0 - np.rint(w0)) < tt) and (abs(w1 - np.rint(w1)) < tt)
    md = np.sort(D[:, 1].copy())
    med = md[nq // 2] if nq % 2 == 1 else (md[nq // 2 - 1] + md[nq // 2]) / 2
    return nok / max(nuse, 1), med


resid_cost_nb = resid_cost; jac_nb = jac
resid_cost = locked(resid_cost_nb); jac = locked(jac_nb); region_bad = locked(region_bad); cam_score = locked(cam_score)


@nb.njit(cache=True)
def outside_and(p, t, R, size, e1, e2, thr, keep):
    """keep &= sqg4.contract.implicit_local(Q, (p - Q.t) @ Q.R) > thr, with the numbers of the numpy code
    (u = |xl| / size; (u0 ** (2/e2) + u1 ** (2/e2)) ** (e2/e1) + u2 ** (2/e1); numpy's ** fast paths)."""
    n = p.shape[0]; one = n == 1; k2 = 2 / e2; k1 = 2 / e1; kx = e2 / e1
    for i in range(n):
        if not keep[i]: continue
        v0, v1, v2, x0, x1, x2 = _xl(p, i, t, R, one)
        u0 = abs(x0) / size[0]; u1 = abs(x1) / size[1]; u2 = abs(x2) / size[2]
        if (u0 >= 1.0 or u1 >= 1.0 or u2 >= 1.0) and thr <= 1.0: continue      # F >= 1 >= thr: stays kept
        F = _npow(_npow(u0, k2) + _npow(u1, k2), kx) + _npow(u2, k1)
        keep[i] = F > thr


outside_and = locked(outside_and)


@nb.njit(cache=True)
def lm_full(p, R0, X, amax, iters, scale, hk, cp, cn, w0, rob, PW):
    """sqfit._lm entirely compiled (the fast version: the normal-equation sums and the solve are not numpy's, so the
    numbers differ from the numpy code in the last bits).  -> p, R0, residuals."""
    n = X.shape[0]; lam = 1e-2; s2 = scale ** 2
    w = w0.copy()
    lamax = np.log(amax); la3 = np.log(3e-4)
    r = np.empty(n); rn = np.empty(n); J = np.empty((11, n)); Jw = np.empty((11, n)); wr = np.empty(n)
    c = resid_cost_nb(p, R0, X, hk, cp, cn, w, rob, scale, s2, r, PW)
    A = np.empty((11, 11)); g = np.empty(11); M = np.empty((11, 11))
    for _ in range(iters):
        jac_nb(p, R0, X, hk, cp, cn, w, rob, scale, r, J, Jw, wr, PW)
        for i in range(n): w[i] = wr[i]
        for a in range(11):
            s = 0.0
            for i in range(n): s += Jw[a, i] * r[i]
            g[a] = s
            for b in range(a, 11):
                s = 0.0
                for i in range(n): s += Jw[a, i] * J[b, i]
                A[a, b] = s; A[b, a] = s
        improved = False; rel = 0.0
        for _t in range(6):
            for a in range(11):
                for b in range(11): M[a, b] = A[a, b]
                M[a, a] = A[a, a] + lam * (A[a, a] + 1e-12)
            pn = p - np.linalg.solve(M, g)
            for k in range(3): pn[k] = max(min(pn[k], lamax), la3)
            for k in range(3, 5): pn[k] = min(max(pn[k], -6.0), 6.0)
            cn_ = resid_cost_nb(pn, R0, X, hk, cp, cn, w, rob, scale, s2, rn, PW)
            if cn_ < c:
                rel = (c - cn_) / max(c, 1e-18)
                p = pn; c = cn_; tmp = r; r = rn; rn = tmp; lam = max(lam / 3, 1e-7); improved = True
                break
            lam *= 4
        if not improved or rel < 1e-5: break
        R0 = mm33(rot1(p[5], p[6], p[7], PW), R0); p = p.copy(); p[5] = 0.0; p[6] = 0.0; p[7] = 0.0
    return p, R0, r


lm_full = locked(lm_full)
