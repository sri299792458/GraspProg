"""(fast-shape) numba version of measures._angles with the same numbers (libm cos, sin, pow as numpy's scalars use;
Python's round is half-to-even like np.rint; the same LIFO order of the interval stack)."""
import numpy as np
import numba as nb
from libm_nb import cos as _cos, sin as _sin, pow as _pow


@nb.njit(cache=True)
def _xy(a1, a2, e, th):
    c = _cos(th); s = _sin(th)
    return a1 * np.copysign(_pow(abs(c), e), c), a2 * np.copysign(_pow(abs(s), e), s)


@nb.njit(cache=True)
def _dist(A0, A1, B0, B1, two):
    """two = 2.0 passed in at run time: LLVM rewrites pow(x, 2.0) with a constant 2.0 into x * x (fast-franka's find)."""
    return np.sqrt(_pow(A0 - B0, two) + _pow(A1 - B1, two))


@nb.njit(cache=True)
def angles(a1, a2, e, ta, tb, N, two):
    th = np.empty(N); th[0] = ta; th[N - 1] = tb
    SA = np.empty((N + 4, 2)); SB = np.empty((N + 4, 2)); Sa = np.empty(N + 4); Sb = np.empty(N + 4); Sn = np.empty(N + 4, np.int64); So = np.empty(N + 4, np.int64)
    x0, y0 = _xy(a1, a2, e, ta); x1, y1 = _xy(a1, a2, e, tb)
    top = 0; SA[0, 0] = x0; SA[0, 1] = y0; SB[0, 0] = x1; SB[0, 1] = y1; Sa[0] = ta; Sb[0] = tb; Sn[0] = N - 2; So[0] = 1; top = 1
    while top > 0:
        top -= 1
        A0 = SA[top, 0]; A1 = SA[top, 1]; B0 = SB[top, 0]; B1 = SB[top, 1]; a = Sa[top]; b = Sb[top]; n = Sn[top]; off = So[top]
        if n <= 0: continue
        m = (a + b) / 2; C0, C1 = _xy(a1, a2, e, m); dA = _dist(A0, A1, C0, C1, two); dB = _dist(C0, C1, B0, B1, two); tot = dA + dB
        nA = n // 2 if tot < 1e-12 else int(np.rint(dA / tot * (n - 1))); nB = n - nA - 1; th[nA + off] = m
        SA[top, 0] = A0; SA[top, 1] = A1; SB[top, 0] = C0; SB[top, 1] = C1; Sa[top] = a; Sb[top] = m; Sn[top] = nA; So[top] = off; top += 1
        SA[top, 0] = C0; SA[top, 1] = C1; SB[top, 0] = B0; SB[top, 1] = B1; Sa[top] = m; Sb[top] = b; Sn[top] = nB; So[top] = off + nA + 1; top += 1
    return th


from nbsum import fma32
from libm_nb import powf as _powf
_F = np.float32


@nb.njit(cache=True, inline="always")
def _apow(x, p):
    """numpy's float32 array ** scalar p: x itself for 1, x * x for 2, sqrt for 0.5, 1 / x for -1, 1 for 0, else powf."""
    if p == _F(1): return x
    if p == _F(2): return x * x
    if p == _F(0.5): return np.sqrt(x)
    if p == _F(-1): return _F(1) / x
    if p == _F(0): return _F(1)
    return _powf(x, p)


@nb.njit(cache=True, inline="always")
def _cl(x, lo, hi):
    return min(max(x, lo), hi)


@nb.njit(cache=True, inline="always")
def _spow(x, y):                                    # measures._pow
    return _cl(_apow(_cl(abs(x), _F(1e-3), _F(5e2)), y), _F(1e-3), _F(5e2))


@nb.njit(cache=True, inline="always")
def _smul(x, y):                                    # measures._mul
    sx = _F(1) if x > 0 else (_F(-1) if x < 0 else _F(0)); sy = _F(1) if y > 0 else (_F(-1) if y < 0 else _F(0))
    return (sx * _cl(abs(x), _F(1e-4), _F(1e6))) * (sy * _cl(abs(y), _F(1e-4), _F(1e6))) + _F(1e-4)


@nb.njit(cache=True, inline="always")
def _sg(v):
    return (_F(1) if v > 0 else _F(-1)) * max(abs(v), _F(1e-6))


@nb.njit(cache=True)
def inside_count(q, A, E, R, T, TP):
    """measures.inside_count for parts without bends, float32 as there: (q - t) @ R by the BLAS rule
    (acc = d0 r0; fma(d1, r1, acc); fma(d2, r2, acc)), the same clips and powers."""
    n = q.shape[0]; out = np.zeros(n, np.int16)
    for p in range(A.shape[0]):
        a0 = A[p, 0]; a1 = A[p, 1]; a2 = A[p, 2]; e1 = E[p, 0]; e2 = E[p, 1]
        kx = TP[p, 0] / a2; ky = TP[p, 1] / a2; i2 = _F(1) / e2; i1 = _F(1) / e1; r21 = e2 / e1; me = -e1 / _F(2)
        for i in range(n):
            d0 = q[i, 0] - T[p, 0]; d1 = q[i, 1] - T[p, 1]; d2 = q[i, 2] - T[p, 2]
            c0 = _sg(fma32(d2, R[p, 2, 0], fma32(d1, R[p, 1, 0], d0 * R[p, 0, 0])))
            c1 = _sg(fma32(d2, R[p, 2, 1], fma32(d1, R[p, 1, 1], d0 * R[p, 0, 1])))
            c2 = _sg(fma32(d2, R[p, 2, 2], fma32(d1, R[p, 1, 2], d0 * R[p, 0, 2])))
            r0 = np.sqrt((c0 * c0 + c1 * c1) + c2 * c2)
            fx = _sg(_smul(kx, c2) + _F(1)); fy = _sg(_smul(ky, c2) + _F(1))
            x = c0 / fx; y = c1 / fy; z = c2
            F = _spow(_spow(x / a0, _F(2)), i2) + _spow(_spow(y / a1, _F(2)), i2)
            f = _spow(_spow(F, r21) + _spow(_spow(z / a2, _F(2)), i1), me)
            if _smul(r0, _F(1) - f) <= 0: out[i] += 1
    return out


from libm_nb import pow as _pw
from nbsum import fma


@nb.njit(cache=True, inline="always")
def _dpow(x, p):
    """numpy's float64 array ** scalar p (fast paths 1, 2, 0.5, -1, 0; else pow)."""
    if p == 1.0: return x
    if p == 2.0: return x * x
    if p == 0.5: return np.sqrt(x)
    if p == -1.0: return 1.0 / x
    if p == 0.0: return 1.0
    return _pw(x, p)


@nb.njit(cache=True, inline="always")
def _sgp(v, m):                                     # part_mesh's sg: sign(v) * |v| ** m
    s = 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
    return s * _dpow(abs(v), m)


@nb.njit(cache=True)
def part_mesh(a, e, R, t, tp, use_tp, au, av, N):
    """measures.part_mesh without bends: vertex q = i * N + j has angles (u = au[j], v = av[i]); the same operations
    (cos / sin from libm, x[:N] = x[-N:] = 0, the taper factors, V @ R.T by the BLAS rule, + t)."""
    V = np.empty((N * N, 3))
    cu = np.empty(N); su = np.empty(N)
    for j in range(N): cu[j] = _cos(au[j]); su[j] = _sin(au[j])
    for i in range(N):
        cv = _cos(av[i]); sv = _sin(av[i])
        for j in range(N):
            q = i * N + j
            x = (a[0] * _sgp(cv, e[0])) * _sgp(cu[j], e[1]); y = (a[1] * _sgp(cv, e[0])) * _sgp(su[j], e[1]); z = a[2] * _sgp(sv, e[0])
            if q < N or q >= N * N - N: x = 0.0
            if use_tp:
                zn = z / a[2]; x = x * (tp[0] * zn + 1); y = y * (tp[1] * zn + 1)
            for c in range(3): V[q, c] = fma(z, R[c, 2], fma(y, R[c, 1], x * R[c, 0])) + t[c]
    return V


@nb.njit(cache=True)
def tris(V, F):
    """A, B - A, C - A and the areas 0.5 |(B - A) x (C - A)| (np.cross, then the norm as numpy sums 3 squares)."""
    n = F.shape[0]; A = np.empty((n, 3)); BA = np.empty((n, 3)); CA = np.empty((n, 3)); ar = np.empty(n)
    for i in range(n):
        f0 = F[i, 0]; f1 = F[i, 1]; f2 = F[i, 2]
        for c in range(3): A[i, c] = V[f0, c]; BA[i, c] = V[f1, c] - V[f0, c]; CA[i, c] = V[f2, c] - V[f0, c]
        x0 = BA[i, 1] * CA[i, 2] - BA[i, 2] * CA[i, 1]; x1 = BA[i, 2] * CA[i, 0] - BA[i, 0] * CA[i, 2]; x2 = BA[i, 0] * CA[i, 1] - BA[i, 1] * CA[i, 0]
        ar[i] = 0.5 * np.sqrt((x0 * x0 + x1 * x1) + x2 * x2)
    return A, BA, CA, ar
