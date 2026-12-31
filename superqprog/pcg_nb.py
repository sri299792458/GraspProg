"""(fast-shape) numpy's PCG64 bit generator and Generator.choice(n, 3, replace=False) in numba, the same draws: the
128-bit LCG step and XSL-RR output of numpy's pcg64.h, the 32-bit buffer of next_uint32, Lemire's bounded integers
(random_bounded_uint64 for a range below 2^32), Floyd's sampling and the final shuffle of the 3 indices.
get(rng) / put(rng, st) move the state between a numpy Generator and the (6,) uint64 array the kernels use, so the
Generator continues exactly where the numba draws left it.  Checked against numpy (tests/t_pcg.py)."""
import numpy as np
import numba as nb
from numba import uint64, uint32

M64 = (1 << 64) - 1
MULT = 0x2360ED051FC65DA44385DF649FCCF645
MULT_HI, MULT_LO = np.uint64(MULT >> 64), np.uint64(MULT & M64)


def get(rng):
    s = rng.bit_generator.state; st = s["state"]["state"]; inc = s["state"]["inc"]
    return np.array([st >> 64, st & M64, inc >> 64, inc & M64, s["has_uint32"], s["uinteger"]], np.uint64)


def put(rng, a):
    s = rng.bit_generator.state
    s["state"]["state"] = (int(a[0]) << 64) | int(a[1]); s["state"]["inc"] = (int(a[2]) << 64) | int(a[3])
    s["has_uint32"] = int(a[4]); s["uinteger"] = int(a[5]); rng.bit_generator.state = s


@nb.njit(cache=True, inline="always")
def _mul64(a, b):
    """full 128-bit product of two uint64 -> (hi, lo)."""
    m32 = uint64(0xFFFFFFFF)
    a0 = a & m32; a1 = a >> uint64(32); b0 = b & m32; b1 = b >> uint64(32)
    p00 = a0 * b0; p01 = a0 * b1; p10 = a1 * b0; p11 = a1 * b1
    mid = (p00 >> uint64(32)) + (p01 & m32) + (p10 & m32)
    lo = (p00 & m32) | ((mid & m32) << uint64(32))
    hi = p11 + (p01 >> uint64(32)) + (p10 >> uint64(32)) + (mid >> uint64(32))
    return hi, lo


@nb.njit(cache=True)
def next64(s):
    mh = uint64(MULT_HI); ml = uint64(MULT_LO)
    hi, lo = _mul64(s[1], ml)
    hi = hi + s[1] * mh + s[0] * ml                    # (s_hi 2^64 + s_lo) (m_hi 2^64 + m_lo) mod 2^128
    lo2 = lo + s[3]
    carry = uint64(1) if lo2 < lo else uint64(0)
    s[1] = lo2; s[0] = hi + s[2] + carry
    x = s[0] ^ s[1]; rot = s[0] >> uint64(58)
    return (x >> rot) | (x << ((uint64(64) - rot) & uint64(63)))


@nb.njit(cache=True)
def next32(s):
    if s[4] != 0:
        s[4] = uint64(0); return uint32(s[5])
    v = next64(s); s[4] = uint64(1); s[5] = v >> uint64(32)
    return uint32(v & uint64(0xFFFFFFFF))


@nb.njit(cache=True)
def bounded(s, rng):
    """random_bounded_uint64(state, 0, rng, 0, 0) for 0 <= rng < 2^32 - 1: Lemire's method on 32-bit draws."""
    if rng == 0: return uint64(0)
    rng_excl = uint64(rng) + uint64(1)
    m = uint64(next32(s)) * rng_excl; left = m & uint64(0xFFFFFFFF)
    if left < rng_excl:
        thr = (uint64(0xFFFFFFFF) - uint64(rng)) % rng_excl
        while left < thr:
            m = uint64(next32(s)) * rng_excl; left = m & uint64(0xFFFFFFFF)
    return m >> uint64(32)


@nb.njit(cache=True)
def interval(s, mx):
    """random_interval(state, max) for max < 2^32."""
    if mx == 0: return uint64(0)
    mask = uint64(mx)
    mask |= mask >> uint64(1); mask |= mask >> uint64(2); mask |= mask >> uint64(4); mask |= mask >> uint64(8); mask |= mask >> uint64(16)
    while True:
        v = uint64(next32(s)) & mask
        if v <= uint64(mx): return v


@nb.njit(cache=True)
def choice3(s, n, out, shuffle_kind):
    """Generator.choice(n, 3, replace=False) (Floyd's algorithm, then the shuffle) into out (3,) int64."""
    k = 0
    for j in range(n - 3, n):
        v = int(bounded(s, j)); seen = False
        for q in range(k):
            if out[q] == v: seen = True
        out[k] = j if seen else v; k += 1
    for i in range(2, 0, -1):
        jj = int(interval(s, i)) if shuffle_kind == 0 else int(bounded(s, i))
        t = out[jj]; out[jj] = out[i]; out[i] = t


@nb.njit(cache=True)
def ransac(Q, s, n_try, r_min, r_max, tol0, rel_tol, shuffle_kind):
    """potwall._ransac / rings.fit_wall's loop: n_try circles through 3 points drawn by choice3, the one with the most
    points within max(tol0, rel_tol r) of it (first such).  -> (found, cx, cy, r, best).  Same arithmetic as
    potwall._circle3 (1-D norms of 2-vectors as a0 a0 + a1 a1)."""
    idx = np.empty(3, np.int64); m = Q.shape[0]
    best = 0; found = False; bx = 0.0; by = 0.0; br = 0.0
    for _ in range(n_try):
        choice3(s, m, idx, shuffle_kind)
        ax = Q[idx[0], 0]; ay = Q[idx[0], 1]; bxx = Q[idx[1], 0]; byy = Q[idx[1], 1]; cx = Q[idx[2], 0]; cy = Q[idx[2], 1]
        d = 2 * (ax * (byy - cy) + bxx * (cy - ay) + cx * (ay - byy))
        if abs(d) < 1e-12: continue
        a2 = ax * ax + ay * ay; b2 = bxx * bxx + byy * byy; c2 = cx * cx + cy * cy
        ux = (a2 * (byy - cy) + b2 * (cy - ay) + c2 * (ay - byy)) / d; uy = (a2 * (cx - bxx) + b2 * (ax - cx) + c2 * (bxx - ax)) / d
        e0 = ax - ux; e1 = ay - uy; r = np.sqrt(e0 * e0 + e1 * e1)
        if not (r_min < r < r_max): continue
        tol = tol0 if tol0 >= rel_tol * r else rel_tol * r
        k = 0
        for i in range(m):
            f0 = Q[i, 0] - ux; f1 = Q[i, 1] - uy
            if abs(np.sqrt(f0 * f0 + f1 * f1) - r) < tol: k += 1
        if k > best: best = k; found = True; bx = ux; by = uy; br = r
    return found, bx, by, br, best
