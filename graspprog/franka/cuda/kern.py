"""Compiled (numba) kernels for the grasp step's two hot loops: the candidate pose test (sample.candidates) and the rank
features (rank.features).

They give exactly the numbers the numpy code gave, because they repeat its float arithmetic operation by operation:
  - every float32 operation is done in float32, with the numpy constants rounded to float32 first (numpy turns a Python
    float into float32 when it meets a float32 array);
  - a 3-term dot product is rounded the way the numpy call that made it rounds it (measured on this machine's OpenBLAS):
    a matrix product through BLAS (both operands laid out for BLAS, 2 or more rows) = fma(a2, b2, fma(a1, b1, a0 b0));
    BLAS with a single row = fma(a2, b2, fma(a0, b0, a1 b1)); numpy's own loop (strided operands) and einsum =
    (a0 b0 + a1 b1) + a2 b2;
  - a float32 sum over a row (numpy's pairwise summation, 8 lanes, blocks of 128, buffers of 8,192) is redone by
    `_pwsum` from the row's nonzero entries (the other entries are zeros, which change no partial sum).
Points that cannot change a result are skipped (their test would fail anyway); the tests on the others are the same.
"""
import os, fcntl, tempfile
import numpy as np
import numba as nb
from numba import types
from numba.extending import intrinsic

f32 = np.float32


def _lockfile():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__pycache__")
    try:
        os.makedirs(d, exist_ok=True); f = os.path.join(d, "numba_compile.lock"); open(f, "a").close(); return f
    except OSError:
        return os.path.join(tempfile.gettempdir(), "graspflex_franka_numba_compile.lock")


_LOCK = _lockfile()


def locked(disp):
    """An entry point whose first call (compiling, or loading numba's cache) runs under a file lock: several processes
    starting at once with a cold cache otherwise write and read the same cache files together (a worker crashed and a
    multiprocessing pool hung).  Later calls go straight to the compiled function."""
    state = [False]
    def call(*a):
        if state[0]: return disp(*a)
        with open(_LOCK, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try: r = disp(*a)
            finally: fcntl.flock(fh, fcntl.LOCK_UN)
        state[0] = True; return r
    call.__doc__ = disp.__doc__; call.py_func = disp.py_func
    return call


@intrinsic
def _fma32(typingctx, a, b, c):
    sig = types.float32(types.float32, types.float32, types.float32)
    return sig, lambda context, builder, signature, args: builder.fma(*args)


@intrinsic
def _fma64(typingctx, a, b, c):
    sig = types.float64(types.float64, types.float64, types.float64)
    return sig, lambda context, builder, signature, args: builder.fma(*args)


@nb.njit(cache=True)
def _leaf(idx, val, lo, hi, s, n):
    if n < 8:
        res = f32(0.0)
        for e in range(lo, hi): res += val[e]
        return res
    r = np.zeros(8, np.float32); ts = s + n - n % 8; e = lo
    while e < hi and idx[e] < ts:
        r[(idx[e] - s) % 8] += val[e]; e += 1
    res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    while e < hi:
        res += val[e]; e += 1
    return res


@nb.njit(cache=True)
def _pw(idx, val, lo, hi, s, n):
    """numpy's float32 pairwise sum of a[s:s+n], a given by its nonzero entries idx[lo:hi] (ascending), val[lo:hi]:
    blocks of <= 128 with 8 lanes, halves rounded down to a multiple of 8, pw(left) + pw(right).  Iterative (a cached
    recursive numba function crashed)."""
    if n <= 128: return _leaf(idx, val, lo, hi, s, n)
    ss = np.empty(64, np.int64); sn = np.empty(64, np.int64); sl = np.empty(64, np.int64); sh = np.empty(64, np.int64)
    ph = np.empty(64, np.int64); lv = np.empty(64, np.float32)
    top = 0; ss[0] = s; sn[0] = n; sl[0] = lo; sh[0] = hi; ph[0] = 0; ret = f32(0.0)
    while top >= 0:
        cs = ss[top]; cn = sn[top]; clo = sl[top]; chi = sh[top]
        if cn <= 128:
            ret = _leaf(idx, val, clo, chi, cs, cn); top -= 1
            continue
        if clo == chi:                         # no nonzero entry: the sum is 0
            ret = f32(0.0); top -= 1
            continue
        n2 = cn // 2; n2 -= n2 % 8; m = clo
        while m < chi and idx[m] < cs + n2: m += 1
        if ph[top] == 0:
            ph[top] = 1; top += 1; ss[top] = cs; sn[top] = n2; sl[top] = clo; sh[top] = m; ph[top] = 0
        elif ph[top] == 1:
            lv[top] = ret; ph[top] = 2; top += 1; ss[top] = cs + n2; sn[top] = cn - n2; sl[top] = m; sh[top] = chi; ph[top] = 0
        else:
            ret = lv[top] + ret; top -= 1
    return ret


@nb.njit(cache=True)
def _pwsum(idx, val, cnt, n):
    """numpy's float32 sum over a row of length n (buffers of 8,192 summed in turn) from its cnt nonzero entries."""
    res = f32(0.0); lo = 0; s = 0
    while s < n:
        L = min(8192, n - s); hi = lo
        while hi < cnt and idx[hi] < s + L: hi += 1
        res += _pw(idx, val, lo, hi, s, L); lo = hi; s += L
    return res


@nb.njit(cache=True)
def _hull(px, py, pz, eq, one, pad):
    """Point (float32 coordinates, as float64) inside the hull planes eq (p, 4) grown by pad, rounded like numpy's
    P @ eq[:, :3].T + eq[:, 3] <= pad (dgemm; one: the product had a single row -> dgemv's order)."""
    a0 = np.float64(px); a1 = np.float64(py); a2 = np.float64(pz)
    for j in range(eq.shape[0]):
        if one: v = _fma64(a2, eq[j, 2], _fma64(a0, eq[j, 0], a1 * eq[j, 1]))
        else: v = _fma64(a2, eq[j, 2], _fma64(a1, eq[j, 1], a0 * eq[j, 0]))
        if not (v + eq[j, 3] <= pad): return False
    return True


@nb.njit(cache=True)
def _grow(a, used, need):
    """a copy of a[:used] in an array of at least `need` (doubling) elements."""
    m = max(a.shape[0], 1)
    while m < need: m *= 2
    b = np.empty(m, a.dtype); b[:used] = a[:used]; return b


@nb.njit(cache=True)
def _pose(R, t, k):
    r00 = R[k, 0, 0]; r10 = R[k, 1, 0]; r20 = R[k, 2, 0]
    r01 = R[k, 0, 1]; r11 = R[k, 1, 1]; r21 = R[k, 2, 1]
    r02 = R[k, 0, 2]; r12 = R[k, 1, 2]; r22 = R[k, 2, 2]
    t0 = t[k, 0]; t1 = t[k, 1]; t2 = t[k, 2]
    # einsum("ki,kij->kj", t, R): (t0 r0j + t1 r1j) + t2 r2j
    tl0 = (t0 * r00 + t1 * r10) + t2 * r20; tl1 = (t0 * r01 + t1 * r11) + t2 * r21; tl2 = (t0 * r02 + t1 * r12) + t2 * r22
    return r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2


@nb.njit(cache=True)
def _hand(S0, S1, S2, LY, hidx, r00, r10, r20, r02, r12, r22, tl0, tl2, sx, sz, c_hy, c_hx, c_hz0, c_hz1,
          use_hull, hull_pad, use_hit, hit, eqh, first):
    """The hand stage of one pose (LY: its y coordinates): -> number of hand-box points, dead (a hand-hull hit with the
    many-row rounding, or any box point without hulls); first (4,): the first box point (x, y, z, index)."""
    n = S0.shape[0]; nhy = 0
    for i in range(n):
        hidx[nhy] = i
        nhy += abs(LY[i]) < c_hy
    cnt = 0; dead = False
    for e in range(nhy):
        i = hidx[e]; ly = LY[i]; s_0 = S0[i]; s_1 = S1[i]; s_2 = S2[i]
        hx = (((r00 * s_0 + r10 * s_1) + r20 * s_2) - tl0) - sx
        hz = (((r02 * s_0 + r12 * s_1) + r22 * s_2) - tl2) - sz
        if (abs(hx) < c_hx) & (hz > c_hz0) & (hz < c_hz1):
            if use_hull:
                if cnt == 0: first[0] = hx; first[1] = ly; first[2] = hz; first[3] = i
                cnt += 1
                if not dead and ((not use_hit) or hit[i]): dead = _hull(hx, ly, hz, eqh, False, hull_pad)
            elif (not use_hit) or hit[i]:
                dead = True
    return cnt, dead


@nb.njit(cache=True)
def candidates_test(S, R, t, z_target, m, use_hull, hull_pad, use_hit, hit, eqh, eq1, eq2, chunk, iters,
                    PAD_X, FING_OUT, FING_Y, PALM_Z, TIP_Z, HAND_X, HAND_Y, HAND_Z0):
    """sample.candidates' pose test for all K poses.  S (n, 3) float32 surface points; R (K, 3, 3), t (K, 3) float32.
    -> ok (K,) bool, sx, sz (K,) float32 (the shifts along x and z).
    The numpy code tests the points in each piece's box against the piece's hull in one product per chunk of `chunk`
    poses; a product with a single row rounds differently.  So points are tested at once with the many-row rounding,
    the box points of each piece are counted per chunk, and when a chunk had exactly one, that point is tested again
    with the single-row rounding."""
    n = S.shape[0]; K = R.shape[0]
    ok = np.zeros(K, np.bool_); sxo = np.zeros(K, np.float32); szo = np.zeros(K, np.float32)
    c_slab = f32(FING_Y + m); c_fy = f32(FING_Y); c_fo = f32(FING_OUT); c_bz0 = f32(PALM_Z - 0.03); c_tz = f32(TIP_Z)
    c_px0 = f32(PAD_X - m); c_fo1 = f32(FING_OUT + m); c_fz0 = f32(0.0585 - m); c_tz1 = f32(TIP_Z + m)
    c_px = f32(PAD_X); c_pz = f32(PALM_Z); c_zt = f32(z_target)
    c_hy = f32(HAND_Y + m); c_hx = f32(HAND_X + m); c_hz0 = f32(HAND_Z0 - m); c_hz1 = f32(PALM_Z + m)
    zero = f32(0.0); one = f32(1.0); two = f32(2.0)
    bx = np.empty(n, np.float32); by = np.empty(n, np.float32); bz = np.empty(n, np.float32); bidx = np.empty(n, np.int64)
    gx = np.empty(n, np.float32); gz = np.empty(n, np.float32)
    LY = np.empty(n, np.float32); S0 = np.ascontiguousarray(S[:, 0]); S1 = np.ascontiguousarray(S[:, 1]); S2 = np.ascontiguousarray(S[:, 2])
    nbq = np.zeros(chunk, np.int64); h1 = np.zeros(chunk, np.bool_); h2 = np.zeros(chunk, np.bool_); bq = np.zeros(chunk, np.bool_)
    hidx = np.empty(n, np.int64); hc = np.zeros(chunk, np.int64); hd = np.zeros(chunk, np.bool_); done = np.zeros(chunk, np.bool_); hf = np.zeros((chunk, 4), np.float32)
    for s0 in range(0, K, chunk):
        k_ = min(chunk, K - s0)
        n1 = 0; n2 = 0; q1 = 0; q2 = 0; p1 = np.zeros(4, np.float32); p2 = np.zeros(4, np.float32); i1 = 0; i2 = 0
        for q in range(k_):
            k = s0 + q
            r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2 = _pose(R, t, k)
            nbn = 0
            for i in range(n):                                          # R[:, :, 1] @ S.T (numpy's own loop) - tl
                LY[i] = ((r01 * S0[i] + r11 * S1[i]) + r21 * S2[i]) - tl1
            for i in range(n):                                          # branch-free compaction of the slab |y| < c_slab
                bidx[nbn] = i
                nbn += abs(LY[i]) < c_slab
            for e in range(nbn):
                i = bidx[e]; s_0 = S0[i]; s_1 = S1[i]; s_2 = S2[i]
                bx[e] = ((r00 * s_0 + r10 * s_1) + r20 * s_2) - tl0
                by[e] = LY[i]
                bz[e] = ((r02 * s_0 + r12 * s_1) + r22 * s_2) - tl2
            nband = 0                                                   # the band |y| < c_fy, for the centring passes
            for e in range(nbn):
                gx[nband] = bx[e]; gz[nband] = bz[e]; nband += abs(by[e]) < c_fy
            sx = zero; sz = zero
            for it in range(iters):
                cnt = 0; xmin = one; xmax = -one; zmin = one
                for e in range(nband):
                    x = gx[e] - sx; zz = gz[e] - sz
                    c = (abs(x) < c_fo) & (zz > c_bz0) & (zz < c_tz)
                    cnt += c
                    xmin = min(xmin, x if c else one); xmax = max(xmax, x if c else -one); zmin = min(zmin, zz if c else one)
                if cnt > 0:
                    sx = sx + (xmin + xmax) / two
                    sz = sz + (zmin - c_zt)
            sxo[k] = sx; szo[k] = sz
            nb_ = 0; a1 = False; a2 = False; bad = False
            for e in range(nbn):
                x = bx[e] - sx; zz = bz[e] - sz; ax = abs(x); ay = abs(by[e])
                if (ax > c_px0) & (ax < c_fo1) & (zz > c_fz0) & (zz < c_tz1):
                    if use_hull:
                        if x < zero:
                            if n1 == 0: q1 = q; p1[0] = x; p1[1] = by[e]; p1[2] = zz; i1 = bidx[e]
                            n1 += 1
                            if not a1 and ((not use_hit) or hit[bidx[e]]): a1 = _hull(x, by[e], zz, eq1, False, hull_pad)
                        else:
                            if n2 == 0: q2 = q; p2[0] = x; p2[1] = by[e]; p2[2] = zz; i2 = bidx[e]
                            n2 += 1
                            if not a2 and ((not use_hit) or hit[bidx[e]]): a2 = _hull(x, by[e], zz, eq2, False, hull_pad)
                    elif (not use_hit) or hit[bidx[e]]:
                        bad = True
                nb_ += (ax < c_px) & (ay < c_fy) & (zz > c_pz) & (zz < c_tz)
            nbq[q] = nb_; h1[q] = a1; h2[q] = a2; bq[q] = bad
            # the hand stage at once while this pose's y coordinates are at hand, if the pose is alive so far (a chunk's
            # lone finger-box point, tested again below, can still change that)
            done[q] = False
            if nb_ >= 3 and not (a1 or a2 or bad):
                hc[q], hd[q] = _hand(S0, S1, S2, LY, hidx, r00, r10, r20, r02, r12, r22, tl0, tl2, sx, sz, c_hy, c_hx, c_hz0, c_hz1,
                                     use_hull, hull_pad, use_hit, hit, eqh, hf[q]); done[q] = True
        if n1 == 1: h1[q1] = ((not use_hit) or hit[i1]) and _hull(p1[0], p1[1], p1[2], eq1, True, hull_pad)
        if n2 == 1: h2[q2] = ((not use_hit) or hit[i2]) and _hull(p2[0], p2[1], p2[2], eq2, True, hull_pad)
        nh = 0
        for q in range(k_):
            k = s0 + q
            ok[k] = (nbq[q] >= 3) and not (h1[q] or h2[q] or bq[q])
            if ok[k]:
                if not done[q]:                                         # became alive through the lone point's retest
                    r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2 = _pose(R, t, k)
                    for i in range(n): LY[i] = ((r01 * S0[i] + r11 * S1[i]) + r21 * S2[i]) - tl1
                    hc[q], hd[q] = _hand(S0, S1, S2, LY, hidx, r00, r10, r20, r02, r12, r22, tl0, tl2, sxo[k], szo[k], c_hy, c_hx, c_hz0, c_hz1,
                                         use_hull, hull_pad, use_hit, hit, eqh, hf[q])
                nh += hc[q]
        if use_hull and nh == 1:                                        # the alive poses had one hand-box point in all
            for q in range(k_):
                if ok[s0 + q] and hc[q] == 1:
                    oi = np.int64(hf[q, 3])
                    hd[q] = ((not use_hit) or hit[oi]) and _hull(hf[q, 0], hf[q, 1], hf[q, 2], eqh, True, hull_pad)
        for q in range(k_):
            if ok[s0 + q] and hd[q]: ok[s0 + q] = False
    return ok, sxo, szo


@nb.njit(cache=True)
def features_raw(S, N, R, t, use_w, w, FX0, FX1, FY, FZ0, TZ, PZ, BIG):
    """rank.features' per-pose numbers for all K poses, before numpy's final where/clip.  S, N (n, 3) float32; R (K, 3, 3),
    t (K, 3) float32; w (n,) float32 part weights (use_w).  Points outside |x| < 0.087, 0.0295 < z < 0.133 in the
    gripper frame are skipped: they are not between the fingers, not 'near', and at least 2 cm from the finger boxes
    (the score only uses min(finger distance, 2 cm)).
    -> fing, xmin, xmax, ymin, ymax, s_lo, s_hi (float32 sums of |n.x| over the two contact slabs), c_lo, c_hi (counts),
       zext (float32), s_w (float32 sum of w near the gripper), c_w."""
    n = S.shape[0]; K = R.shape[0]
    fing = np.empty(K, np.float32); xmn = np.empty(K, np.float32); xmx = np.empty(K, np.float32); ymn = np.empty(K, np.float32); ymx = np.empty(K, np.float32)
    slo = np.zeros(K, np.float32); shi = np.zeros(K, np.float32); clo = np.zeros(K, np.int64); chi = np.zeros(K, np.int64)
    zext = np.empty(K, np.float32); sw = np.zeros(K, np.float32); cw = np.zeros(K, np.int64)
    fx0 = f32(FX0); fx1 = f32(FX1); fy = f32(FY); fz0 = f32(FZ0); tz = f32(TZ); pz = f32(PZ); big = f32(BIG); zero = f32(0.0)
    d3 = f32(0.003); n08 = f32(0.08); n03 = f32(0.03); n13 = f32(0.13)
    PX = f32(0.087); PZ0 = f32(0.0295); PZ1 = f32(0.133)
    S0 = np.ascontiguousarray(S[:, 0]); S1 = np.ascontiguousarray(S[:, 1]); S2 = np.ascontiguousarray(S[:, 2])
    LX = np.empty(n, np.float32); LZ = np.empty(n, np.float32); MK = np.empty(n, np.bool_)
    sl_i = np.empty(n, np.int64); sl_x = np.empty(n, np.float32); sl_z = np.empty(n, np.float32); sl_a = np.empty(n, np.float32)
    lo_i = np.empty(n, np.int64); lo_v = np.empty(n, np.float32); hi_i = np.empty(n, np.int64); hi_v = np.empty(n, np.float32)
    nw_i = np.empty(n, np.int64); nw_v = np.empty(n, np.float32)
    for k in range(K):
        r00 = R[k, 0, 0]; r10 = R[k, 1, 0]; r20 = R[k, 2, 0]
        r01 = R[k, 0, 1]; r11 = R[k, 1, 1]; r21 = R[k, 2, 1]
        r02 = R[k, 0, 2]; r12 = R[k, 1, 2]; r22 = R[k, 2, 2]
        t0 = t[k, 0]; t1 = t[k, 1]; t2 = t[k, 2]
        tl0 = (t0 * r00 + t1 * r10) + t2 * r20; tl1 = (t0 * r01 + t1 * r11) + t2 * r21; tl2 = (t0 * r02 + t1 * r12) + t2 * r22
        for i in range(n):                                   # matmul(S, R) (sgemm): fma(s2, r2j, fma(s1, r1j, s0 r0j)) - tl
            x = _fma32(S2[i], r20, _fma32(S1[i], r10, S0[i] * r00)) - tl0
            z = _fma32(S2[i], r22, _fma32(S1[i], r12, S0[i] * r02)) - tl2
            LX[i] = x; LZ[i] = z
            MK[i] = (abs(x) < PX) & (z > PZ0) & (z < PZ1)
        fm2 = big * big; x_mn = big; x_mx = -big; y_mn = big; y_mx = -big; ns = 0; nw = 0
        for i in range(n):
            if not MK[i]: continue
            x = LX[i]; ax = abs(x); z = LZ[i]
            y = _fma32(S2[i], r21, _fma32(S1[i], r11, S0[i] * r01)) - tl1; ay = abs(y)
            a = max(max(fx0 - ax, ax - fx1), zero); b = max(ay - fy, zero); c = max(max(fz0 - z, z - tz), zero)
            d2 = (a * a + b * b) + c * c                     # min of sqrt = sqrt of min (sqrt is monotone): one sqrt per pose
            if d2 < fm2: fm2 = d2
            if (ax < fx0) & (z > pz) & (z < tz):
                if y < y_mn: y_mn = y
                if y > y_mx: y_mx = y
                if ay < fy:
                    if x < x_mn: x_mn = x
                    if x > x_mx: x_mx = x
                    sl_i[ns] = i; sl_x[ns] = x; sl_z[ns] = z
                    sl_a[ns] = abs((N[i, 0] * r00 + N[i, 1] * r10) + N[i, 2] * r20)     # matmul(N, R[:, :, 0:1]): numpy's loop
                    ns += 1
            if use_w and (ax < n08) & (ay < n03) & (z > n03) & (z < n13):
                nw_i[nw] = i; nw_v[nw] = w[i]; nw += 1
        fing[k] = np.sqrt(fm2); xmn[k] = x_mn; xmx[k] = x_mx; ymn[k] = y_mn; ymx[k] = y_mx
        nl = 0; nhh = 0; lzmn = big; lzmx = -big; hzmn = big; hzmx = -big
        tlo = x_mn + d3; thi = x_mx - d3
        for e in range(ns):
            if sl_x[e] < tlo:
                lo_i[nl] = sl_i[e]; lo_v[nl] = sl_a[e]; nl += 1
                if sl_z[e] < lzmn: lzmn = sl_z[e]
                if sl_z[e] > lzmx: lzmx = sl_z[e]
            if sl_x[e] > thi:
                hi_i[nhh] = sl_i[e]; hi_v[nhh] = sl_a[e]; nhh += 1
                if sl_z[e] < hzmn: hzmn = sl_z[e]
                if sl_z[e] > hzmx: hzmx = sl_z[e]
        clo[k] = nl; chi[k] = nhh
        if nl: slo[k] = _pwsum(lo_i, lo_v, nl, n)
        if nhh: shi[k] = _pwsum(hi_i, hi_v, nhh, n)
        zext[k] = min(lzmx - lzmn, hzmx - hzmn)
        if use_w:
            cw[k] = nw
            if nw: sw[k] = _pwsum(nw_i, nw_v, nw, n)
    return fing, xmn, xmx, ymn, ymx, slo, shi, clo, chi, zext, sw, cw


@nb.njit(cache=True)
def _tr(A, B, i, j, flip):
    """np.einsum("nij,nij->n", A, B) for one pair (float64, contiguous 3 x 3): numpy's SIMD loop, 2 lanes, a block of
    4 multiply-adds then the 9th element:  lane0 = p8 + (p0 + (p2 + (p4 + p6))), lane1 = p1 + (p3 + (p5 + p7)).
    flip: B @ diag(-1, -1, 1) (exact: its columns 0 and 1 change sign)."""
    p0 = A[i, 0, 0] * B[j, 0, 0]; p1 = A[i, 0, 1] * B[j, 0, 1]; p2 = A[i, 0, 2] * B[j, 0, 2]
    p3 = A[i, 1, 0] * B[j, 1, 0]; p4 = A[i, 1, 1] * B[j, 1, 1]; p5 = A[i, 1, 2] * B[j, 1, 2]
    p6 = A[i, 2, 0] * B[j, 2, 0]; p7 = A[i, 2, 1] * B[j, 2, 1]; p8 = A[i, 2, 2] * B[j, 2, 2]
    if flip:
        p0 = -p0; p1 = -p1; p3 = -p3; p4 = -p4; p6 = -p6; p7 = -p7
    l0 = p8 + (p0 + (p2 + (p4 + p6))); l1 = p1 + (p3 + (p5 + p7))
    return 0.0 + (l0 + l1)


@nb.njit(cache=True)
def rot_c(R, pr):
    """max(trace(A^T B), trace(A^T B diag(-1,-1,1))) per pair, rounded as rank.py's numpy expression."""
    m = pr.shape[0]; c = np.empty(m)
    for e in range(m):
        i = pr[e, 0]; j = pr[e, 1]
        c[e] = max(_tr(R, R, i, j, False), _tr(R, R, i, j, True))
    return c


@nb.njit(cache=True)
def _csr(K, pr, keep):
    """neighbour lists (both directions) of the kept pairs -> ptr (K + 1,), nbr."""
    deg = np.zeros(K + 1, np.int64)
    for e in range(pr.shape[0]):
        if keep[e]: deg[pr[e, 0] + 1] += 1; deg[pr[e, 1] + 1] += 1
    for k in range(K): deg[k + 1] += deg[k]
    nbr = np.empty(deg[K], np.int64); fill = deg[:K].copy()
    for e in range(pr.shape[0]):
        if keep[e]:
            a = pr[e, 0]; b = pr[e, 1]
            nbr[fill[a]] = b; fill[a] += 1; nbr[fill[b]] = a; fill[b] += 1
    return deg, nbr


@nb.njit(cache=True)
def spread_loop(K, pr, keep, srt, n_out):
    """rank.spread's greedy loop: take srt in order, skip those next to a taken one; then the skipped ones in order."""
    ptr, nbr = _csr(K, pr, keep)
    sup = np.zeros(K, np.bool_); out = np.empty(min(n_out, K), np.int64); n = 0
    for i in srt:
        if sup[i]: continue
        out[n] = i; n += 1
        if n >= n_out: break
        for e in range(ptr[i], ptr[i + 1]): sup[nbr[e]] = True
    if n < n_out:
        taken = np.zeros(K, np.bool_)
        for e in range(n): taken[out[e]] = True
        for i in srt:
            if n >= n_out: break
            if not taken[i]: out[n] = i; n += 1
    return out[:n]


@nb.njit(cache=True)
def widen_loop(K, pr, keep, order, head, byscore, n_out):
    """grasp.widen's loop (see there)."""
    ptr, nbr = _csr(K, pr, keep)
    taken = np.zeros(K, np.bool_); sup = np.zeros(K, np.bool_)
    out = np.empty(len(order) + K, np.int64); n = 0
    for e0 in range(head):
        i = order[e0]; out[n] = i; n += 1; taken[i] = True
        for e in range(ptr[i], ptr[i + 1]): sup[nbr[e]] = True
    for i in byscore:
        if n >= n_out: break
        if taken[i] or sup[i]: continue
        out[n] = i; n += 1; taken[i] = True
        for e in range(ptr[i], ptr[i + 1]): sup[nbr[e]] = True
    m = 0
    for e0 in range(head, len(order)):
        if m >= n_out - n: break
        i = order[e0]
        if not taken[i]: out[n + m] = i; m += 1
    n = n + max(m, 0)
    return out[:min(n, n_out)]


@nb.njit(cache=True)
def count_pairs(K, pr, keep):
    out = np.zeros(K)
    for e in range(pr.shape[0]):
        if keep[e]: out[pr[e, 0]] += 1.0; out[pr[e, 1]] += 1.0
    return out


@nb.njit(cache=True)
def refill_ok(N, okidx, cnt, flat, thr):
    """grasp.refill: for each surface point i, (N[okidx[nb_i]] @ N[i]).max() > thr over its neighbour list nb_i (cnt[i]
    entries of flat).  numpy's product: dgemv, fma(a2 v2, fma(a0 v0, a1 v1)); a single row: (a0 v0 + a1 v1) + a2 v2."""
    n = cnt.shape[0]; out = np.zeros(n, np.bool_); pos = 0
    for i in range(n):
        m = cnt[i]
        if m == 0: continue
        v0 = N[i, 0]; v1 = N[i, 1]; v2 = N[i, 2]; mx = -np.inf
        for e in range(pos, pos + m):
            j = okidx[flat[e]]; a0 = N[j, 0]; a1 = N[j, 1]; a2 = N[j, 2]
            if m == 1: d = (a0 * v0 + a1 * v1) + a2 * v2
            else: d = _fma64(a2, v2, _fma64(a0, v0, a1 * v1))
            if d > mx: mx = d
        out[i] = mx > thr
        pos += m
    return out


# ---- camera._score's 5 nearest image neighbours: fast-robotiq's grid kNN (fast/programs/robotiq/fastk.py, board
#      1120-184345-920), same distances and order as cKDTree(I).query(Q, k) ----
@nb.njit(cache=True)
def _ins(d, jj, k, s, i):
    c = k - 1
    while c > 0 and (d[c - 1] > s or (d[c - 1] == s and jj[c - 1] > i)):
        d[c] = d[c - 1]; jj[c] = jj[c - 1]; c -= 1
    d[c] = s; jj[c] = i


@nb.njit(cache=True)
def knn(I, Q, k):
    """k nearest neighbours (2-D) of each row of Q among the rows of I -> distances (sqrt(dx^2 + dy^2), as scipy's
    cKDTree computes them), indices; ascending distance (ties: lower index first).  A uniform grid, searched in rings
    until the k-th distance is certain."""
    nq = Q.shape[0]; n = I.shape[0]; D = np.full((nq, k), np.inf); J = np.full((nq, k), n, np.int64)
    if n == 0: return D, J
    x0 = I[0, 0]; x1 = I[0, 0]; y0 = I[0, 1]; y1 = I[0, 1]
    for i in range(n):
        x0 = min(x0, I[i, 0]); x1 = max(x1, I[i, 0]); y0 = min(y0, I[i, 1]); y1 = max(y1, I[i, 1])
    h = max(np.sqrt((x1 - x0) * (y1 - y0) / max(n, 1)) * 2.0, 1e-9)
    nx = min(int((x1 - x0) / h) + 1, 4096); ny = min(int((y1 - y0) / h) + 1, 4096)
    hx = (x1 - x0) / nx + 1e-12; hy = (y1 - y0) / ny + 1e-12; hm = min(hx, hy)
    head = np.full(nx * ny, -1, np.int64); nxt = np.full(n, -1, np.int64)
    for i in range(n - 1, -1, -1):
        cx = min(int((I[i, 0] - x0) / hx), nx - 1); cy = min(int((I[i, 1] - y0) / hy), ny - 1); c = cx * ny + cy
        nxt[i] = head[c]; head[c] = i
    for a in range(nq):
        qx = Q[a, 0]; qy = Q[a, 1]; d = D[a]; jj = J[a]
        cx = min(max(int((qx - x0) / hx), 0), nx - 1); cy = min(max(int((qy - y0) / hy), 0), ny - 1)
        r = 0
        while True:
            for ix in range(cx - r, cx + r + 1):
                if ix < 0 or ix >= nx: continue
                for iy in range(cy - r, cy + r + 1):
                    if iy < 0 or iy >= ny: continue
                    if abs(ix - cx) != r and abs(iy - cy) != r: continue
                    i = head[ix * ny + iy]
                    while i >= 0:
                        dx = qx - I[i, 0]; dy = qy - I[i, 1]; s = 0.0; s += dx * dx; s += dy * dy
                        if s < d[k - 1] or (s == d[k - 1] and i < jj[k - 1]): _ins(d, jj, k, s, i)
                        i = nxt[i]
            # every point not yet seen lies more than r * hm away (the query's own cell is clamped into the grid, so
            # this holds for queries outside the points' box too, measured from the box)
            if (d[k - 1] < np.inf and np.sqrt(d[k - 1]) < r * hm - 1e-9) or (cx - r <= 0 and cy - r <= 0 and cx + r >= nx - 1 and cy + r >= ny - 1): break
            r += 1
        for c in range(k): d[c] = np.sqrt(d[c])
    return D, J


# entry points called from Python: first call under the compile lock
candidates_test = locked(candidates_test); features_raw = locked(features_raw); rot_c = locked(rot_c)
spread_loop = locked(spread_loop); widen_loop = locked(widen_loop); count_pairs = locked(count_pairs)
refill_ok = locked(refill_ok); knn_nb = knn; knn = locked(knn_nb)


@nb.njit(cache=True)
def _rownorm(P, c):
    """np.linalg.norm(P - c, axis=1): sqrt of the row's squares added in order."""
    m, d = P.shape; out = np.empty(m)
    for i in range(m):
        s = 0.0
        for j in range(d):
            v = P[i, j] - c[j]; s += v * v
        out[i] = np.sqrt(s)
    return out


@nb.njit(cache=True)
def kmeans_lab(P, k):
    """decompose._splitk's farthest-point start and 15 k-means steps on the feature rows P (m, d) -> labels, with the
    numbers of the numpy code (column means: rows added in order, then / count; distances: squares added in order;
    argmin / argmax: first; np.allclose: |new - cen| <= 1e-8 + 1e-5 |cen|)."""
    m, d = P.shape
    mu = np.zeros(d)
    for i in range(m):
        for j in range(d): mu[j] += P[i, j]
    for j in range(d): mu[j] = mu[j] / m
    c0 = np.empty(k, np.int64); c0[0] = np.argmax(_rownorm(P, mu))
    dmin = _rownorm(P, P[c0[0]])
    for t in range(1, k):
        c0[t] = np.argmax(dmin); dn = _rownorm(P, P[c0[t]])
        for i in range(m): dmin[i] = min(dmin[i], dn[i])
    cen = np.empty((k, d))
    for t in range(k): cen[t] = P[c0[t]]
    lab = np.zeros(m, np.int64); new = np.empty((k, d)); cnt = np.zeros(k, np.int64)
    for it in range(15):
        for i in range(m):
            best = 0; bv = np.inf
            for t in range(k):
                s = 0.0
                for j in range(d):
                    v = P[i, j] - cen[t, j]; s += v * v
                if s < bv: bv = s; best = t
            lab[i] = best
        new[:, :] = 0.0; cnt[:] = 0
        for i in range(m):
            t = lab[i]; cnt[t] += 1
            for j in range(d): new[t, j] += P[i, j]
        for t in range(k):
            if cnt[t] > 0:
                for j in range(d): new[t, j] = new[t, j] / cnt[t]
            else:
                for j in range(d): new[t, j] = cen[t, j]
        close = True
        for t in range(k):
            for j in range(d):
                if not (abs(new[t, j] - cen[t, j]) <= 1e-8 + 1e-5 * abs(cen[t, j])): close = False
        if close: break
        cen[:, :] = new
    return lab


kmeans_lab = locked(kmeans_lab)


@nb.njit(cache=True)
def layering(U, D, cell, gap):
    """complete.layering with the numbers of the numpy code: for each direction u (rows of D), basis e1, e2 as
    complete.basis; ij = floor(U @ [e1 e2] / cell) (dgemm), h = U @ u (dgemv); per (ij) cell the front max(h); ->
    number of points more than gap behind their cell's front."""
    n = U.shape[0]; K = D.shape[0]; out = np.zeros(K); one = n == 1
    I0 = np.empty(n, np.int64); I1 = np.empty(n, np.int64); H = np.empty(n)
    for k in range(K):
        u0 = D[k, 0]; u1 = D[k, 1]; u2 = D[k, 2]
        if abs(u0) < 0.9: x0 = 1.0; x1 = 0.0
        else: x0 = 0.0; x1 = 1.0
        x2 = 0.0
        f0 = u1 * x2 - u2 * x1; f1 = u2 * x0 - u0 * x2; f2 = u0 * x1 - u1 * x0
        nf = np.sqrt((f0 * f0 + f1 * f1) + f2 * f2); f0 = f0 / nf; f1 = f1 / nf; f2 = f2 / nf
        g0 = u1 * f2 - u2 * f1; g1 = u2 * f0 - u0 * f2; g2 = u0 * f1 - u1 * f0
        lo0 = 1 << 60; hi0 = -(1 << 60); lo1 = 1 << 60; hi1 = -(1 << 60)
        for i in range(n):
            a0 = U[i, 0]; a1 = U[i, 1]; a2 = U[i, 2]
            if one:
                p = _fma64(a2, f2, _fma64(a0, f0, a1 * f1)); q = _fma64(a2, g2, _fma64(a0, g0, a1 * g1)); h = (a0 * u0 + a1 * u1) + a2 * u2
            else:
                p = _fma64(a2, f2, _fma64(a1, f1, a0 * f0)); q = _fma64(a2, g2, _fma64(a1, g1, a0 * g0)); h = _fma64(a2, u2, _fma64(a0, u0, a1 * u1))
            i0 = np.int64(np.floor(p / cell)); i1 = np.int64(np.floor(q / cell))
            I0[i] = i0; I1[i] = i1; H[i] = h
            lo0 = min(lo0, i0); hi0 = max(hi0, i0); lo1 = min(lo1, i1); hi1 = max(hi1, i1)
        w0 = hi0 - lo0 + 1; w1 = hi1 - lo1 + 1
        if w0 * w1 <= 8_000_000:
            mx = np.full(w0 * w1, -np.inf)
            for i in range(n):
                c = (I0[i] - lo0) * w1 + (I1[i] - lo1)
                if H[i] > mx[c]: mx[c] = H[i]
            cnt = 0
            for i in range(n):
                cnt += H[i] < mx[(I0[i] - lo0) * w1 + (I1[i] - lo1)] - gap
        else:                                         # sparse cells: group by sorting the keys
            key = I0 * 1000003 + I1; o = np.argsort(key); mxs = np.empty(n); cnt = 0; s = 0
            while s < n:
                e = s
                while e < n and key[o[e]] == key[o[s]]: e += 1
                m_ = -np.inf
                for t in range(s, e): m_ = max(m_, H[o[t]])
                for t in range(s, e): cnt += H[o[t]] < m_ - gap
                s = e
        out[k] = cnt
    return out


layering = locked(layering)


@nb.njit(cache=True)
def chord_ok(S, N, idx, r_cyl, max_w, cos_opp):
    """sample.chord_width(S, N, idx) < max_w (max_w below chord_width's own 8 cm reach), with the numbers of the numpy
    code: a hit is a point q with s = -(d . n) in (0.0005, max_w), |d + s n| < r_cyl and N[q] . n < cos_opp, d = S[q] - p.
    The numpy code finds the points through balls along the line that cover the cylinder up to 8 cm, so every hit with
    s < max_w is among them; here the points of the grid cells that meet the cylinder's box (grown by 1 mm) are tested,
    and an anchor stops at its first hit."""
    k = idx.shape[0]; n = S.shape[0]; out = np.zeros(k, np.bool_)
    if n == 0: return out
    g = 0.02; lo0 = S[0, 0]; lo1 = S[0, 1]; lo2 = S[0, 2]; hi0 = lo0; hi1 = lo1; hi2 = lo2
    for q in range(n):
        lo0 = min(lo0, S[q, 0]); lo1 = min(lo1, S[q, 1]); lo2 = min(lo2, S[q, 2]); hi0 = max(hi0, S[q, 0]); hi1 = max(hi1, S[q, 1]); hi2 = max(hi2, S[q, 2])
    while True:                                                 # at most ~4M cells (huge parts: coarser cells)
        nx = int((hi0 - lo0) / g) + 1; ny = int((hi1 - lo1) / g) + 1; nz = int((hi2 - lo2) / g) + 1
        if nx * ny * nz <= 4_000_000: break
        g *= 2
    cell = np.empty(n, np.int64); cnt = np.zeros(nx * ny * nz + 1, np.int64)
    for q in range(n):
        c = (min(int((S[q, 0] - lo0) / g), nx - 1) * ny + min(int((S[q, 1] - lo1) / g), ny - 1)) * nz + min(int((S[q, 2] - lo2) / g), nz - 1)
        cell[q] = c; cnt[c + 1] += 1
    for c in range(nx * ny * nz): cnt[c + 1] += cnt[c]
    order = np.empty(n, np.int64); fill = cnt[:-1].copy()
    for q in range(n): order[fill[cell[q]]] = q; fill[cell[q]] += 1
    m = r_cyl + 0.001
    for a in range(k):
        j = idx[a]; p0 = S[j, 0]; p1 = S[j, 1]; p2 = S[j, 2]; n0 = N[j, 0]; n1 = N[j, 1]; n2 = N[j, 2]
        e0 = p0 - max_w * n0; e1 = p1 - max_w * n1; e2 = p2 - max_w * n2
        a0 = max(int((min(p0, e0) - m - lo0) / g), 0) if min(p0, e0) - m > lo0 else 0
        a1 = max(int((min(p1, e1) - m - lo1) / g), 0) if min(p1, e1) - m > lo1 else 0
        a2 = max(int((min(p2, e2) - m - lo2) / g), 0) if min(p2, e2) - m > lo2 else 0
        b0 = min(int((max(p0, e0) + m - lo0) / g), nx - 1) if max(p0, e0) + m > lo0 else -1
        b1 = min(int((max(p1, e1) + m - lo1) / g), ny - 1) if max(p1, e1) + m > lo1 else -1
        b2 = min(int((max(p2, e2) + m - lo2) / g), nz - 1) if max(p2, e2) + m > lo2 else -1
        found = False
        for ix in range(a0, b0 + 1):
            for iy in range(a1, b1 + 1):
                for iz in range(a2, b2 + 1):
                    c = (ix * ny + iy) * nz + iz
                    for e in range(cnt[c], cnt[c + 1]):
                        q = order[e]
                        d0 = S[q, 0] - p0; d1 = S[q, 1] - p1; d2 = S[q, 2] - p2
                        s = -((d0 * n0 + d1 * n1) + d2 * n2)
                        if s > 0.0005 and s < max_w:
                            f0 = d0 + s * n0; f1 = d1 + s * n1; f2 = d2 + s * n2
                            if np.sqrt((f0 * f0 + f1 * f1) + f2 * f2) < r_cyl and ((N[q, 0] * n0 + N[q, 1] * n1) + N[q, 2] * n2) < cos_opp:
                                found = True; break
                    if found: break
                if found: break
            if found: break
        out[a] = found
    return out


chord_ok = locked(chord_ok)


@nb.njit(cache=True)
def pca_normals(X, nb):
    """Unit normal per point: the eigenvector of the smallest eigenvalue of its neighbours' covariance (cyclic Jacobi
    on the 3 x 3 matrix).  The fast version's replacement for the batched SVD (same direction up to sign and rounding)."""
    n, k = nb.shape; out = np.empty((n, 3))
    for i in range(n):
        m0 = 0.0; m1 = 0.0; m2 = 0.0
        for j in range(k): q = nb[i, j]; m0 += X[q, 0]; m1 += X[q, 1]; m2 += X[q, 2]
        m0 /= k; m1 /= k; m2 /= k
        A = np.zeros((3, 3))
        for j in range(k):
            q = nb[i, j]; d0 = X[q, 0] - m0; d1 = X[q, 1] - m1; d2 = X[q, 2] - m2
            A[0, 0] += d0 * d0; A[0, 1] += d0 * d1; A[0, 2] += d0 * d2; A[1, 1] += d1 * d1; A[1, 2] += d1 * d2; A[2, 2] += d2 * d2
        A[1, 0] = A[0, 1]; A[2, 0] = A[0, 2]; A[2, 1] = A[1, 2]
        V = np.eye(3)
        for sweep in range(12):
            off = abs(A[0, 1]) + abs(A[0, 2]) + abs(A[1, 2])
            if off < 1e-30: break
            for p in range(2):
                for q in range(p + 1, 3):
                    if abs(A[p, q]) < 1e-300: continue
                    th = (A[q, q] - A[p, p]) / (2 * A[p, q])
                    t = (1.0 if th >= 0 else -1.0) / (abs(th) + np.sqrt(th * th + 1)); c = 1 / np.sqrt(t * t + 1); s = t * c
                    for r in range(3):
                        arp = A[r, p]; arq = A[r, q]; A[r, p] = c * arp - s * arq; A[r, q] = s * arp + c * arq
                    for r in range(3):
                        apr = A[p, r]; aqr = A[q, r]; A[p, r] = c * apr - s * aqr; A[q, r] = s * apr + c * aqr
                    for r in range(3):
                        vrp = V[r, p]; vrq = V[r, q]; V[r, p] = c * vrp - s * vrq; V[r, q] = s * vrp + c * vrq
        b = 0
        if A[1, 1] < A[b, b]: b = 1
        if A[2, 2] < A[b, b]: b = 2
        nr = np.sqrt(V[0, b] ** 2 + V[1, b] ** 2 + V[2, b] ** 2)
        out[i, 0] = V[0, b] / nr; out[i, 1] = V[1, b] / nr; out[i, 2] = V[2, b] / nr
    return out


pca_normals = locked(pca_normals)


# ---- the given points against candidate poses (ptjudge.between, ptcontact.patch, observe.clearance; coordinator 2026-11-21) ----
# The numpy code forms gripper-frame coordinates with numpy's own matmul loop (a strided operand keeps BLAS out):
# ((a0 b0 + a1 b1) + a2 b2) - tl, tl from einsum (see _pose).  The reductions over the points (count, min, max) do not
# depend on the order of the points, so a plain loop over poses and points gives the same numbers.

@nb.njit(cache=True)
def between_k(X, R, t, FY, PX, PZ, TZ):
    """ptjudge.between: X (n, 3) float32, R (K, 3, 3), t (K, 3) float32 -> (K,) int32."""
    n = X.shape[0]; K = R.shape[0]; out = np.zeros(K, np.int32)
    cfy = f32(FY); cpx = f32(PX); cpz = f32(PZ); ctz = f32(TZ)
    X0 = np.ascontiguousarray(X[:, 0]); X1 = np.ascontiguousarray(X[:, 1]); X2 = np.ascontiguousarray(X[:, 2])
    for k in range(K):
        r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2 = _pose(R, t, k)
        c = 0
        for i in range(n):
            y = ((r01 * X0[i] + r11 * X1[i]) + r21 * X2[i]) - tl1
            if not (abs(y) < cfy): continue
            x = ((r00 * X0[i] + r10 * X1[i]) + r20 * X2[i]) - tl0
            if not (abs(x) < cpx): continue
            z = ((r02 * X0[i] + r12 * X1[i]) + r22 * X2[i]) - tl2
            if z > cpz and z < ctz: c += 1
        out[k] = c
    return out


@nb.njit(cache=True)
def patch_k(X, R, t, FY, PX, PZ, TZ, BAND):
    """ptcontact.patch: X (n, 3) float32, R (K, 3, 3), t (K, 3) float32 -> (K, 2) int32."""
    n = X.shape[0]; K = R.shape[0]; out = np.zeros((K, 2), np.int32)
    cfy = f32(FY); cpx = f32(PX); cpz = f32(PZ); ctz = f32(TZ); cband = f32(BAND); big = f32(9.0)
    X0 = np.ascontiguousarray(X[:, 0]); X1 = np.ascontiguousarray(X[:, 1]); X2 = np.ascontiguousarray(X[:, 2])
    buf = np.empty(n, np.float32); LY = np.empty(n, np.float32); bidx = np.empty(n + 1, np.int64)
    for k in range(K):
        r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2 = _pose(R, t, k)
        m = 0; xmin = big; xmax = -big
        for i in range(n): LY[i] = ((r01 * X0[i] + r11 * X1[i]) + r21 * X2[i]) - tl1
        nb_ = 0
        for i in range(n):                                              # branch-free compaction of the slab |y| < FING_Y
            bidx[nb_] = i
            nb_ += abs(LY[i]) < cfy
        for e in range(nb_):
            i = bidx[e]
            x = ((r00 * X0[i] + r10 * X1[i]) + r20 * X2[i]) - tl0
            if not (abs(x) < cpx): continue
            z = ((r02 * X0[i] + r12 * X1[i]) + r22 * X2[i]) - tl2
            if z > cpz and z < ctz:
                buf[m] = x; m += 1
                if x < xmin: xmin = x
                if x > xmax: xmax = x
        a = f32(xmin + cband); b = f32(xmax - cband); lo = 0; hi = 0
        for e in range(m):
            if buf[e] < a: lo += 1
            if buf[e] > b: hi += 1
        out[k, 0] = lo; out[k, 1] = hi
    return out


@nb.njit(cache=True)
def _planes32(a0, a1, a2, eq, d, one, stop):
    """max_j of (a . eq[j] + d[j]) in float32, rounded like numpy's Q @ eq.T + d through BLAS (sgemm; one: the product
    had a single row)."""
    best = f32(-np.inf)
    for j in range(eq.shape[0]):
        if one: v = (a0 * eq[j, 0] + a1 * eq[j, 1]) + a2 * eq[j, 2]       # measured on this machine's OpenBLAS (sgemv path): no fused multiply-add
        else: v = _fma32(a2, eq[j, 2], _fma32(a1, eq[j, 1], a0 * eq[j, 0]))
        v = f32(v + d[j])
        if v > best:
            best = v
            if best >= stop: return best       # the caller keeps a minimum that is already <= stop: this point cannot lower it
    return best


@nb.njit(cache=True)
def clearance_k(X, R, t, reach, lo, hi, glo, ghi, eq0, d0, eq1, d1, eq2, d2, chunk):
    """observe.clearance: X (n, 3) float32, R (K, 3, 3), t (K, 3) float32; lo, hi (3, 3) float32 the pieces' boxes grown
    by reach; glo, ghi (3,) their union; eq_q (p, 3), d_q (p,) float32 the pieces' hull planes -> (K, 3) float32.
    The numpy code sends the (point, pose) pairs of each chunk of `chunk` poses that fall in a piece's box through one
    BLAS product; a product with a single row rounds differently, so a chunk with exactly one pair is redone that way."""
    n = X.shape[0]; K = R.shape[0]; r = f32(reach); out = np.full((K, 3), r, np.float32)
    X0 = np.ascontiguousarray(X[:, 0]); X1 = np.ascontiguousarray(X[:, 1]); X2 = np.ascontiguousarray(X[:, 2])
    g1a = glo[1]; g1b = ghi[1]; g2a = glo[2]; g2b = ghi[2]; g0 = ghi[0]
    cnt = np.zeros(3, np.int64); fk = np.zeros(3, np.int64); fq = np.zeros((3, 3), np.float32)
    LY = np.empty(n, np.float32); bidx = np.empty(n + 1, np.int64)
    for s0 in range(0, K, chunk):
        cnt[:] = 0
        for k in range(s0, min(s0 + chunk, K)):
            r00, r10, r20, r01, r11, r21, r02, r12, r22, tl0, tl1, tl2 = _pose(R, t, k)
            for i in range(n): LY[i] = ((X0[i] * r01 + X1[i] * r11) + X2[i] * r21) - tl1
            nb_ = 0
            for i in range(n):                                          # branch-free compaction of the slab glo < y < ghi
                bidx[nb_] = i
                nb_ += (LY[i] > g1a) & (LY[i] < g1b)
            for e in range(nb_):
                i = bidx[e]; y = LY[i]
                z = ((X0[i] * r02 + X1[i] * r12) + X2[i] * r22) - tl2
                if not (z > g2a and z < g2b): continue
                x = ((X0[i] * r00 + X1[i] * r10) + X2[i] * r20) - tl0
                if not (abs(x) < g0): continue
                for q in range(3):
                    if x >= lo[q, 0] and y >= lo[q, 1] and z >= lo[q, 2] and x <= hi[q, 0] and y <= hi[q, 1] and z <= hi[q, 2]:
                        if cnt[q] == 0: fk[q] = k; fq[q, 0] = x; fq[q, 1] = y; fq[q, 2] = z
                        cnt[q] += 1
                        if q == 0: f = _planes32(x, y, z, eq0, d0, False, out[k, q])
                        elif q == 1: f = _planes32(x, y, z, eq1, d1, False, out[k, q])
                        else: f = _planes32(x, y, z, eq2, d2, False, out[k, q])
                        if f > r: f = r
                        if f < out[k, q]: out[k, q] = f
        for q in range(3):
            if cnt[q] == 1:
                if q == 0: f = _planes32(fq[q, 0], fq[q, 1], fq[q, 2], eq0, d0, True, f32(np.inf))
                elif q == 1: f = _planes32(fq[q, 0], fq[q, 1], fq[q, 2], eq1, d1, True, f32(np.inf))
                else: f = _planes32(fq[q, 0], fq[q, 1], fq[q, 2], eq2, d2, True, f32(np.inf))
                if f > r: f = r
                out[fk[q], q] = f
    return out


@nb.njit(cache=True)
def widen_far_loop(t, s, taken, dmin, n_have, n_out, mu, D, wide_r):
    """grasp.widen_far's loop: t (K, 3) float64 positions, s (K,) standardised scores, taken (K,) bool and dmin (K,)
    float64 as after the head (both are changed), n_have grasps taken so far.  Each step takes the first maximum of
    s + mu min(dmin, D) / D over the grasps not taken with dmin > wide_r, as np.argmax does; a NaN value or no finite
    value ends the loop, as there.  dmin is lowered by sqrt((dx dx + dy dy) + dz dz), numpy's np.linalg.norm(axis=1).
    -> the indices taken, in order."""
    K = t.shape[0]; out = np.empty(max(n_out - n_have, 0), np.int64); m = 0
    while n_have + m < n_out:
        best = -np.inf; bi = -1; nan = False
        for j in range(K):
            if taken[j] or not (dmin[j] > wide_r): continue
            v = s[j] + mu * min(dmin[j], D) / D
            if v != v: nan = True; break
            if v > best: best = v; bi = j
        if nan or bi < 0 or best == np.inf: break
        out[m] = bi; m += 1; taken[bi] = True
        b0 = t[bi, 0]; b1 = t[bi, 1]; b2 = t[bi, 2]
        for j in range(K):
            dx = t[j, 0] - b0; dy = t[j, 1] - b1; dz = t[j, 2] - b2
            d = np.sqrt((dx * dx + dy * dy) + dz * dz)
            if d < dmin[j]: dmin[j] = d
    return out[:m]


between_k = locked(between_k); patch_k = locked(patch_k); clearance_k = locked(clearance_k); widen_far_loop = locked(widen_far_loop)


# ---- tablestrip.strip's plane search and pview.gripper_state (coordinator 2026-11-21) ----
# Measured on this machine: a float64 (m, 3) @ (3,) product through BLAS (dgemv) rounds as fma(a2 b2, fma(a0 b0, a1 b1));
# np.einsum("kij,nj->kni", R, P) adds its three products as (r0 p0 + r2 p2) + r1 p1.

@nb.njit(cache=True)
def strip_best(U, PQ, NN, DD, valid, PT, OFF, LAM):
    """tablestrip.strip's search: for each sampled plane (NN[it], DD[it]) the score of the numpy loop
    (support count - LAM x unsupported inliers, from sd = U @ n + d); -> the index of the first best plane, or -1."""
    m = U.shape[0]; T = NN.shape[0]; E = PQ.shape[0]
    sd = np.empty(m); inl = np.empty(m, np.bool_); sup = np.empty(m, np.bool_); best = -np.inf; bi = -1
    for it in range(T):
        if not valid[it]: continue
        n0 = NN[it, 0]; n1 = NN[it, 1]; n2 = NN[it, 2]; d = DD[it]
        for i in range(m):
            v = _fma64(U[i, 2], n2, _fma64(U[i, 0], n0, U[i, 1] * n1)) + d
            sd[i] = v; inl[i] = abs(v) < PT; sup[i] = False
        for e in range(E):
            p = PQ[e, 0]
            if inl[p] and abs(sd[PQ[e, 1]]) > OFF: sup[p] = True
        ns = 0; nu = 0
        for i in range(m):
            if sup[i]: ns += 1
            elif inl[i]: nu += 1
        sc = ns - LAM * nu
        if sc > best: best = sc; bi = it
    return bi


@nb.njit(cache=True)
def _probe_states(R, t, k, P, C, a, e1, e2, pixel, cell, lo0, lo1, zmin, zmax, sil, tol, cnt):
    """states of the probes P of pose k (pview.Depth.state): cnt[0] += hidden (1), cnt[1] += known empty (-1)."""
    sh0 = zmin.shape[0]; sh1 = zmin.shape[1]
    for i in range(P.shape[0]):
        p0 = P[i, 0]; p1 = P[i, 1]; p2 = P[i, 2]
        d0 = (((R[k, 0, 0] * p0 + R[k, 0, 2] * p2) + R[k, 0, 1] * p1) + t[k, 0]) - C[0]
        d1 = (((R[k, 1, 0] * p0 + R[k, 1, 2] * p2) + R[k, 1, 1] * p1) + t[k, 1]) - C[1]
        d2 = (((R[k, 2, 0] * p0 + R[k, 2, 2] * p2) + R[k, 2, 1] * p1) + t[k, 2]) - C[2]
        z = _fma64(d2, a[2], _fma64(d0, a[0], d1 * a[1])); zz = max(z, 1e-6)
        u = np.floor(_fma64(d2, e1[2], _fma64(d0, e1[0], d1 * e1[1])) / zz / pixel / cell)
        v = np.floor(_fma64(d2, e2[2], _fma64(d0, e2[0], d1 * e2[1])) / zz / pixel / cell)
        ins = False; g0 = 0; g1 = 0
        if abs(u) < 4e18 and abs(v) < 4e18:                 # (numpy turns a value outside int64 into a cell outside the image)
            g0 = np.int64(u) - lo0; g1 = np.int64(v) - lo1
            ins = g0 >= 0 and g1 >= 0 and g0 < sh0 and g1 < sh1 and z > 0
        st = 1
        if ins:
            mn = zmin[g0, g1]; mx = zmax[g0, g1]
            if np.isfinite(mn):
                if z >= mn - tol and z <= mx + tol: st = 0
                if z < mn - tol: st = -1
            if not sil[g0, g1]: st = -1
        else:
            st = -1
        if st == 1: cnt[0] += 1
        elif st == -1: cnt[1] += 1


@nb.njit(cache=True)
def gripper_state_k(R, t, FP, HP, C, a, e1, e2, pixel, cell, lo0, lo1, zmin, zmax, sil, tol):
    """pview.gripper_state: R (K, 3, 3), t (K, 3) float64 -> (K, 3) float64: share of finger probes hidden, share of
    finger probes known empty, share of hand-front probes hidden."""
    K = R.shape[0]; out = np.zeros((K, 3)); cnt = np.zeros(2, np.int64); nf = FP.shape[0]; nh = HP.shape[0]
    for k in range(K):
        cnt[0] = 0; cnt[1] = 0
        _probe_states(R, t, k, FP, C, a, e1, e2, pixel, cell, lo0, lo1, zmin, zmax, sil, tol, cnt)
        out[k, 0] = cnt[0] / nf; out[k, 1] = cnt[1] / nf
        cnt[0] = 0; cnt[1] = 0
        _probe_states(R, t, k, HP, C, a, e1, e2, pixel, cell, lo0, lo1, zmin, zmax, sil, tol, cnt)
        out[k, 2] = cnt[0] / nh
    return out


strip_best = locked(strip_best); gripper_state_k = locked(gripper_state_k)
