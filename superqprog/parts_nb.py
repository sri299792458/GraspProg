"""(fast-shape) numba kernels for parts.py, bit-for-bit the same results as its numpy code:
best_box_xyz = parts._best_box_xyz (same sums in the same order, same first-maximum tie rule);
faces = parts._faces with parts._interval (stable sort, sequential cumulative sums, same midpoints)."""
import numpy as np
import numba as nb
from nbsum import pw_sum, fma


@nb.njit(cache=True)
def best_box_xyz(G):
    """-> (found, value, x0, x1, y0, y1, z0, z1).  Per x0 the first maximum in (dx, (y0, y1) in triu order, z1) order,
    taken when strictly above the best of the earlier x0; z0 = first minimum of the prefix sums up to z1.
    A (dx, y0, y1) column is skipped when the sum of the positive cells of its slab (an upper bound of any of its
    sub-box sums, padded for rounding) cannot beat the larger of this x0's maximum so far and the best of the earlier
    x0: such a column can never be the one returned, so the result is the same."""
    nx, ny, nz = G.shape
    Px = np.empty((nx + 1, ny, nz)); Pp = np.zeros((nx + 1, ny))       # Pp: prefix over x of the positive mass per y row
    for j in range(ny):
        for k in range(nz): Px[0, j, k] = 0.0; Px[1, j, k] = G[0, j, k]
    for i in range(1, nx):
        for j in range(ny):
            for k in range(nz): Px[i + 1, j, k] = Px[i, j, k] + G[i, j, k]
    for i in range(nx):
        for j in range(ny):
            s = 0.0
            for k in range(nz):
                if G[i, j, k] > 0: s += G[i, j, k]
            Pp[i + 1, j] = Pp[i, j] + s
    Cy = np.empty((ny + 1, nz)); Qy = np.empty(ny + 1)
    best = -np.inf; found = False; bx0 = bx1 = by0 = by1 = bz0 = bz1 = 0
    for x0 in range(nx):
        vmax = -np.inf; got = False; adx = ay0 = ay1 = az0 = az1 = 0
        for dx in range(nx - x0):
            for k in range(nz): Cy[0, k] = 0.0; Cy[1, k] = Px[x0 + 1 + dx, 0, k] - Px[x0, 0, k]
            for j in range(1, ny):
                for k in range(nz): Cy[j + 1, k] = Cy[j, k] + (Px[x0 + 1 + dx, j, k] - Px[x0, j, k])
            Qy[0] = 0.0
            for j in range(ny): Qy[j + 1] = Qy[j] + (Pp[x0 + 1 + dx, j] - Pp[x0, j])
            for y0 in range(ny):
                for y1 in range(y0, ny):
                    thr = vmax if vmax > best else best
                    ub = Qy[y1 + 1] - Qy[y0]
                    if got and ub * (1 + 1e-9) + 1e-12 < thr: continue
                    c = 0.0; mn = 0.0; mpos = 0
                    for z in range(nz):
                        col = Cy[y1 + 1, z] - Cy[y0, z]
                        c = col if z == 0 else c + col
                        v = c - mn
                        if v > vmax: vmax = v; got = True; adx = dx; ay0 = y0; ay1 = y1; az0 = mpos; az1 = z
                        if c < mn: mn = c; mpos = z + 1
        if got and vmax > best:
            best = vmax; found = True; bx0 = x0; bx1 = x0 + adx; by0 = ay0; by1 = ay1; bz0 = az0; bz1 = az1
    return found, best, bx0, bx1, by0, by1, bz0, bz1


@nb.njit(cache=True)
def _interval(c, v):
    """-> (ok, lo, hi) as parts._interval."""
    n = c.shape[0]
    o = np.argsort(c, kind="mergesort"); cs = c[o]; vs = v[o]
    S = np.empty(n + 1); S[0] = 0.0
    if n > 0: S[1] = vs[0]
    for i in range(1, n): S[i + 1] = S[i] + vs[i]
    gmax = -np.inf; j = -1; mn = 0.0
    for i in range(n):
        if i == 0: mn = S[0]
        elif S[i] < mn: mn = S[i]
        gi = S[i + 1] - mn
        if j < 0 or gi > gmax: gmax = gi; j = i
    if gmax <= 0: return False, 0.0, 0.0
    i0 = 0; smin = S[0]
    for i in range(1, j + 1):
        if S[i] < smin: smin = S[i]; i0 = i
    i1 = j
    lo = (cs[i0] + cs[i0 - 1]) / 2 if i0 > 0 else cs[i0] - 1e-3
    hi = (cs[i1] + cs[i1 + 1]) / 2 if i1 + 1 < n else cs[i1] + 1e-3
    return True, lo, hi


@nb.njit(cache=True)
def faces(X, val, lo, hi, rounds):
    """parts._faces: coordinate ascent on the six face positions.  lo, hi (3,) are changed in place."""
    n0 = X.shape[0]; cnt = 0
    for i in range(n0):
        if val[i] != 0: cnt += 1
    Xn = np.empty((cnt, 3)); vn = np.empty(cnt); q = 0
    for i in range(n0):
        if val[i] != 0:
            Xn[q, 0] = X[i, 0]; Xn[q, 1] = X[i, 1]; Xn[q, 2] = X[i, 2]; vn[q] = val[i]; q += 1
    cbuf = np.empty(cnt); vbuf = np.empty(cnt)
    for _ in range(rounds):
        moved = False
        for i in range(3):
            j = 1 if i == 0 else 0; k = 2 if i != 2 else 1
            m = 0
            for r in range(cnt):
                if Xn[r, j] > lo[j] and Xn[r, j] < hi[j] and Xn[r, k] > lo[k] and Xn[r, k] < hi[k]:
                    cbuf[m] = Xn[r, i]; vbuf[m] = vn[r]; m += 1
            if m < 2: continue
            ok, a, b = _interval(cbuf[:m].copy(), vbuf[:m].copy())
            if not ok: continue
            if abs(a - lo[i]) > 1e-9 or abs(b - hi[i]) > 1e-9: moved = True
            lo[i] = a; hi[i] = b
        if not moved: break


@nb.njit(cache=True)
def _interval_sorted(cs, vs):
    """parts._interval on points already in stable sorted order."""
    n = cs.shape[0]
    S = np.empty(n + 1); S[0] = 0.0
    if n > 0: S[1] = vs[0]
    for i in range(1, n): S[i + 1] = S[i] + vs[i]
    gmax = -np.inf; j = -1; mn = 0.0
    for i in range(n):
        if i == 0: mn = S[0]
        elif S[i] < mn: mn = S[i]
        gi = S[i + 1] - mn
        if j < 0 or gi > gmax: gmax = gi; j = i
    if gmax <= 0: return False, 0.0, 0.0
    i0 = 0; smin = S[0]
    for i in range(1, j + 1):
        if S[i] < smin: smin = S[i]; i0 = i
    i1 = j
    lo = (cs[i0] + cs[i0 - 1]) / 2 if i0 > 0 else cs[i0] - 1e-3
    hi = (cs[i1] + cs[i1 + 1]) / 2 if i1 + 1 < n else cs[i1] + 1e-3
    return True, lo, hi


@nb.njit(cache=True)
def faces_sorted(XS, VS, lo, hi, rounds):
    """parts._faces with the samples given per axis i in stable sorted order of their coordinate i: XS[i, c] (n,) the
    coordinate c of the samples in that order, VS[i] (n,) their values (a stable sort of a subset keeps the order of
    the full sort).  The points of the slab are gathered without branches."""
    n0 = XS.shape[2]
    cbuf = np.empty(n0); vbuf = np.empty(n0)
    for _ in range(rounds):
        moved = False
        for i in range(3):
            j = 1 if i == 0 else 0; k = 2 if i != 2 else 1
            Xi = XS[i, i]; Xj = XS[i, j]; Xk = XS[i, k]; val = VS[i]; lj = lo[j]; hj = hi[j]; lk = lo[k]; hk = hi[k]
            m = 0
            for r in range(n0):
                cbuf[m] = Xi[r]; vbuf[m] = val[r]
                m += (val[r] != 0) & (Xj[r] > lj) & (Xj[r] < hj) & (Xk[r] > lk) & (Xk[r] < hk)
            if m < 2: continue
            ok, a, b = _interval_sorted(cbuf[:m], vbuf[:m])
            if not ok: continue
            if abs(a - lo[i]) > 1e-9 or abs(b - hi[i]) > 1e-9: moved = True
            lo[i] = a; hi[i] = b
        if not moved: break


@nb.njit(cache=True)
def sort_columns(L):
    o = np.empty(L.shape, np.int64)
    for i in range(3): o[:, i] = np.argsort(L[:, i], kind="mergesort")
    return o


@nb.njit(cache=True)
def box_prep(flat, ing, L, n0, n1, n2, u, y, w, use_mu, face_margin):
    """The set-up of Fitter._box_in: -> (ok, c0 (3,), win, wout, wcov (cropped grids), sub (indices of the samples
    within face_margin of the uncovered inside samples))."""
    N = flat.shape[0]; ng = n0 * n1 * n2
    win = np.zeros(ng); any_ = False
    for i in range(N):
        if (not u[i]) and ing[i] and y[i]: win[flat[i]] += w[i]; any_ = True
    c0 = np.zeros(3, np.int64); c1 = np.zeros(3, np.int64)
    e = np.zeros((0, 0, 0)); sub = np.zeros(0, np.int64)
    if not any_: return False, c0, e, e, e, sub
    first = True
    for g in range(ng):
        if win[g] > 0:
            a0 = g // (n1 * n2); a1 = (g // n2) % n1; a2 = g % n2
            if first: c0[0] = a0; c0[1] = a1; c0[2] = a2; c1[0] = a0; c1[1] = a1; c1[2] = a2; first = False
            else:
                if a0 < c0[0]: c0[0] = a0
                if a1 < c0[1]: c0[1] = a1
                if a2 < c0[2]: c0[2] = a2
                if a0 > c1[0]: c1[0] = a0
                if a1 > c1[1]: c1[1] = a1
                if a2 > c1[2]: c1[2] = a2
    for d in range(3): c1[d] += 1
    wout = np.zeros(ng); wcov = np.zeros(ng)
    for i in range(N):
        if not ing[i]: continue
        g = flat[i]; a0 = g // (n1 * n2); a1 = (g // n2) % n1; a2 = g % n2
        if a0 < c0[0] or a0 >= c1[0] or a1 < c0[1] or a1 >= c1[1] or a2 < c0[2] or a2 >= c1[2]: continue
        if (not u[i]) and (not y[i]): wout[g] += w[i]
        if use_mu and u[i]: wcov[g] += w[i]
    m0 = c1[0] - c0[0]; m1 = c1[1] - c0[1]; m2 = c1[2] - c0[2]
    Wi = np.empty((m0, m1, m2)); Wo = np.empty((m0, m1, m2)); Wc = np.empty((m0, m1, m2))
    for a in range(m0):
        for b in range(m1):
            for c in range(m2):
                g = ((a + c0[0]) * n1 + (b + c0[1])) * n2 + (c + c0[2])
                Wi[a, b, c] = win[g]; Wo[a, b, c] = wout[g]; Wc[a, b, c] = wcov[g]
    lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for i in range(N):
        if (not u[i]) and y[i]:
            for d in range(3):
                if L[i, d] < lo[d]: lo[d] = L[i, d]
                if L[i, d] > hi[d]: hi[d] = L[i, d]
    for d in range(3): lo[d] = lo[d] - face_margin; hi[d] = hi[d] + face_margin
    cnt = 0
    keep = np.zeros(N, np.bool_)
    for i in range(N):
        if L[i, 0] > lo[0] and L[i, 0] < hi[0] and L[i, 1] > lo[1] and L[i, 1] < hi[1] and L[i, 2] > lo[2] and L[i, 2] < hi[2]:
            keep[i] = True; cnt += 1
    sub = np.empty(cnt, np.int64); q = 0
    for i in range(N):
        if keep[i]: sub[q] = i; q += 1
    return True, c0, Wi, Wo, Wc, sub


@nb.njit(cache=True)
def box_sums(Ls, ws, fis, fos, lo, hi):
    """a = ws[m & fis].sum(), o = ws[m & fos].sum() with m the samples strictly inside (lo, hi) (numpy's pairwise sums)."""
    n = Ls.shape[0]; ta = np.empty(n); to = np.empty(n); na = 0; no = 0
    for i in range(n):
        if Ls[i, 0] > lo[0] and Ls[i, 1] > lo[1] and Ls[i, 2] > lo[2] and Ls[i, 0] < hi[0] and Ls[i, 1] < hi[1] and Ls[i, 2] < hi[2]:
            if fis[i]: ta[na] = ws[i]; na += 1
            if fos[i]: to[no] = ws[i]; no += 1
    return pw_sum(ta[:na]), pw_sum(to[:no])


@nb.njit(cache=True)
def _spow(x, p):
    """numpy's array ** scalar: fast paths for 1, -1, 0, 0.5, 2, else pow."""
    if p == 1.0: return x
    if p == 2.0: return x * x
    if p == 0.5: return np.sqrt(x)
    if p == -1.0: return 1.0 / x
    if p == 0.0: return 1.0
    return x ** p


@nb.njit(cache=True)
def inside(X, a, p2, q, p1, R, t):
    """parts.inside: L = (X - t) @ R (BLAS: fma(d2, R2, fma(d1, R1, d0 R0))), inside the box |L| < a, then
    F = ((u0^p2 + u1^p2)^q) + u2^p1 < 0.9995 with u = |L| / a."""
    n = X.shape[0]; out = np.zeros(n, np.bool_)
    for i in range(n):
        d0 = X[i, 0] - t[0]; d1 = X[i, 1] - t[1]; d2 = X[i, 2] - t[2]
        l0 = fma(d2, R[2, 0], fma(d1, R[1, 0], d0 * R[0, 0]))
        l1 = fma(d2, R[2, 1], fma(d1, R[1, 1], d0 * R[0, 1]))
        l2 = fma(d2, R[2, 2], fma(d1, R[1, 2], d0 * R[0, 2]))
        if abs(l0) < a[0] and abs(l1) < a[1] and abs(l2) < a[2]:
            u0 = abs(l0) / a[0]; u1 = abs(l1) / a[1]; u2 = abs(l2) / a[2]
            F = _spow(_spow(u0, p2) + _spow(u1, p2), q) + _spow(u2, p1)
            out[i] = F < 0.9995
    return out


@nb.njit(cache=True)
def J(cnt, w, y, T, c):
    """Fitter.J: IoU - c * overlap, numpy's sums."""
    n = cnt.shape[0]; t1 = np.empty(n); t2 = np.empty(n); t3 = np.empty(n)
    for i in range(n):
        uu = cnt[i] > 0
        t1[i] = w[i] * (1.0 if (uu and y[i]) else 0.0); t2[i] = w[i] * (1.0 if uu else 0.0); t3[i] = w[i] * (1.0 if cnt[i] > 1 else 0.0)
    I = pw_sum(t1); P = pw_sum(t2)
    d = T + P - I
    if d < 1e-12: d = 1e-12
    v = I / d
    if c != 0:
        P2 = P
        if P2 < 1e-12: P2 = 1e-12
        v -= c * pw_sum(t3) / P2
    return v


@nb.njit(cache=True)
def iou_of(u, w, y, T):
    n = u.shape[0]; t1 = np.empty(n); t2 = np.empty(n)
    for i in range(n):
        t1[i] = w[i] * (1.0 if (u[i] and y[i]) else 0.0); t2[i] = w[i] * (1.0 if u[i] else 0.0)
    I = pw_sum(t1); P = pw_sum(t2); d = T + P - I
    if d < 1e-12: d = 1e-12
    return I / d


@nb.njit(cache=True)
def stable_argsort(x):
    """= np.argsort(x, kind="stable") for finite x, in expected linear time: a stable counting sort on the bucket
    floor((x - min) * scale) (monotone in x, so it never reorders), then a stable insertion sort inside each bucket."""
    n = x.shape[0]; o = np.empty(n, np.int64)
    if n == 0: return o
    lo = x[0]; hi = x[0]
    for i in range(n):
        if x[i] < lo: lo = x[i]
        if x[i] > hi: hi = x[i]
    nb_ = max(1, n // 2)
    sc = (nb_ - 1) / (hi - lo) if hi > lo else 0.0
    key = np.empty(n, np.int64); cnt = np.zeros(nb_ + 1, np.int64)
    for i in range(n):
        k = int(np.floor((x[i] - lo) * sc))
        if k < 0: k = 0
        if k > nb_ - 1: k = nb_ - 1
        key[i] = k; cnt[k + 1] += 1
    for b in range(nb_): cnt[b + 1] += cnt[b]
    pos = cnt.copy()
    for i in range(n):
        k = key[i]; o[pos[k]] = i; pos[k] += 1
    for b in range(nb_):
        s = cnt[b]; e = cnt[b + 1]
        for q in range(s + 1, e):
            v = o[q]; xv = x[v]; r = q - 1
            while r >= s and x[o[r]] > xv:
                o[r + 1] = o[r]; r -= 1
            o[r + 1] = v
    return o


@nb.njit(cache=True)
def presort(Ls):
    """-> order (3, n), XS (3, 3, n): per axis the stable sort order of the samples and the samples in that order."""
    n = Ls.shape[0]; order = np.empty((3, n), np.int64); XS = np.empty((3, 3, n))
    for i in range(3):
        o = stable_argsort(np.ascontiguousarray(Ls[:, i])); order[i] = o
        for q in range(n):
            r = o[q]; XS[i, 0, q] = Ls[r, 0]; XS[i, 1, q] = Ls[r, 1]; XS[i, 2, q] = Ls[r, 2]
    return order, XS


@nb.njit(cache=True)
def box_values(ws, fis, fos, us, r, mu, order):
    """val = where(fis, ws, 0) - r * where(fos, ws, 0) - mu * where(us, ws, 0), permuted per axis by order."""
    n = ws.shape[0]; val = np.empty(n)
    for i in range(n):
        val[i] = ((ws[i] if fis[i] else 0.0) - r * (ws[i] if fos[i] else 0.0)) - mu * (ws[i] if us[i] else 0.0)
    VS = np.empty((3, n))
    for a in range(3):
        for q in range(n): VS[a, q] = val[order[a, q]]
    return VS


@nb.njit(cache=True)
def presort_from(full, sub, L):
    """presort(L[sub]) from full[i] = stable order of all of L[:, i] (sub ascending): the full order restricted to sub
    is the stable order of the subset."""
    N = L.shape[0]; n = sub.shape[0]
    pos = np.full(N, -1, np.int64)
    for q in range(n): pos[sub[q]] = q
    order = np.empty((3, n), np.int64); XS = np.empty((3, 3, n))
    for i in range(3):
        m = 0
        for q in range(N):
            r = full[i, q]; p = pos[r]
            if p >= 0:
                order[i, m] = p; XS[i, 0, m] = L[r, 0]; XS[i, 1, m] = L[r, 1]; XS[i, 2, m] = L[r, 2]; m += 1
    return order, XS


@nb.njit(cache=True)
def full_order(L):
    o = np.empty((3, L.shape[0]), np.int64)
    for i in range(3): o[i] = stable_argsort(np.ascontiguousarray(L[:, i]))
    return o


@nb.njit(cache=True)
def frame_L(X, R, y):
    """L = X @ R (numpy's BLAS rule: fma(x2, r2, fma(x1, r1, x0 r0)); needs >= 2 rows) and the min / max of L over the
    rows with y."""
    N = X.shape[0]; L = np.empty((N, 3)); lo = np.full(3, np.inf); hi = np.full(3, -np.inf)
    for i in range(N):
        for c in range(3):
            v = fma(X[i, 2], R[2, c], fma(X[i, 1], R[1, c], X[i, 0] * R[0, c])); L[i, c] = v
            if y[i]:
                if v < lo[c]: lo[c] = v
                if v > hi[c]: hi[c] = v
    return L, lo, hi


@nb.njit(cache=True)
def frame_bin(L, lo, h, n0, n1, n2):
    """idx = floor((L - lo) / h); ing = all 0 <= idx < n; flat = ravel_multi_index(clip(idx, 0, n - 1))."""
    N = L.shape[0]; ing = np.empty(N, np.bool_); flat = np.empty(N, np.int64)
    for i in range(N):
        a = int(np.floor((L[i, 0] - lo[0]) / h)); b = int(np.floor((L[i, 1] - lo[1]) / h)); c = int(np.floor((L[i, 2] - lo[2]) / h))
        ing[i] = (0 <= a < n0) and (0 <= b < n1) and (0 <= c < n2)
        a = min(max(a, 0), n0 - 1); b = min(max(b, 0), n1 - 1); c = min(max(c, 0), n2 - 1)
        flat[i] = (a * n1 + b) * n2 + c
    return ing, flat
