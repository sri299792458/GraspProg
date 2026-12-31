"""(fast-shape) numba kernels for sqfit.refine_fast with tapered parts.  Every value is computed with the same
floating-point operations in the same order as the numpy code in sqfit.py (_pairs_forward, _pairs_backward and the
loop body of refine_fast), so the results are bit-for-bit the same:
  - elementwise + - * / sqrt exp log are IEEE / the same libm calls as numpy's on this machine (no AVX-512 here);
  - np.einsum("mj,mji->mi") is ((d0 R0 + d1 R1) + d2 R2); np.einsum("mij,mj->mi") is ((R0 g0 + R2 g2) + R1 g1);
  - np.bincount adds in input order; np.sum is numpy's pairwise sum (nbsum.pw_sum);
  - tanh is NOT the same in numba, so the sigmoid stays in numpy between the two kernels.
Checked against the numpy code on whole programs (fast/work/shape/dump.py --cmp)."""
import numpy as np
import numba as nb
from nbsum import pw_sum, fma
from libm_nb import sin as _sin, cos as _cos

NCOL = 28   # cache columns: xd0-2 fx fy kk0 kk1 okx oky xl0-2 lnu0-2 ux uy A lnA Ae wz F lnF f r0 e1 e2 a3


@nb.njit(cache=True)
def forward(Xp, pk, t, R, a, la, e, k, s, C, local=None):
    """Per pair m (point Xp[m], part pk[m]): s[m] and the cache row C[m] (see _pairs_forward with a taper)."""
    for m in range(Xp.shape[0]):
        p = pk[m]
        if local is not None:
            xd0, xd1, xd2 = local[m, 0], local[m, 1], local[m, 2]
        else:
            d0 = Xp[m, 0] - t[p, 0]; d1 = Xp[m, 1] - t[p, 1]; d2 = Xp[m, 2] - t[p, 2]
            xd0 = (d0 * R[p, 0, 0] + d1 * R[p, 1, 0]) + d2 * R[p, 2, 0]
            xd1 = (d0 * R[p, 0, 1] + d1 * R[p, 1, 1]) + d2 * R[p, 2, 1]
            xd2 = (d0 * R[p, 0, 2] + d1 * R[p, 1, 2]) + d2 * R[p, 2, 2]
        a3 = a[p, 2]; zn = xd2 / a3
        fx = 1 + k[p, 0] * zn; fy = 1 + k[p, 1] * zn
        cx = fx < 0.05; cy = fy < 0.05
        if cx: fx = 0.05
        if cy: fy = 0.05
        xl0 = xd0 / fx; xl1 = xd1 / fy; xl2 = xd2
        v0 = abs(xl0); v1 = abs(xl1); v2 = abs(xl2)
        if v0 < 1e-9: v0 = 1e-9
        if v1 < 1e-9: v1 = 1e-9
        if v2 < 1e-9: v2 = 1e-9
        lnu0 = np.log(v0) - la[p, 0]; lnu1 = np.log(v1) - la[p, 1]; lnu2 = np.log(v2) - la[p, 2]
        e1 = e[p, 0]; e2 = e[p, 1]
        ux = np.exp(lnu0 * (2 / e2)); uy = np.exp(lnu1 * (2 / e2)); A = ux + uy
        if A < 1e-30: A = 1e-30
        lnA = np.log(A); Ae = np.exp(lnA * (e2 / e1)); wz = np.exp(lnu2 * (2 / e1))
        F = Ae + wz
        if F < 1e-30: F = 1e-30
        lnF = np.log(F); f = np.exp(lnF * (-e1 / 2))
        r0 = np.sqrt((xl0 * xl0 + xl1 * xl1) + xl2 * xl2)
        if r0 < 1e-12: r0 = 1e-12
        s[m] = r0 * (1 - f)
        c = C[m]
        c[0] = xd0; c[1] = xd1; c[2] = xd2; c[3] = fx; c[4] = fy
        c[5] = 0.0 if cx else k[p, 0]; c[6] = 0.0 if cy else k[p, 1]
        c[7] = 0.0 if cx else 1.0; c[8] = 0.0 if cy else 1.0
        c[9] = xl0; c[10] = xl1; c[11] = xl2; c[12] = lnu0; c[13] = lnu1; c[14] = lnu2
        c[15] = ux; c[16] = uy; c[17] = A; c[18] = lnA; c[19] = Ae; c[20] = wz; c[21] = F
        c[22] = lnF; c[23] = f; c[24] = r0; c[25] = e1; c[26] = e2; c[27] = a3


@nb.njit(cache=True)
def backward(g, C, pk, R, K, G, rows=None):
    """_pairs_backward with a taper: G (K, 13) accumulates t(3) w(3) la(3) e(2) k(2) per part, pairs in order (the
    running sums of a part are held in registers while its pairs come one after another; the additions are the same)."""
    for j in range(K):
        for q in range(13): G[j, q] = 0.0
    cur = -1
    a0 = a1 = a2 = a3_ = a4 = a5 = a6 = a7 = a8 = a9 = a10 = a11 = a12 = 0.0
    r00 = r01 = r02 = r10 = r11 = r12 = r20 = r21 = r22 = 0.0
    for m in range(g.shape[0]):
        p = pk[m]
        if p != cur:
            if cur >= 0:
                G[cur, 0] = a0; G[cur, 1] = a1; G[cur, 2] = a2; G[cur, 3] = a3_; G[cur, 4] = a4; G[cur, 5] = a5; G[cur, 6] = a6
                G[cur, 7] = a7; G[cur, 8] = a8; G[cur, 9] = a9; G[cur, 10] = a10; G[cur, 11] = a11; G[cur, 12] = a12
            cur = p
            a0 = G[p, 0]; a1 = G[p, 1]; a2 = G[p, 2]; a3_ = G[p, 3]; a4 = G[p, 4]; a5 = G[p, 5]; a6 = G[p, 6]
            a7 = G[p, 7]; a8 = G[p, 8]; a9 = G[p, 9]; a10 = G[p, 10]; a11 = G[p, 11]; a12 = G[p, 12]
            r00 = R[p, 0, 0]; r01 = R[p, 0, 1]; r02 = R[p, 0, 2]; r10 = R[p, 1, 0]; r11 = R[p, 1, 1]; r12 = R[p, 1, 2]; r20 = R[p, 2, 0]; r21 = R[p, 2, 1]; r22 = R[p, 2, 2]
        c = C[m]; gm = g[m]
        xd0 = c[0]; xd1 = c[1]; xd2 = c[2]; fx = c[3]; fy = c[4]; kk0 = c[5]; kk1 = c[6]; okx = c[7]; oky = c[8]
        xl0 = c[9]; xl1 = c[10]; xl2 = c[11]; lnu0 = c[12]; lnu1 = c[13]; lnu2 = c[14]
        ux = c[15]; uy = c[16]; A = c[17]; lnA = c[18]; Ae = c[19]; wz = c[20]; F = c[21]
        lnF = c[22]; f = c[23]; r0 = c[24]; e1 = c[25]; e2 = c[26]; a3 = c[27]
        gs = gm * r0
        gF = ((gs * (e1 / 2)) * f) / F
        cc = gF * (2 / e1); cA = (cc * Ae) / A
        gl0 = cA * ux; gl1 = cA * uy; gl2 = cc * wz
        s0 = 1.0 if xl0 >= 0 else -1.0; s1 = 1.0 if xl1 >= 0 else -1.0; s2 = 1.0 if xl2 >= 0 else -1.0
        ax0 = abs(xl0); ax1 = abs(xl1); ax2 = abs(xl2)
        if ax0 < 1e-9: ax0 = 1e-9
        if ax1 < 1e-9: ax1 = 1e-9
        if ax2 < 1e-9: ax2 = 1e-9
        q = (gm * (1 - f)) / r0
        gx0 = (gl0 * s0) / ax0 + q * xl0; gx1 = (gl1 * s1) / ax1 + q * xl1; gx2 = (gl2 * s2) / ax2 + q * xl2
        gla0 = -gl0; gla1 = -gl1; gla2 = -gl2
        gkx = ((((-gx0) * xl0) * xd2) / (a3 * fx)) * okx; gky = ((((-gx1) * xl1) * xd2) / (a3 * fy)) * oky
        gz = (gx2 - ((gx0 * xl0) * kk0) / (a3 * fx)) - ((gx1 * xl1) * kk1) / (a3 * fy)
        gla2 = gla2 - (kk0 * gkx + kk1 * gky)
        gx0 = gx0 / fx; gx1 = gx1 / fy; gx2 = gz
        xl0 = xd0; xl1 = xd1; xl2 = xd2
        dAe_de1 = (Ae * lnA) * ((-e2) / (e1 * e1)); dwz_de1 = (wz * lnu2) * (-2 / (e1 * e1))
        dA_de2 = (ux * lnu0 + uy * lnu1) * (-2 / (e2 * e2)); dAe_de2 = Ae * (lnA / e1 + ((e2 / e1) * dA_de2) / A)
        if rows is not None:
            # Complete clouds reduce local gradients by part *before* rotating them.
            rows[m, 0] = gx0
            rows[m, 1] = gx1
            rows[m, 2] = gx2
            rows[m, 3] = gx1 * xl2 - gx2 * xl1
            rows[m, 4] = gx2 * xl0 - gx0 * xl2
            rows[m, 5] = gx0 * xl1 - gx1 * xl0
            rows[m, 6] = gla0
            rows[m, 7] = gla1
            rows[m, 8] = gla2
            rows[m, 9] = gs * ((f * 0.5) * lnF) + gF * (dAe_de1 + dwz_de1)
            rows[m, 10] = gF * dAe_de2
            rows[m, 11] = gkx
            rows[m, 12] = gky
            continue
        a0 += -((r00 * gx0 + r02 * gx2) + r01 * gx1)
        a1 += -((r10 * gx0 + r12 * gx2) + r11 * gx1)
        a2 += -((r20 * gx0 + r22 * gx2) + r21 * gx1)
        a3_ += gx1 * xl2 - gx2 * xl1; a4 += gx2 * xl0 - gx0 * xl2; a5 += gx0 * xl1 - gx1 * xl0
        a6 += gla0; a7 += gla1; a8 += gla2
        a9 += gs * ((f * 0.5) * lnF) + gF * (dAe_de1 + dwz_de1); a10 += gF * dAe_de2
        a11 += gkx; a12 += gky
    if cur >= 0:
        G[cur, 0] = a0; G[cur, 1] = a1; G[cur, 2] = a2; G[cur, 3] = a3_; G[cur, 4] = a4; G[cur, 5] = a5; G[cur, 6] = a6
        G[cur, 7] = a7; G[cur, 8] = a8; G[cur, 9] = a9; G[cur, 10] = a10; G[cur, 11] = a11; G[cur, 12] = a12


@nb.njit(cache=True)
def union(o, pi, n, background=None):
    """out = exp(bincount(pi, log(max(1 - o, 1e-7)))), om."""
    acc = np.zeros(n); om = np.empty(o.shape[0])
    for m in range(o.shape[0]):
        v = 1 - o[m]
        if v < 1e-7: v = 1e-7
        om[m] = v; acc[pi[m]] += np.log(v)
    if background is not None:
        acc += background
    out = np.empty(n)
    for i in range(n): out[i] = np.exp(acc[i])
    return out, om


@nb.njit(cache=True)
def sums(w, y, wv, out, o, pi):
    """I = (w*y*oU).sum(), Uraw = (w*(oU + y - y*oU)).sum(), S1 = (wv[pi]*o).sum(), SUraw = (wv*oU).sum(); oU = 1 - out."""
    n = w.shape[0]; t1 = np.empty(n); t2 = np.empty(n); t3 = np.empty(n); oU = np.empty(n)
    for i in range(n):
        u = 1 - out[i]; oU[i] = u
        t1[i] = (w[i] * y[i]) * u; t2[i] = w[i] * ((u + y[i]) - y[i] * u); t3[i] = wv[i] * u
    t4 = np.empty(o.shape[0])
    for m in range(o.shape[0]): t4[m] = wv[pi[m]] * o[m]
    return pw_sum(t1), pw_sum(t2), pw_sum(t4), pw_sum(t3), oU


@nb.njit(cache=True)
def pair_grad(o, om, out, pi, w, y, wv, I, U, U2, ov_w, S1, SU, SU2, tau, use_ov):
    """g per pair = dJ_do * (-o (1 - o) / tau) with dJ_doU as in refine_fast."""
    n = w.shape[0]; d = np.empty(n)
    for i in range(n):
        v = (w[i] * (y[i] * U - I * (1 - y[i]))) / U2
        if use_ov: v = v + ((ov_w * wv[i]) * S1) / SU2
        d[i] = v
    g = np.empty(o.shape[0])
    for m in range(o.shape[0]):
        i = pi[m]; v = d[i] * (out[i] / om[m])
        if use_ov: v = v - (ov_w * wv[i]) / SU
        g[m] = v * (((-o[m]) * (1 - o[m])) / tau)
    return g


@nb.njit(cache=True)
def surf_select(ss, C, si, sk, a, margin, delta, ns, nS, background=None):
    """Surface pairs: s set to inf outside refine's exact margin; per surface point the first pair with the smallest s
    (lexsort order); g = clip(s / delta, -1, 1) / ns at the picked pairs, 0 elsewhere."""
    m_ = ss.shape[0]
    for m in range(m_):
        p = sk[m]; c = C[m]
        ok = (abs(c[9]) < a[p, 0] * 1.05 + margin) and (abs(c[10]) < a[p, 1] * 1.05 + margin) and (abs(c[11]) < a[p, 2] * 1.05 + margin)
        if not ok: ss[m] = np.inf
    best = np.full(nS, np.inf); arg = np.full(nS, -1)
    for m in range(m_):
        i = si[m]; v = ss[m]
        if arg[i] < 0:
            if not np.isnan(v): best[i] = v; arg[i] = m
            else: arg[i] = -2 - m                      # a NaN first: lexsort puts NaN last; keep looking
        elif arg[i] <= -2:
            if not np.isnan(v): best[i] = v; arg[i] = m
        elif v < best[i]: best[i] = v; arg[i] = m
    g = np.zeros(m_)
    for i in range(nS):
        j = arg[i]
        if j >= 0 and np.isfinite(best[i]) and (background is None or best[i] < background[i]):
            v = best[i] / delta
            if v < -1: v = -1.0
            if v > 1: v = 1.0
            g[j] = v / ns
    return g


@nb.njit(cache=True)
def _mm3(A, B, C):
    """C = A @ B as numpy's BLAS does it for 3 x 3: fma(a2, b2, fma(a1, b1, a0 * b0))."""
    for i in range(3):
        for j in range(3): C[i, j] = fma(A[i, 2], B[2, j], fma(A[i, 1], B[1, j], A[i, 0] * B[0, j]))


@nb.njit(cache=True)
def rotate_all(R, W):
    """R[i] = R[i] @ sqfit._rodrigues(W[i]) for every part, the same numbers (norm = sqrt((w0 w0 + w1 w1) + w2 w2),
    libm sin / cos, ((1 - cos) K) @ K by the BLAS rule)."""
    K = np.empty((3, 3)); A = np.empty((3, 3)); M = np.empty((3, 3)); Q = np.empty((3, 3)); out = np.empty((3, 3))
    for i in range(R.shape[0]):
        w0 = W[i, 0]; w1 = W[i, 1]; w2 = W[i, 2]
        th = np.sqrt((w0 * w0 + w1 * w1) + w2 * w2)
        if th < 1e-12:
            for a in range(3):
                for b in range(3): Q[a, b] = 1.0 if a == b else 0.0
        else:
            k0 = w0 / th; k1 = w1 / th; k2 = w2 / th
            K[0, 0] = 0.0; K[0, 1] = -k2; K[0, 2] = k1; K[1, 0] = k2; K[1, 1] = 0.0; K[1, 2] = -k0; K[2, 0] = -k1; K[2, 1] = k0; K[2, 2] = 0.0
            sn = _sin(th); cs = 1 - _cos(th)
            for a in range(3):
                for b in range(3): A[a, b] = cs * K[a, b]
            _mm3(A, K, M)
            for a in range(3):
                for b in range(3): Q[a, b] = ((1.0 if a == b else 0.0) + sn * K[a, b]) + M[a, b]
        Ri = R[i].copy(); _mm3(Ri, Q, out)
        for a in range(3):
            for b in range(3): R[i, a, b] = out[a, b]


@nb.njit(cache=True)
def near_pairs(X, t, R, a, kt, margin):
    """sqfit._near_pairs for tapered parts: per part k (in order) the points (in order) with |R_k^T (x - t_k)| <
    a_k (1 + |taper|, 1 + |taper|, 1) * 1.05 + margin; the local coordinates as numpy's BLAS product gives them."""
    n = X.shape[0]; K = t.shape[0]
    cnt = 0; keep = np.zeros((K, n), np.bool_)
    for k in range(K):
        b0 = (a[k, 0] * (1 + abs(kt[k, 0]))) * 1.05 + margin; b1 = (a[k, 1] * (1 + abs(kt[k, 1]))) * 1.05 + margin; b2 = (a[k, 2] * 1.0) * 1.05 + margin
        for i in range(n):
            d0 = X[i, 0] - t[k, 0]; d1 = X[i, 1] - t[k, 1]; d2 = X[i, 2] - t[k, 2]
            l0 = fma(d2, R[k, 2, 0], fma(d1, R[k, 1, 0], d0 * R[k, 0, 0]))
            if not (abs(l0) < b0): continue
            l1 = fma(d2, R[k, 2, 1], fma(d1, R[k, 1, 1], d0 * R[k, 0, 1]))
            if not (abs(l1) < b1): continue
            l2 = fma(d2, R[k, 2, 2], fma(d1, R[k, 1, 2], d0 * R[k, 0, 2]))
            if abs(l2) < b2: keep[k, i] = True; cnt += 1
    pk = np.empty(cnt, np.intp); pi = np.empty(cnt, np.intp); q = 0
    for k in range(K):
        for i in range(n):
            if keep[k, i]: pk[q] = k; pi[q] = i; q += 1
    return pk, pi
