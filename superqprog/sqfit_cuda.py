"""(fast-shape, gpu) sqfit.refine_fast for tapered parts on the GPU with numba.cuda: the same objective, the same Adam
steps, the same pair sets (each part's box grown by 6 tau + slack, recomputed every `refresh` steps, kept as a bit mask
per sample), but every sample and every surface point is one GPU thread that loops over the parts, and the whole
iteration (forward pass, union, sums, gradients, Adam, rotation update) stays on the GPU in one cooperative launch,
no copy back until the end.  Sums are tree reductions in a fixed order, so a run gives the same result every time
(not the CPU's numbers: the CPU adds in a different order).  float64 throughout."""
import math
import numpy as np
from numba import cuda, float64, int32, uint32

TPB = 128
NG = 13            # gradient columns per part: t(3) w(3) la(3) e(2) k(2)


@cuda.jit(device=True, inline=True)
def _mx(u, v):
    return u if u >= v else v


@cuda.jit(device=True, inline=True)
def _mn(u, v):
    return u if u <= v else v


@cuda.jit(device=True, inline=True)
def _fwd(x0, x1, x2, p, t, R, a, e, kt):
    d0 = x0 - t[p, 0]; d1 = x1 - t[p, 1]; d2 = x2 - t[p, 2]
    xd0 = (d0 * R[p, 0, 0] + d1 * R[p, 1, 0]) + d2 * R[p, 2, 0]
    xd1 = (d0 * R[p, 0, 1] + d1 * R[p, 1, 1]) + d2 * R[p, 2, 1]
    xd2 = (d0 * R[p, 0, 2] + d1 * R[p, 1, 2]) + d2 * R[p, 2, 2]
    a3 = a[p, 2]; zn = xd2 / a3
    fx = 1.0 + kt[p, 0] * zn; fy = 1.0 + kt[p, 1] * zn
    okx = 1.0; oky = 1.0; kk0 = kt[p, 0]; kk1 = kt[p, 1]
    if fx < 0.05: fx = 0.05; okx = 0.0; kk0 = 0.0
    if fy < 0.05: fy = 0.05; oky = 0.0; kk1 = 0.0
    xl0 = xd0 / fx; xl1 = xd1 / fy; xl2 = xd2
    v0 = _mx(abs(xl0), 1e-9); v1 = _mx(abs(xl1), 1e-9); v2 = _mx(abs(xl2), 1e-9)
    lnu0 = math.log(v0) - math.log(a[p, 0]); lnu1 = math.log(v1) - math.log(a[p, 1]); lnu2 = math.log(v2) - math.log(a3)
    e1 = e[p, 0]; e2 = e[p, 1]
    ux = math.exp(lnu0 * (2.0 / e2)); uy = math.exp(lnu1 * (2.0 / e2)); A = _mx(ux + uy, 1e-30)
    lnA = math.log(A); Ae = math.exp(lnA * (e2 / e1)); wz = math.exp(lnu2 * (2.0 / e1))
    F = _mx(Ae + wz, 1e-30); lnF = math.log(F); f = math.exp(lnF * (-e1 / 2.0))
    r0 = _mx(math.sqrt((xl0 * xl0 + xl1 * xl1) + xl2 * xl2), 1e-12)
    return r0 * (1.0 - f), xd0, xd1, xd2, fx, fy, kk0, kk1, okx, oky, xl0, xl1, xl2, lnu0, lnu1, lnu2, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2, a3


@cuda.jit(device=True, inline=True)
def _bwd(gm, xd0, xd1, xd2, fx, fy, kk0, kk1, okx, oky, xl0, xl1, xl2, lnu0, lnu1, lnu2, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2, a3, p, R, out):
    gs = gm * r0
    gF = ((gs * (e1 / 2.0)) * f) / F
    cc = gF * (2.0 / e1); cA = (cc * Ae) / A
    gl0 = cA * ux; gl1 = cA * uy; gl2 = cc * wz
    s0 = 1.0 if xl0 >= 0 else -1.0; s1 = 1.0 if xl1 >= 0 else -1.0; s2 = 1.0 if xl2 >= 0 else -1.0
    ax0 = _mx(abs(xl0), 1e-9); ax1 = _mx(abs(xl1), 1e-9); ax2 = _mx(abs(xl2), 1e-9)
    q = (gm * (1.0 - f)) / r0
    gx0 = (gl0 * s0) / ax0 + q * xl0; gx1 = (gl1 * s1) / ax1 + q * xl1; gx2 = (gl2 * s2) / ax2 + q * xl2
    gla2 = -gl2
    gkx = ((((-gx0) * xl0) * xd2) / (a3 * fx)) * okx; gky = ((((-gx1) * xl1) * xd2) / (a3 * fy)) * oky
    gz = (gx2 - ((gx0 * xl0) * kk0) / (a3 * fx)) - ((gx1 * xl1) * kk1) / (a3 * fy)
    gla2 = gla2 - (kk0 * gkx + kk1 * gky)
    gx0 = gx0 / fx; gx1 = gx1 / fy; gx2 = gz
    out[0] = -((R[p, 0, 0] * gx0 + R[p, 0, 2] * gx2) + R[p, 0, 1] * gx1)
    out[1] = -((R[p, 1, 0] * gx0 + R[p, 1, 2] * gx2) + R[p, 1, 1] * gx1)
    out[2] = -((R[p, 2, 0] * gx0 + R[p, 2, 2] * gx2) + R[p, 2, 1] * gx1)
    out[3] = gx1 * xd2 - gx2 * xd1; out[4] = gx2 * xd0 - gx0 * xd2; out[5] = gx0 * xd1 - gx1 * xd0
    out[6] = -gl0; out[7] = -gl1; out[8] = gla2
    dAe_de1 = (Ae * lnA) * ((-e2) / (e1 * e1)); dwz_de1 = (wz * lnu2) * (-2.0 / (e1 * e1))
    dA_de2 = (ux * lnu0 + uy * lnu1) * (-2.0 / (e2 * e2)); dAe_de2 = Ae * (lnA / e1 + ((e2 / e1) * dA_de2) / A)
    out[9] = gs * ((f * 0.5) * lnF) + gF * (dAe_de1 + dwz_de1); out[10] = gF * dAe_de2
    out[11] = gkx; out[12] = gky


@cuda.jit(device=True, inline=True)
def _inbox(x0, x1, x2, p, t, R, a, kt, margin):
    d0 = x0 - t[p, 0]; d1 = x1 - t[p, 1]; d2 = x2 - t[p, 2]
    l0 = (d0 * R[p, 0, 0] + d1 * R[p, 1, 0]) + d2 * R[p, 2, 0]
    l1 = (d0 * R[p, 0, 1] + d1 * R[p, 1, 1]) + d2 * R[p, 2, 1]
    l2 = (d0 * R[p, 0, 2] + d1 * R[p, 1, 2]) + d2 * R[p, 2, 2]
    return (abs(l0) < (a[p, 0] * (1.0 + abs(kt[p, 0]))) * 1.05 + margin and abs(l1) < (a[p, 1] * (1.0 + abs(kt[p, 1]))) * 1.05 + margin
            and abs(l2) < a[p, 2] * 1.05 + margin)


@cuda.jit(device=True, inline=True)
def _masks(X, t, R, a, kt, K, margin, mask, start, stride):
    i = start
    while i < X.shape[0]:
        x0 = X[i, 0]; x1 = X[i, 1]; x2 = X[i, 2]; m = uint32(0)
        for p in range(K):
            if _inbox(x0, x1, x2, p, t, R, a, kt, margin): m |= uint32(1) << uint32(p)
        mask[i] = m; i += stride


@cuda.jit(device=True, inline=True)
def _row_sum(A, r, sh):
    """sum of A[r, :] by the calling block (fixed order: strided partial sums, then a tree); valid in sh[0]."""
    tid = cuda.threadIdx.x; n = A.shape[1]; s = 0.0; j = tid
    while j < n:
        s += A[r, j]; j += TPB
    sh[tid] = s; cuda.syncthreads()
    st = TPB // 2
    while st > 0:
        if tid < st: sh[tid] += sh[tid + st]
        cuda.syncthreads(); st //= 2


@cuda.jit(cache=True)
def k_refine(X, y, w, wv, S, t, R, a, e, kt, K, M, V, lr, mask, smask, out, parts, sums, GP, GS, G, Gs,
             iters, tau0, tau1, refresh, slack, surf_margin, surf_delta, surf_w, use_s, ov_w, use_ov, k_max, use_k, a_min, e_min, e_max, upright, limits):
    """the whole refine loop in one cooperative kernel (grid-wide barriers between the phases of a step)."""
    grid = cuda.cg.this_grid()
    tid = cuda.threadIdx.x; bid = cuda.blockIdx.x; nb = cuda.gridDim.x
    start = cuda.grid(1); stride = cuda.gridsize(1)
    n = X.shape[0]; m_ = S.shape[0]; ns = float(m_)
    sh = cuda.shared.array(TPB, float64)
    g = cuda.local.array(NG, float64)
    b1 = 0.9; b2 = 0.999; eps = 1e-8
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / (iters - 1 if iters > 1 else 1))
        if it % refresh == 0:
            _masks(X, t, R, a, kt, K, 6 * tau + slack, mask, start, stride)
            if use_s: _masks(S, t, R, a, kt, K, surf_margin + slack, smask, start, stride)
            grid.sync()
        # union and the terms of the sums
        i = start
        while i < n:
            x0 = X[i, 0]; x1 = X[i, 1]; x2 = X[i, 2]; mk = mask[i]; acc = 0.0; so = 0.0
            for p in range(K):
                if (mk >> uint32(p)) & uint32(1):
                    r = _fwd(x0, x1, x2, p, t, R, a, e, kt)
                    o = 0.5 * (1.0 + math.tanh(0.5 * (-r[0] / tau)))
                    acc += math.log(_mx(1.0 - o, 1e-7)); so += o
            ou = math.exp(acc); out[i] = ou; u = 1.0 - ou
            parts[0, i] = (w[i] * y[i]) * u; parts[1, i] = w[i] * ((u + y[i]) - y[i] * u); parts[2, i] = wv[i] * u; parts[3, i] = wv[i] * so
            i += stride
        grid.sync()
        rr = bid
        while rr < 4:
            _row_sum(parts, rr, sh)
            if tid == 0: sums[rr] = sh[0]
            cuda.syncthreads(); rr += nb
        grid.sync()
        I = sums[0]; U = _mx(sums[1], 1e-12); SU = _mx(sums[2], 1e-12); S1 = sums[3]
        i = start
        while i < n:
            dd = (w[i] * (y[i] * U - I * (1.0 - y[i]))) / (U * U)
            if use_ov: dd = dd + ((ov_w * wv[i]) * S1) / (SU * SU)
            x0 = X[i, 0]; x1 = X[i, 1]; x2 = X[i, 2]; mk = mask[i]; ou = out[i]
            for p in range(K):
                if (mk >> uint32(p)) & uint32(1):
                    r = _fwd(x0, x1, x2, p, t, R, a, e, kt)
                    o = 0.5 * (1.0 + math.tanh(0.5 * (-r[0] / tau))); om = _mx(1.0 - o, 1e-7)
                    v = dd * (ou / om)
                    if use_ov: v = v - (ov_w * wv[i]) / SU
                    gm = v * (((-o) * (1.0 - o)) / tau)
                    _bwd(gm, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17], r[18], r[19], r[20], r[21], r[22], r[23], r[24], r[25], r[26], r[27], r[28], p, R, g)
                    for q in range(NG): GP[p * NG + q, i] = g[q]
                else:
                    for q in range(NG): GP[p * NG + q, i] = 0.0
            i += stride
        if use_s:
            j = start
            while j < m_:
                x0 = S[j, 0]; x1 = S[j, 1]; x2 = S[j, 2]; mk = smask[j]; best = math.inf; bp = -1
                for p in range(K):
                    if (mk >> uint32(p)) & uint32(1):
                        r = _fwd(x0, x1, x2, p, t, R, a, e, kt)
                        if abs(r[10]) < a[p, 0] * 1.05 + surf_margin and abs(r[11]) < a[p, 1] * 1.05 + surf_margin and abs(r[12]) < a[p, 2] * 1.05 + surf_margin:
                            if r[0] < best: best = r[0]; bp = p
                for p in range(K):
                    for q in range(NG): GS[p * NG + q, j] = 0.0
                if bp >= 0 and best < math.inf:
                    r = _fwd(x0, x1, x2, bp, t, R, a, e, kt)
                    gm = _mn(_mx(r[0] / surf_delta, -1.0), 1.0) / ns
                    _bwd(gm, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], r[17], r[18], r[19], r[20], r[21], r[22], r[23], r[24], r[25], r[26], r[27], r[28], bp, R, g)
                    for q in range(NG): GS[bp * NG + q, j] = g[q]
                j += stride
        grid.sync()
        rr = bid
        while rr < K * NG:
            _row_sum(GP, rr, sh)
            if tid == 0: G[rr] = sh[0]
            cuda.syncthreads()
            if use_s:
                _row_sum(GS, rr, sh)
                if tid == 0: Gs[rr] = sh[0]
                cuda.syncthreads()
            rr += nb
        grid.sync()
        if bid == 0 and tid < K:
            _adam(tid, G, Gs, surf_w if use_s else 0.0, t, R, a, e, kt, M, V, lr, 1.0 - b1 ** (it + 1), 1.0 - b2 ** (it + 1), b1, b2, eps, a_min, e_min, e_max, k_max, use_k, upright, limits)
        grid.sync()


@cuda.jit(device=True, inline=True)
def _adam(p, G, GSs, surf_w, t, R, a, e, kt, M, V, lr, c1, c2, b1, b2, eps, a_min, e_min, e_max, k_max, use_k, upright, limits):
    st = cuda.local.array(NG, float64)
    nq = NG if use_k else 11
    for q in range(nq):
        gq = G[p * NG + q] - surf_w * GSs[p * NG + q]
        M[p, q] = b1 * M[p, q] + (1.0 - b1) * gq; V[p, q] = b2 * V[p, q] + ((1.0 - b2) * gq) * gq
        grp = 0 if q < 3 else (1 if q < 6 else (2 if q < 9 else (3 if q < 11 else 4)))
        st[q] = (lr[grp] * (M[p, q] / c1)) / (math.sqrt(V[p, q] / c2) + eps)
    for q in range(3): t[p, q] += st[q]
    for q in range(3):
        av = a[p, q] * math.exp(st[6 + q])
        if av < a_min: av = a_min
        a[p, q] = av
    for q in range(2):
        ev = e[p, q] + st[9 + q]
        if ev < e_min: ev = e_min
        if ev > e_max: ev = e_max
        e[p, q] = ev
    # The complete-cloud program limits the roundness and taper of long parts
    # using the newly updated lengths, just as in the original Adam loop.
    if limits[0] > 0 and _mx(a[p, 0], a[p, 1]) >= limits[0] * a[p, 2]:
        e[p, 0] = _mn(e[p, 0], limits[1])
    if use_k:
        for q in range(2):
            kv = kt[p, q] + st[11 + q]
            lim = k_max
            ratio = a[p, 2] / a[p, q]
            if ratio < limits[2]:
                lim = _mn(limits[3], limits[4] * ratio)
            if kv < -lim: kv = -lim
            if kv > lim: kv = lim
            kt[p, q] = kv
    w0 = st[3]; w1 = st[4]; w2 = st[5]
    if upright[p]:
        # Keep the rotation increment parallel to the vertical in local coordinates.
        dot = w0 * R[p, 1, 0] + w1 * R[p, 1, 1] + w2 * R[p, 1, 2]
        w0 = dot * R[p, 1, 0]
        w1 = dot * R[p, 1, 1]
        w2 = dot * R[p, 1, 2]
    th = math.sqrt((w0 * w0 + w1 * w1) + w2 * w2)
    if th >= 1e-12:
        k0 = w0 / th; k1 = w1 / th; k2 = w2 / th; sn = math.sin(th); cs = 1.0 - math.cos(th)
        Kx = cuda.local.array((3, 3), float64); Q = cuda.local.array((3, 3), float64); O = cuda.local.array((3, 3), float64)
        Kx[0, 0] = 0.0; Kx[0, 1] = -k2; Kx[0, 2] = k1; Kx[1, 0] = k2; Kx[1, 1] = 0.0; Kx[1, 2] = -k0; Kx[2, 0] = -k1; Kx[2, 1] = k0; Kx[2, 2] = 0.0
        for i in range(3):
            for j in range(3):
                Q[i, j] = ((1.0 if i == j else 0.0) + sn * Kx[i, j]) + ((cs * Kx[i, 0]) * Kx[0, j] + (cs * Kx[i, 1]) * Kx[1, j] + (cs * Kx[i, 2]) * Kx[2, j])
        for i in range(3):
            for j in range(3): O[i, j] = R[p, i, 0] * Q[0, j] + R[p, i, 1] * Q[1, j] + R[p, i, 2] * Q[2, j]
        for i in range(3):
            for j in range(3): R[p, i, j] = O[i, j]


MAX_BLOCKS = 168  # Benchmark target. A cooperative launch must fit all blocks simultaneously.


def refine_fast_cuda(X, y, w, P, iters=200, tau0=0.01, tau1=0.002, lr=None, surf=None, surf_w=0.0, surf_delta=0.005, ov_w=0.0, w_ov=None,
                     refresh=10, slack=0.015, surf_margin=0.03, taper=False, k_max=0.95, A_MIN=1e-3, E_MIN=0.1, E_MAX=1.9, upright=None, long_cap=None, no_lens=None):
    """sqfit.refine_fast (tapered parts) on the GPU, one kernel launch.  Returns P (numpy, not yet orthonormalised)."""
    P = {k: np.array(v, float).copy() for k, v in P.items()}
    K = len(P["t"]); n = len(X)
    if K == 0: return P
    lr = dict(dict(t=0.004, w=0.03, la=0.03, e=0.03, k=0.02), **(lr or {}))
    if "k" not in P: P["k"] = np.zeros((K, 2))
    wv = w if w_ov is None else w_ov
    use_s = surf is not None and surf_w > 0
    S = np.ascontiguousarray(surf, float) if use_s else np.zeros((1, 3)); m_ = len(S)
    d = lambda v: cuda.to_device(np.ascontiguousarray(v, float))
    dX, dy, dw, dwv, dS = d(X), d(y), d(w), d(wv), d(S)
    dt, dR, da, de, dk = d(P["t"]), d(P["R"]), d(P["a"]), d(P["e"]), d(P["k"])
    dM = cuda.to_device(np.zeros((K, NG))); dV = cuda.to_device(np.zeros((K, NG)))
    dlr = cuda.to_device(np.array([lr["t"], lr["w"], lr["la"], lr["e"], lr["k"]], float))
    mask = cuda.device_array(n, np.uint32); smask = cuda.device_array(m_, np.uint32); out = cuda.device_array(n); parts = cuda.device_array((4, n)); sums = cuda.device_array(4)
    GP = cuda.device_array((K * NG, n)); GS = cuda.device_array((K * NG, m_)); G = cuda.device_array(K * NG); Gs = cuda.to_device(np.zeros(K * NG))
    up = np.zeros(K, dtype=np.bool_) if upright is None else np.asarray(upright, dtype=np.bool_)
    if up.shape != (K,) or K > 32:
        raise ValueError("Invalid mask or too many parts for the CUDA fit")
    limits = np.array([*(no_lens or (0, 0)), *(long_cap or (0, 0, 0))], dtype=np.float64)
    args = (dX, dy, dw, dwv, dS, dt, dR, da, de, dk, K, dM, dV, dlr, mask, smask, out, parts, sums, GP, GS, G, Gs,
            int(iters), float(tau0), float(tau1), int(refresh), float(slack), float(surf_margin), float(surf_delta), float(surf_w), bool(use_s), float(ov_w), bool(ov_w > 0),
            float(k_max), bool(taper), float(A_MIN), float(E_MIN), float(E_MAX), cuda.to_device(up), d(limits))
    kernel = k_refine.specialize(*args)
    compiled = next(iter(kernel.overloads.values()))
    blocks = min(MAX_BLOCKS, compiled.max_cooperative_grid_blocks(TPB))
    if not blocks:
        raise RuntimeError("CUDA device cannot run this cooperative fit")
    kernel[blocks, TPB](*args)
    P["t"] = dt.copy_to_host(); P["R"] = dR.copy_to_host(); P["a"] = da.copy_to_host(); P["e"] = de.copy_to_host(); P["k"] = dk.copy_to_host()
    return P
