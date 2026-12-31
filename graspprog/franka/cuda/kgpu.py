"""The grasp step's two big loops on the GPU (torch as an array library): the candidate pose test (sample.candidates)
and the rank features (rank.features).  The same tests as kern.py / the numpy code, in float32 on the GPU, so the
numbers differ from the CPU code in the last bits (the GPU fuses multiply-adds; the hull planes are tested in float32):
a pose or a feature can change where a point sits exactly on a test's edge.

Used when torch sees a CUDA device (start the program with CUDA_VISIBLE_DEVICES=0); otherwise the CPU kernels are used.
Memory: the poses go in chunks so that one chunk's (poses x points) arrays stay well below 1 GB.
"""
import numpy as np

try:
    import torch
    OK = torch.cuda.is_available()
except Exception:                                   # no torch: CPU only
    torch = None; OK = False

DEV = "cuda"
CHUNK_ELEMS = 50_000_000          # poses x points per chunk (the dense (chunk) arrays: ~200 MB each)


def _t(a, dt=None):
    return torch.as_tensor(np.ascontiguousarray(a), device=DEV, dtype=dt if dt is not None else None)


def candidates_test(S, R, t, z_target, m, use_hull, hull_pad, use_hit, hit, eqh, eq1, eq2, chunk, iters,
                    PAD_X, FING_OUT, FING_Y, PALM_Z, TIP_Z, HAND_X, HAND_Y, HAND_Z0):
    """kern.candidates_test on the GPU -> ok (K,) bool, sx, sz (K,) float32 (numpy)."""
    with torch.no_grad():
        n = len(S); K = len(R)
        St = _t(S, torch.float32); Rt = _t(R, torch.float32); tt = _t(t, torch.float32)
        hit_t = _t(hit, torch.bool) if use_hit else None
        E = [_t(e, torch.float32) for e in (eqh, eq1, eq2)]
        f = np.float32
        c_slab = f(FING_Y + m); c_fy = f(FING_Y); c_fo = f(FING_OUT); c_bz0 = f(PALM_Z - 0.03); c_tz = f(TIP_Z)
        c_px0 = f(PAD_X - m); c_fo1 = f(FING_OUT + m); c_fz0 = f(0.0585 - m); c_tz1 = f(TIP_Z + m)
        c_px = f(PAD_X); c_pz = f(PALM_Z); c_zt = f(z_target)
        c_hy = f(HAND_Y + m); c_hx = f(HAND_X + m); c_hz0 = f(HAND_Z0 - m); c_hz1 = f(PALM_Z + m)
        pad = float(hull_pad)
        ok_all = torch.zeros(K, dtype=torch.bool, device=DEV); sx_all = torch.zeros(K, device=DEV); sz_all = torch.zeros(K, device=DEV)
        step = max(1, CHUNK_ELEMS // max(n, 1))
        for s0 in range(0, K, step):
            Rk = Rt[s0:s0 + step]; tk = tt[s0:s0 + step]; k_ = len(Rk)
            tl = torch.einsum("ki,kij->kj", tk, Rk)                                   # (k, 3)
            LY = Rk[:, :, 1] @ St.T - tl[:, 1:2]                                      # (k, n): only y is computed densely
            aLY = LY.abs()
            # slab |y| < c_slab: (pose, point) pairs; x and z only for those
            kk, ii = torch.nonzero(aLY < c_slab, as_tuple=True)
            Sp = St[ii]; Rp = Rk[kk]
            ly = LY[kk, ii]; lx = (Sp * Rp[:, :, 0]).sum(1) - tl[kk, 0]; lz = (Sp * Rp[:, :, 2]).sum(1) - tl[kk, 2]
            bandy = ly.abs() < c_fy
            kb = kk[bandy]; xb = lx[bandy]; zb = lz[bandy]
            sx = torch.zeros(k_, device=DEV); sz = torch.zeros(k_, device=DEV)
            one = torch.ones(1, device=DEV)
            for _ in range(iters):
                x = xb - sx[kb]; zz = zb - sz[kb]
                c = (x.abs() < c_fo) & (zz > c_bz0) & (zz < c_tz)
                cnt = torch.zeros(k_, device=DEV).index_add_(0, kb, c.float())
                xmin = torch.ones(k_, device=DEV).scatter_reduce(0, kb, torch.where(c, x, one), "amin")
                xmax = (-torch.ones(k_, device=DEV)).scatter_reduce(0, kb, torch.where(c, x, -one), "amax")
                zmin = torch.ones(k_, device=DEV).scatter_reduce(0, kb, torch.where(c, zz, one), "amin")
                has = cnt > 0
                sx = sx + torch.where(has, (xmin + xmax) / 2, torch.zeros_like(sx)); sz = sz + torch.where(has, zmin - c_zt, torch.zeros_like(sz))
            x = lx - sx[kk]; zz = lz - sz[kk]; ax = x.abs(); ay = ly.abs()
            between = (ax < c_px) & (ay < c_fy) & (zz > c_pz) & (zz < c_tz)
            nb = torch.zeros(k_, device=DEV).index_add_(0, kk, between.float())
            fing = (ax > c_px0) & (ax < c_fo1) & (zz > c_fz0) & (zz < c_tz1)
            bad = torch.zeros(k_, dtype=torch.bool, device=DEV)
            fi = torch.nonzero(fing, as_tuple=True)[0]
            if len(fi):
                P = torch.stack([x[fi], ly[fi], zz[fi]], 1)
                if use_hull:
                    neg = P[:, 0] < 0
                    in1 = ((P @ E[1][:, :3].T + E[1][:, 3]) <= pad).all(1); in2 = ((P @ E[2][:, :3].T + E[2][:, 3]) <= pad).all(1)
                    inh = torch.where(neg, in1, in2)
                else:
                    inh = torch.ones(len(fi), dtype=torch.bool, device=DEV)
                if hit_t is not None: inh &= hit_t[ii[fi]]
                bad.index_fill_(0, kk[fi][inh], True)
            ok = (nb >= 3) & ~bad
            # the hand, for poses still alive: pairs with |y| < c_hy, then x and z for those
            kh, ih = torch.nonzero((aLY < c_hy) & ok[:, None], as_tuple=True)
            if len(kh):
                Sp = St[ih]; Rp = Rk[kh]
                hx = (Sp * Rp[:, :, 0]).sum(1) - tl[kh, 0] - sx[kh]; hz = (Sp * Rp[:, :, 2]).sum(1) - tl[kh, 2] - sz[kh]
                box = (hx.abs() < c_hx) & (hz > c_hz0) & (hz < c_hz1)
                bi = torch.nonzero(box, as_tuple=True)[0]
                if len(bi):
                    P = torch.stack([hx[bi], LY[kh[bi], ih[bi]], hz[bi]], 1)
                    inh = ((P @ E[0][:, :3].T + E[0][:, 3]) <= pad).all(1) if use_hull else torch.ones(len(bi), dtype=torch.bool, device=DEV)
                    if hit_t is not None: inh &= hit_t[ih[bi]]
                    dead = torch.zeros(k_, dtype=torch.bool, device=DEV); dead.index_fill_(0, kh[bi][inh], True)
                    ok = ok & ~dead
            ok_all[s0:s0 + k_] = ok; sx_all[s0:s0 + k_] = sx; sz_all[s0:s0 + k_] = sz
        return ok_all.cpu().numpy(), sx_all.cpu().numpy(), sz_all.cpu().numpy()


def features_raw(S, N, R, t, use_w, w, FX0, FX1, FY, FZ0, TZ, PZ, BIG):
    """kern.features_raw on the GPU (same outputs, numpy).  Only x and z are computed densely; the rest for the
    (pose, point) pairs with |x| < 0.087, 0.0295 < z < 0.133 (the others are not between the fingers, not 'near', and
    at least 2 cm from the finger boxes, as in kern.features_raw)."""
    with torch.no_grad():
        n = len(S); K = len(R); f = np.float32
        St = _t(S, torch.float32); Nt = _t(N, torch.float32); Rt = _t(R, torch.float32); tt = _t(t, torch.float32)
        wt = _t(w, torch.float32) if use_w else None
        fx0, fx1, fy, fz0, tz, pz, big = (float(f(v)) for v in (FX0, FX1, FY, FZ0, TZ, PZ, BIG))
        out = {k: [] for k in ("fing", "xmn", "xmx", "ymn", "ymx", "slo", "shi", "clo", "chi", "zext", "sw", "cw")}
        step = max(1, CHUNK_ELEMS // max(n, 1))
        for s0 in range(0, K, step):
            Rk = Rt[s0:s0 + step]; tk = tt[s0:s0 + step]; k_ = len(Rk)
            tl = torch.einsum("ki,kij->kj", tk, Rk)
            LX = Rk[:, :, 0] @ St.T - tl[:, 0:1]; LZ = Rk[:, :, 2] @ St.T - tl[:, 2:3]
            kk, ii = torch.nonzero((LX.abs() < f(0.087)) & (LZ > f(0.0295)) & (LZ < f(0.133)), as_tuple=True)
            x = LX[kk, ii]; z = LZ[kk, ii]; y = (St[ii] * Rk[kk, :, 1]).sum(1) - tl[kk, 1]; ax = x.abs(); ay = y.abs()
            zero = torch.zeros(1, device=DEV)
            a = torch.maximum(torch.maximum(fx0 - ax, ax - fx1), zero); b = torch.maximum(ay - fy, zero); c = torch.maximum(torch.maximum(fz0 - z, z - tz), zero)
            def red(vals, idx, init, how):
                return torch.full((k_,), init, device=DEV).scatter_reduce(0, idx, vals, how)
            out["fing"].append(red(torch.sqrt(a * a + b * b + c * c), kk, big, "amin"))
            btw = (ax < fx0) & (z > pz) & (z < tz); slab = btw & (ay < fy)
            kb = kk[btw]; ks = kk[slab]
            out["ymn"].append(red(y[btw], kb, big, "amin")); out["ymx"].append(red(y[btw], kb, -big, "amax"))
            xs = x[slab]; zs = z[slab]; iis = ii[slab]
            xmn = red(xs, ks, big, "amin"); xmx = red(xs, ks, -big, "amax"); out["xmn"].append(xmn); out["xmx"].append(xmx)
            anx = (Nt[iis] * Rk[ks, :, 0]).sum(1).abs()
            lo = xs < xmn[ks] + f(0.003); hi = xs > xmx[ks] - f(0.003)
            out["slo"].append(torch.zeros(k_, device=DEV).index_add_(0, ks[lo], anx[lo])); out["shi"].append(torch.zeros(k_, device=DEV).index_add_(0, ks[hi], anx[hi]))
            out["clo"].append(torch.zeros(k_, dtype=torch.long, device=DEV).index_add_(0, ks[lo], torch.ones_like(ks[lo]))); out["chi"].append(torch.zeros(k_, dtype=torch.long, device=DEV).index_add_(0, ks[hi], torch.ones_like(ks[hi])))
            zl = red(zs[lo], ks[lo], -big, "amax") - red(zs[lo], ks[lo], big, "amin"); zh = red(zs[hi], ks[hi], -big, "amax") - red(zs[hi], ks[hi], big, "amin")
            out["zext"].append(torch.minimum(zl, zh))
            if use_w:
                near = (ax < f(0.08)) & (ay < f(0.03)) & (z > f(0.03)) & (z < f(0.13)); kn = kk[near]
                out["sw"].append(torch.zeros(k_, device=DEV).index_add_(0, kn, wt[ii[near]])); out["cw"].append(torch.zeros(k_, dtype=torch.long, device=DEV).index_add_(0, kn, torch.ones_like(kn)))
            else:
                out["sw"].append(torch.zeros(k_, device=DEV)); out["cw"].append(torch.zeros(k_, dtype=torch.long, device=DEV))
        res = [torch.cat(out[k]).cpu().numpy() for k in ("fing", "xmn", "xmx", "ymn", "ymx", "slo", "shi", "clo", "chi", "zext", "sw", "cw")]
        for i in (0, 1, 2, 3, 4, 5, 6, 9, 10): res[i] = res[i].astype(np.float32)
        for i in (7, 8, 11): res[i] = res[i].astype(np.int64)
        return tuple(res)


def cam_scores(P, look, q, Cs, tol, PIXEL, chunk=128):
    """camera._score(P, C, look, q, tol) for many camera positions Cs (D, 3) at once, on the GPU (float64)
    -> (fits (D,), median nearest-neighbour distances (D,)) as numpy."""
    with torch.no_grad():
        Pt = _t(P, torch.float64); lk = _t(look, torch.float64); qt = torch.as_tensor(np.asarray(q, np.int64), device=DEV)
        F, M = [], []
        for s0 in range(0, len(Cs), chunk):
            C = _t(Cs[s0:s0 + chunk], torch.float64); D = len(C)
            a = lk[None] - C; a = a / torch.linalg.norm(a, dim=1, keepdim=True)
            k = torch.argmin(a.abs(), dim=1); ek = torch.nn.functional.one_hot(k, 3).double()
            e1 = torch.cross(a, ek, dim=1); e1 = e1 / torch.linalg.norm(e1, dim=1, keepdim=True); e2 = torch.cross(a, e1, dim=1)
            Dv = Pt[None] - C[:, None]                                         # (D, n, 3)
            z = (Dv * a[:, None]).sum(2)
            I = torch.stack([(Dv * e1[:, None]).sum(2) / z, (Dv * e2[:, None]).sum(2) / z], 2) / PIXEL     # (D, n, 2)
            Q = I[:, qt]                                                        # (D, nq, 2)
            I32 = I.float(); Q32 = Q.float()
            d2 = (Q32 ** 2).sum(2)[:, :, None] - 2 * torch.bmm(Q32, I32.transpose(1, 2)) + (I32 ** 2).sum(2)[:, None, :]   # (D, nq, n), for the ranking only
            _, jj = torch.topk(d2, 5, dim=2, largest=False)                     # ascending
            dd = torch.sqrt(((torch.gather(I, 1, jj.reshape(D, -1, 1).expand(-1, -1, 2)).reshape(D, -1, 5, 2) - Q[:, :, None]) ** 2).sum(3))
            V = torch.gather(I, 1, jj[:, :, 1:].reshape(D, -1, 1).expand(-1, -1, 2)).reshape(D, -1, 4, 2) - Q[:, :, None]
            V = V.reshape(D, -1, 2); L = dd[:, :, 1:].reshape(D, -1)
            th = torch.atan2(V[..., 1], V[..., 0])
            ax = ((L - 1).abs() < 0.15) | ((L - 2).abs() < 0.25); dg = (L - 1.414).abs() < 0.2
            c4 = torch.cos(4 * th); s4 = torch.sin(4 * th)
            zr = (c4 * ax).sum(1) - (c4 * dg).sum(1); zi = (s4 * ax).sum(1) - (s4 * dg).sum(1)
            phi = torch.where((zr != 0) | (zi != 0), torch.atan2(zi, zr) / 4, torch.zeros_like(zr))
            c = torch.cos(phi)[:, None]; s = torch.sin(phi)[:, None]
            W0 = V[..., 0] * c + V[..., 1] * s; W1 = -V[..., 0] * s + V[..., 1] * c
            use = L < 4.6
            ok = ((W0 - torch.round(W0)).abs() < 2 * tol) & ((W1 - torch.round(W1)).abs() < 2 * tol) & use
            F.append(ok.sum(1).double() / torch.clamp(use.sum(1), min=1).double())
            M.append(torch.median(dd[:, :, 1], dim=1).values if dd.shape[1] % 2 == 1 else torch.sort(dd[:, :, 1], dim=1).values[:, [dd.shape[1] // 2 - 1, dd.shape[1] // 2]].mean(1))
        return torch.cat(F).cpu().numpy(), torch.cat(M).cpu().numpy()


# ---- the given points against candidate poses (ptjudge.between, ptcontact.patch, observe.clearance; coordinator 2026-11-21) ----
# The same tests as the numpy code / kern.py in float32 on the GPU; as above, a count or a clearance can differ where a
# point sits exactly on a test's edge.

def _local(Xt, Rk, tk):
    """gripper-frame coordinates of every point for every pose of the chunk -> x, y, z (k, n)"""
    tl = torch.einsum("ki,kij->kj", tk, Rk)
    return Rk[:, :, 0] @ Xt.T - tl[:, 0:1], Rk[:, :, 1] @ Xt.T - tl[:, 1:2], Rk[:, :, 2] @ Xt.T - tl[:, 2:3]


def between_patch(X, R, t, FY, PX, PZ, TZ, BAND):
    """ptjudge.between and ptcontact.patch in one pass -> (K,) int32, (K, 2) int32 (numpy)."""
    with torch.no_grad():
        n = len(X); K = len(R); f = np.float32
        Xt = _t(X, torch.float32); Rt = _t(R, torch.float32); tt = _t(t, torch.float32)
        fy, px, pz, tz, band, big = (float(f(v)) for v in (FY, PX, PZ, TZ, BAND, 9.0))
        B, P = [], []; step = max(1, CHUNK_ELEMS // max(n, 1))
        for s0 in range(0, K, step):
            x, y, z = _local(Xt, Rt[s0:s0 + step], tt[s0:s0 + step])
            b = (y.abs() < fy) & (x.abs() < px) & (z > pz) & (z < tz)
            B.append(b.sum(1))
            xmin = torch.where(b, x, torch.full_like(x, big)).amin(1, keepdim=True); xmax = torch.where(b, x, torch.full_like(x, -big)).amax(1, keepdim=True)
            P.append(torch.stack([(b & (x < xmin + band)).sum(1), (b & (x > xmax - band)).sum(1)], 1))
        return torch.cat(B).cpu().numpy().astype(np.int32), torch.cat(P).cpu().numpy().astype(np.int32)


def clearance(X, R, t, reach, lo, hi, eqs, ds, pairs=2_000_000):
    """observe.clearance -> (K, 3) float32 (numpy).  lo, hi (3, 3): the pieces' boxes grown by reach; eqs[q] (p, 3),
    ds[q] (p,): the pieces' hull planes."""
    with torch.no_grad():
        n = len(X); K = len(R); r = float(np.float32(reach))
        Xt = _t(X, torch.float32); Rt = _t(R, torch.float32); tt = _t(t, torch.float32)
        lot = _t(lo, torch.float32); hit = _t(hi, torch.float32); E = [_t(e, torch.float32) for e in eqs]; Dd = [_t(d, torch.float32) for d in ds]
        glo = lot.amin(0); ghi = hit.amax(0)
        out = torch.full((K, 3), r, device=DEV, dtype=torch.float32); step = max(1, CHUNK_ELEMS // max(n, 1))
        for s0 in range(0, K, step):
            x, y, z = _local(Xt, Rt[s0:s0 + step], tt[s0:s0 + step])
            kk, ii = torch.nonzero((y > glo[1]) & (y < ghi[1]) & (z > glo[2]) & (z < ghi[2]) & (x.abs() < ghi[0]), as_tuple=True)
            if not len(kk): continue
            Q = torch.stack([x[kk, ii], y[kk, ii], z[kk, ii]], 1); del x, y, z
            for q in range(3):
                m = torch.nonzero((Q >= lot[q]).all(1) & (Q <= hit[q]).all(1), as_tuple=True)[0]
                for a in range(0, len(m), pairs):
                    mm = m[a:a + pairs]; fv = (Q[mm] @ E[q].T + Dd[q]).amax(1).clamp(max=r)
                    out[:, q] = out[:, q].scatter_reduce(0, kk[mm] + s0, fv, "amin")
        return out.cpu().numpy()


def gripper_state(R, t, C, frame, pixel, cell, lo, zmin, zmax, sil, tol, FPROBE, HPROBE):
    """pview.gripper_state with pview.Depth.state on the GPU (float64) -> (K, 3) float64 (numpy): share of finger probes
    hidden, share of finger probes known empty, share of hand-front probes hidden."""
    with torch.no_grad():
        d = torch.float64; Rt = _t(R, d); tt = _t(t, d); Ct = _t(C, d); a, e1, e2 = (_t(v, d) for v in frame)
        zmn = _t(zmin, d); zmx = _t(zmax, d); st = _t(sil, torch.bool); lot = torch.as_tensor(np.asarray(lo, np.int64), device=DEV)
        sh = torch.as_tensor(np.asarray(zmin.shape, np.int64), device=DEV); inf = float("inf")
        def state(P):
            Q = torch.einsum("kij,nj->kni", Rt, _t(P, d)) + tt[:, None]; D = Q - Ct; z = D @ a; zz = z.clamp(min=1e-6)
            g = torch.floor(torch.stack([D @ e1 / zz, D @ e2 / zz], -1) / pixel / cell).long() - lot
            ins = (g >= 0).all(-1) & (g < sh).all(-1) & (z > 0)
            gi = torch.where(ins, g[..., 0], torch.zeros_like(g[..., 0])); gj = torch.where(ins, g[..., 1], torch.zeros_like(g[..., 1]))
            s_ = ins & st[gi, gj]; a_ = torch.where(ins, zmn[gi, gj], torch.full_like(z, inf)); b_ = torch.where(ins, zmx[gi, gj], torch.full_like(z, -inf))
            out = torch.ones_like(z, dtype=torch.int8); near = torch.isfinite(a_)
            out[near & (z >= a_ - tol) & (z <= b_ + tol)] = 0
            out[near & (z < a_ - tol)] = -1
            out[~s_] = -1
            return out
        sf = state(FPROBE); sh_ = state(HPROBE)
        return torch.stack([(sf == 1).double().mean(1), (sf == -1).double().mean(1), (sh_ == 1).double().mean(1)], 1).cpu().numpy()
