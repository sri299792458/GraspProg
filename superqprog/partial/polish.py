"""Exact (hard) polish of refined parts: coordinate moves of each part in its own frame on a labelled sample."""
import numpy as np


def _rot(i, a):
    c, s = np.cos(a), np.sin(a); R = np.eye(3); j, k = [(1, 2), (2, 0), (0, 1)][i]
    R[j, j] = c; R[j, k] = -s; R[k, j] = s; R[k, k] = c; return R


def inside(X, a, e, R, t):
    L = (X - t) @ R; m = (np.abs(L) < a).all(1); out = np.zeros(len(X), bool)
    if not m.any(): return out
    u = np.abs(L[m]) / a; e1, e2 = e
    with np.errstate(all="ignore"):
        F = ((u[:, 0] ** (2 / e2) + u[:, 1] ** (2 / e2)) ** (e2 / e1)) + u[:, 2] ** (2 / e1)
    out[m] = F < 0.9995; return out


def depth_in(P, a, e, R, t, d):
    """bool per point of P: inside the part shrunk by d (i.e. deeper than ~d)."""
    return inside(P, np.maximum(a - d, 1e-4), e, R, t)


def moves(p):
    a, R, t, e = p
    for i in range(3):
        for sg in (1, -1):
            for d in (0.02, 0.008, 0.003, -0.003, -0.008, -0.02):
                na = a.copy(); na[i] = max(a[i] + d / 2, 1e-3); yield (na, R, t + R[:, i] * sg * (na[i] - a[i]), e)
    for i in range(3):
        for ang in (0.06, 0.02, -0.02, -0.06): yield (a, R @ _rot(i, ang), t, e)
    for j in range(2):
        for de in (0.2, 0.07, -0.07, -0.2):
            ne = e.copy(); ne[j] = np.clip(e[j] + de, 0.1, 1.9)
            if ne[j] != e[j]: yield (a, R, t, ne)


def polish(X, y, w, parts, P=None, d_surf=0.006, sweeps=4, margin=0.05, c=0.0):
    """parts: list of (a, R, t, e).  P: input points; a move may not put more points deeper than d_surf inside a part."""
    parts = [tuple(np.array(v, float) for v in p) for p in parts]
    masks = [inside(X, *_args(p)) for p in parts]
    T = float((w * y).sum())
    def iou(u): I = float((w * (u & y)).sum()); U = T + float((w * (u & ~y)).sum()); return I / max(U, 1e-12)
    for _ in range(sweeps):
        changed = False
        for k in range(len(parts)):
            cnt = np.zeros(len(X), np.int16)
            for j, m in enumerate(masks):
                if j != k: cnt += m
            base = cnt > 0; base2 = cnt > 1
            a, R, t, e = parts[k]
            L = np.abs((X - t) @ R); near = (L < a + margin).all(1)          # moves only change points near the part
            Xn, yn, wn, bn, b2n = X[near], y[near], w[near], base[near], base2[near]
            uo = base | masks[k]; uo[near] = False
            I0 = float((w * (uo & y)).sum()); U0 = T + float((w * (uo & ~y)).sum())
            far = ~near; O0 = float((w * (base2 | (base & masks[k])))[far].sum()); N0 = float((w * uo).sum())
            def val(m):
                u = bn | m; v = (I0 + float((wn * (u & yn)).sum())) / max(U0 + float((wn * (u & ~yn)).sum()), 1e-12)
                if c: v -= c * (O0 + float((wn * (b2n | (bn & m))).sum())) / max(N0 + float((wn * u).sum()), 1e-12)
                return v
            cur = val(masks[k][near])
            sv = None if P is None else int(depth_in(P, *_args(parts[k]), d_surf).sum())
            while True:
                best, bq, bm = cur, None, None
                for q in moves(parts[k]):
                    if P is not None and int(depth_in(P, *_args(q), d_surf).sum()) > sv: continue
                    m = inside(Xn, *_args(q)); v = val(m)
                    if v > best + 1e-7: best, bq, bm = v, q, m
                if bq is None: break
                parts[k] = bq; cur = best; changed = True
                if P is not None: sv = int(depth_in(P, *_args(bq), d_surf).sum())
                mk = masks[k].copy(); mk[near] = bm; masks[k] = mk
                L = np.abs((X - bq[2]) @ bq[1])
                if not ((L < bq[0]).all(1) <= near).all(): break                # the part left its neighbourhood: recompute
        if not changed: break
    return parts


def _args(p):
    a, R, t, e = p; return a, e, R, t
