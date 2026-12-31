"""The given points against the open gripper (h3, 2026-11-21).  The grasp step gets the points; they only JUDGE poses
that come from the parts.

observed(points, view) -> the distinct given points after clean.py's stray removal (view: the given flag; a complete
    cloud keeps every point).  The table strip of tablestrip.py is NOT removed here.
clearance(X, R, t, reach) -> (K, 3) per pose and gripper piece (0 hand, 1 -x finger, 2 +x finger, collide.PIECES):
    min over the points of the piece's hull plane function max_j(n_j . x + d_j) (= distance outside the hull where a
    face is nearest, an underestimate near edges; <= 0 inside the hull), capped at reach.
"""
import numpy as np
import geom
import collide, clean
import kern
import kgpu

PIECES = collide.PIECES


def observed(points, view):
    """The given points after decompose's stray removal (view: given flag) -> the distinct points"""
    X = np.asarray(points, float)
    X = X[clean.clean(X, view)]
    return geom.unique_rows(X)


def clearance(X, R, t, reach=0.01, chunk=512):
    """Compiled (kern.clearance_k): the numbers of clearance_numpy below, which is kept for checks."""
    K = len(R); r = np.float32(reach)
    if K == 0 or len(X) == 0: return np.full((K, 3), reach, np.float32)
    lo = np.array([p["lo"].astype(np.float32) - r for p in PIECES], np.float32); hi = np.array([p["hi"].astype(np.float32) + r for p in PIECES], np.float32)
    eq = [np.ascontiguousarray(p["eq"][:, :3], np.float32) for p in PIECES]; d = [np.ascontiguousarray(p["eq"][:, 3], np.float32) for p in PIECES]
    if kgpu.OK: return kgpu.clearance(X, R, t, r, lo, hi, eq, d)     # gpu version
    return kern.clearance_k(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(R, np.float32), np.ascontiguousarray(t, np.float32), r, lo, hi, lo.min(0), hi.max(0),
                            eq[0], d[0], eq[1], d[1], eq[2], d[2], chunk)


def clearance_numpy(X, R, t, reach=0.01, chunk=512):
    K = len(R); out = np.full((K, 3), reach, np.float32)
    if K == 0 or len(X) == 0: return out
    X32 = np.asarray(X, np.float32); r = np.float32(reach)
    box = [(p["lo"].astype(np.float32) - r, p["hi"].astype(np.float32) + r) for p in PIECES]
    eqs = [(p["eq"][:, :3].T.astype(np.float32), p["eq"][:, 3].astype(np.float32)) for p in PIECES]
    glo = np.min([b[0] for b in box], 0); ghi = np.max([b[1] for b in box], 0)
    for s0 in range(0, K, chunk):
        R_ = R[s0:s0 + chunk].astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32)
        tl = np.einsum("ki,kij->kj", t_, R_)
        L = [X32 @ R_[:, :, a].T - tl[:, a] for a in range(3)]          # (n, k) gripper-frame coordinates
        near = (L[1] > glo[1]) & (L[1] < ghi[1]) & (L[2] > glo[2]) & (L[2] < ghi[2]) & (np.abs(L[0]) < ghi[0])
        nn, kk = np.nonzero(near)
        if not len(nn): continue
        Q = np.stack([L[0][nn, kk], L[1][nn, kk], L[2][nn, kk]], 1)
        for q in range(3):
            lo, hi = box[q]; m = np.flatnonzero((Q >= lo).all(1) & (Q <= hi).all(1))
            if not len(m): continue
            f = (Q[m] @ eqs[q][0] + eqs[q][1]).max(1)
            np.minimum.at(out[s0:s0 + chunk, q], kk[m], np.minimum(f, r))
    return out
