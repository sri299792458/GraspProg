"""The given points against the open gripper (h3, 2026-11-21).  The grasp step gets the points; they only JUDGE poses
that come from the parts.

observed(points, view) -> the distinct given points after clean.py's stray removal (view: the given flag; a complete
    cloud keeps every point).  The table strip of tablestrip.py is NOT removed here.
clearance(X, R, t, reach) -> (K, P) per pose and gripper piece (collide.PIECES, tagged hand or finger in hand.py;
    Franka: 0 hand, 1 -x finger, 2 +x finger):
    min over the points of the piece's hull plane function max_j(n_j . x + d_j) (= distance outside the hull where a
    face is nearest, an underestimate near edges; <= 0 inside the hull), capped at reach.
"""
import numpy as np
import collide, clean

PIECES = collide.PIECES


def observed(points, view):
    """The given points after decompose's stray removal (view: given flag) -> the distinct points"""
    X = np.asarray(points, float)
    X = X[clean.clean(X, view)]
    return np.unique(X, axis=0)


def clearance(X, R, t, reach=0.01, chunk=512):
    K = len(R); out = np.full((K, len(PIECES)), reach, np.float32)
    if K == 0 or len(X) == 0: return out
    X32 = np.asarray(X, np.float32); r = np.float32(reach)
    box = [(p["lo"].astype(np.float32) - r, p["hi"].astype(np.float32) + r) for p in PIECES]
    eqs = [(p["eq"][:, :3].T.astype(np.float32), p["eq"][:, 3].astype(np.float32)) for p in PIECES]
    glo = np.min([b[0] for b in box], 0); ghi = np.max([b[1] for b in box], 0); gx = max(ghi[0], -glo[0])   # |x| bound of all pieces
    for s0 in range(0, K, chunk):
        R_ = R[s0:s0 + chunk].astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32)
        tl = np.einsum("ki,kij->kj", t_, R_)
        L = [X32 @ R_[:, :, a].T - tl[:, a] for a in range(3)]          # (n, k) gripper-frame coordinates
        near = (L[1] > glo[1]) & (L[1] < ghi[1]) & (L[2] > glo[2]) & (L[2] < ghi[2]) & (np.abs(L[0]) < gx)
        nn, kk = np.nonzero(near)
        if not len(nn): continue
        Q = np.stack([L[0][nn, kk], L[1][nn, kk], L[2][nn, kk]], 1)
        for q in range(len(PIECES)):
            lo, hi = box[q]; m = np.flatnonzero((Q >= lo).all(1) & (Q <= hi).all(1))
            if not len(m): continue
            f = (Q[m] @ eqs[q][0] + eqs[q][1]).max(1)
            np.minimum.at(out[s0:s0 + chunk, q], kk[m], np.minimum(f, r))
    return out
