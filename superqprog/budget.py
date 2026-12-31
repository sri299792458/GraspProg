"""Parts per object (b4): prune parts after the joint refine.

The greedy is run with a low gain threshold (more parts than needed), all parts are refined together, and then parts
are removed one at a time, always the one whose removal lowers the IoU against the fit sample the least, while that
loss is below `lam`.  The survivors are refined again briefly.  A part's removal cost after the refine is a better
measure of its worth than the greedy's gain when it was added (later parts and the refine change what each covers).
"""
import numpy as np
import sqfit


def sub(S, idx): return {k: np.asarray(v)[idx] for k, v in S.items()}


def _surface_stats(S, pts, n=1500, seed=0):
    """Per part: mean distance of ~n area-uniform surface samples to the nearest given point (acc), the part's surface
    area, and for every given point the distance to the nearest sample of that part (D, (K, m))."""
    from scipy.spatial import cKDTree
    import measures, knn_nb, measures_nb                  # verbatim copy of the grader's part mesh (b2)
    rng = np.random.default_rng(seed); K = len(S["t"]); NB = measures.NB
    tp = knn_nb.Tree(pts) if NB else cKDTree(pts)
    acc = np.zeros(K); area = np.zeros(K); D = np.zeros((K, len(pts)))
    for k in range(K):
        V, F = measures.part_mesh(S["a"][k], S["e"][k], S["R"][k], S["t"][k], taper=S["k"][k] if "k" in S else None)
        if NB:                                            # (fast-shape) the same numbers: B - A and C - A once per triangle
            A, BA, CA, ar = measures_nb.tris(np.ascontiguousarray(V, float), F); area[k] = ar.sum()
            pick = np.minimum(np.searchsorted(np.cumsum(ar), rng.random(n) * ar.sum()), len(ar) - 1)
            r1, r2 = rng.random(n), rng.random(n); f = r1 + r2 > 1; r1[f] = 1 - r1[f]; r2[f] = 1 - r2[f]
            Z = A[pick] + r1[:, None] * BA[pick] + r2[:, None] * CA[pick]
        else:
            A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            ar = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1); area[k] = ar.sum()
            pick = np.minimum(np.searchsorted(np.cumsum(ar), rng.random(n) * ar.sum()), len(ar) - 1)
            r1, r2 = rng.random(n), rng.random(n); f = r1 + r2 > 1; r1[f] = 1 - r1[f]; r2[f] = 1 - r2[f]
            Z = A[pick] + r1[:, None] * (B[pick] - A[pick]) + r2[:, None] * (C[pick] - A[pick])
        if NB: acc[k] = tp.dist(Z).mean(); D[k] = knn_nb.nn_dist(np.ascontiguousarray(Z, np.float64), np.ascontiguousarray(pts, np.float64))
        else: acc[k] = tp.query(Z)[0].mean(); D[k] = cKDTree(Z).query(pts)[0]
    return acc, area, D


def prune(Xs, ys, ws, S, lam, alpha=0.0, beta=0.0, pts=None):
    """-> (S restricted to the kept parts, kept indices).  Never removes the last part.
    Greedy removal on J = IoU - alpha * overlap - beta * Chamfer - lam * (number of parts): remove the part whose
    removal raises J most, while J rises.  IoU and overlap (weight inside two or more parts / weight inside at least
    one, as the scorer's overlap) are measured on the fit sample; Chamfer (only if beta > 0; needs the given points
    `pts`) is the expected Chamfer distance of the kept parts' surfaces vs pts, from per-part surface samples.
    With alpha = beta = 0 this is 'remove the part that costs least IoU while it costs < lam'."""
    M = sqfit.signed_radial(Xs, S["t"], S["R"], S["a"], S["e"], S.get("k")) <= -1e-4          # (K, n), the hard_iou test
    y = ys > 0.5; T = float((ws * y).sum())
    if beta > 0: acc, area, D = _surface_stats(S, pts)

    def J(m):
        c = M[m].sum(0); u = c >= 1; I = float((ws * (u & y)).sum()); Wu = float((ws * u).sum())
        v = I / max(T + Wu - I, 1e-12) - alpha * float((ws * (c >= 2)).sum()) / max(Wu, 1e-12) - lam * len(m)
        if beta > 0: v -= beta * 0.5 * ((area[m] * acc[m]).sum() / area[m].sum() + D[m].min(0).mean())
        return v

    keep = list(range(len(S["t"]))); cur = J(keep)
    while len(keep) > 1:
        vals = [J([j for j in keep if j != i]) for i in keep]; i = int(np.argmax(vals))
        if vals[i] <= cur: break
        cur = vals[i]; keep.pop(i)
    return sub(S, keep), keep
