"""Completeness: add parts for given points that lie far from every part's surface (missed legs, arms, wing tips).

add_missing(points, prims, label, ...) -> list of Primitive (the old parts plus added ones).
For each added part the object's exact Chamfer distance (measures.surface, as the grader computes it) must drop, or
the part is not added.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from primitive import Primitive
import measures, knn_nb


def _dict(prims): return measures.as_dict(prims)


def surface_dist(points, D, n=20000, seed=1):
    """Distance from each given point to the parts' surface (dense draw of the surfaces)."""
    if len(D["size"]) == 0: return np.full(len(points), np.inf)
    S = measures.surface_points(D, n, np.random.default_rng(seed)).astype(float)
    S = S[np.isfinite(S).all(1)]
    if measures.NB: return knn_nb.nn_dist(np.ascontiguousarray(S, np.float64), np.ascontiguousarray(points, np.float64))
    return cKDTree(S).query(points)[0]


def clusters(P, radius, min_pts):
    """Connected groups of points (links shorter than radius), largest first, each with >= min_pts points."""
    if len(P) == 0: return []
    pairs = cKDTree(P).query_pairs(radius, output_type="ndarray")
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P)))
    _, lab = connected_components(A, directed=False)
    groups = [np.flatnonzero(lab == g) for g in np.unique(lab)]
    groups = [g for g in groups if len(g) >= min_pts]
    return sorted(groups, key=len, reverse=True)


def box_for(C, pad):
    """A superquadric box around points C along their principal axes."""
    c0 = C.mean(0)
    _, _, Vt = np.linalg.svd(C - c0, full_matrices=False)
    R = Vt.T
    if np.linalg.det(R) < 0: R[:, 2] = -R[:, 2]
    L = (C - c0) @ R
    lo, hi = L.min(0), L.max(0)
    t = c0 + R @ ((lo + hi) / 2)
    a = np.maximum((hi - lo) / 2 + pad, pad)
    return a, R, t


def add_missing(points, prims, label=None, X=None, max_parts=16, far=0.03, link=2.0, min_pts=6, pad=0.004,
                shapes=((0.2, 0.2), (0.2, 1.0), (1.0, 1.0)), max_add=4, min_gain=0.0, iou_w=0.0):
    """Accept a part if (Chamfer drop) + iou_w * (estimated IoU change) > min_gain.  The IoU is estimated on samples X
    labelled by `label` (needed only when iou_w > 0)."""
    P = np.asarray(points, float)
    prims = list(prims)
    if iou_w > 0:
        y = label(X)
        masks = {}                                  # inside mask on X per part, kept while the part is unchanged (b3)
        def est(D):
            u = np.zeros(len(X), bool)
            for i in range(len(D["size"])):
                one = {k: D[k][i:i + 1] for k in ("size", "shape", "R", "t", "taper", "bend")}
                key = b"".join(np.ascontiguousarray(one[k]).tobytes() for k in ("size", "shape", "R", "t", "taper", "bend"))
                if key not in masks: masks[key] = measures.inside_count(one, X) > 0
                u |= masks[key]
            return (u & y).sum() / max((u | y).sum(), 1)
    med = float(np.median(cKDTree(P).query(P, k=2)[0][:, 1]))
    D = _dict(prims)
    cur = measures.surface(D, P)["chamfer"]
    cur_iou = est(D) if iou_w > 0 else 0.0
    added = 0
    tried = set()
    while len(prims) < max_parts and added < max_add:
        d = surface_dist(P, D)
        cand = np.flatnonzero(d > far)
        if len(cand) == 0: break
        out = measures.inside_count(D, P[cand]) == 0 if len(D["size"]) else np.ones(len(cand), bool)
        cand = cand[out]
        groups = [g for g in clusters(P[cand], link * med, min_pts) if tuple(cand[g[:3]]) not in tried]
        if not groups: break
        g = groups[0]; tried.add(tuple(cand[g[:3]]))
        C = P[cand[g]]
        # grow the group by the given points near it that are also not yet well covered (d > far / 2)
        dC = knn_nb.nn_dist(np.ascontiguousarray(C, np.float64), np.ascontiguousarray(P, np.float64)) if measures.NB else cKDTree(C).query(P)[0]
        near = np.flatnonzero((dC < link * med) & (d > far / 2))
        C = P[near] if len(near) >= len(C) else C
        a, R, t = box_for(C, pad)
        best = None
        for e in shapes:
            q = Primitive(size=a, shape=np.array(e), R=R, t=t, note="b2 completeness")
            D2 = _dict(prims + [q])
            ch = measures.surface(D2, P)["chamfer"]
            io = est(D2) if iou_w > 0 else 0.0
            gain = (cur - ch) + iou_w * (io - cur_iou)
            if best is None or gain > best[0]: best = (gain, q, ch, io)
        if best[0] > min_gain:
            prims.append(best[1]); D = _dict(prims); cur, cur_iou = best[2], best[3]; added += 1
    return prims
