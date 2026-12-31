"""Lamp shades as thin shells (d3).

A lamp's shade is an open thin wall; in the complete meshes its inside is empty, but the ray labeller fills it (the
horizontal rays hit the wall all round and the downward ones the base or the floor).  Objects shaped like a lamp with a
shade -- a narrow waist (the seen points between 20% and 50% of the height span < WAIST x the width of those above 60%)
on a slender body (largest horizontal width < SLENDER x height) -- keep, above SHELL_FROM x the height, only the inside
within SHELL_R of a seen point.  On dev the gate picks ~7% of the ray-labelled objects, ~90% of them lamps.
Label IoU per ray-labelled object: dev +0.0048, d6's 400 non-dev objects +0.0071.
"""
import numpy as np
from scipy.spatial import cKDTree
import knn_nb
NB = True   # (fast-shape) near test through knn_nb (same result)

WAIST, SLENDER, SHELL_FROM, SHELL_R = 0.6, 0.8, 0.4, 0.015
SEAT_BAND, SEAT_UP = (0.4, 0.7), 0.2     # e4: a seat (>= 20% vertical normals at 40-70% of the height) is not a shade
_DIRS = np.array([[np.cos(a), np.sin(a)] for a in np.radians([0, 45, 90, 135])])


def _width(Q):
    """largest extent of the points seen from above (over 4 directions)."""
    if len(Q) < 5: return 0.0
    u = Q[:, [0, 2]] @ _DIRS.T
    return float((u.max(0) - u.min(0)).max())


def shade_like(P, waist=WAIST, slender=SLENDER):
    P = np.asarray(P, float); y0, y1 = P[:, 1].min(), P[:, 1].max(); H = y1 - y0
    if H <= 0: return False
    z = (P[:, 1] - y0) / H
    mid, top = _width(P[(z > 0.2) & (z < 0.5)]), _width(P[z > 0.6])
    if not (top > 0 and mid < waist * top and _width(P) < slender * H): return False
    if SEAT_UP:                                   # e4: swivel and bar chairs (pedestal under a wide seat) pass the waist test
        b = (z > SEAT_BAND[0]) & (z < SEAT_BAND[1])
        if b.sum() >= 12:
            _, idx = cKDTree(P).query(P[b], 12); C = P[idx] - P[idx].mean(1, keepdims=True)
            nrm = np.linalg.eigh(np.einsum("nki,nkj->nij", C, C))[1][:, :, 0]
            if (np.abs(nrm[:, 1]) > 0.8).mean() >= SEAT_UP: return False
    return True


class Shell:
    """label, but above SHELL_FROM x the height only within SHELL_R of a seen point; .grid like the labellers."""
    def __init__(self, label, P, start=SHELL_FROM, r=SHELL_R):
        P = np.asarray(P, float); self.label = label; self.tree = cKDTree(P); self.gtree = knn_nb.Tree(P); self.r = r
        self.ycut = P[:, 1].min() + start * (P[:, 1].max() - P[:, 1].min())
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (self(g).reshape(ins.shape), o, h)

    def __call__(self, X):
        X = np.asarray(X, float); out = self.label(X)
        hi = np.where(out & (X[:, 1] > self.ycut))[0]
        if len(hi): out[hi] = self.gtree.within(X[hi], self.r) if NB else self.tree.query(X[hi], k=1, distance_upper_bound=self.r)[0] < self.r
        return out
