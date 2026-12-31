"""(fast-shape) nearest-neighbour DISTANCES in numba, the same numbers as scipy's cKDTree(data).query(q)[0]: the
squared distance is summed as cKDTree does for 3-D points, ((0 + d0 d0) + d1 d1) + d2 d2, in float64 (float32 input is
widened first), and the distance is its square root.  The nearest point is found on a uniform grid of cells (ring by
ring until no unvisited cell can hold a nearer point); which of several equally near points is found does not matter
for the distance.  Checked against cKDTree on the program's own clouds and part surfaces (tests/t_knn.py)."""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _build(D, per_cell):
    m = D.shape[0]
    lo = np.empty(3); hi = np.empty(3)
    for a in range(3): lo[a] = D[0, a]; hi[a] = D[0, a]
    for i in range(m):
        for a in range(3):
            if D[i, a] < lo[a]: lo[a] = D[i, a]
            if D[i, a] > hi[a]: hi[a] = D[i, a]
    ext = 0.0
    for a in range(3): ext = max(ext, hi[a] - lo[a])
    ext = max(ext, 1e-9)
    # cell size: about per_cell points per non-empty cell for points on a surface (area ~ ext^2)
    h = ext / max(1.0, np.sqrt(m / per_cell))
    n = np.empty(3, np.int64)
    for a in range(3): n[a] = max(1, int((hi[a] - lo[a]) / h) + 1)
    nc = n[0] * n[1] * n[2]
    cell = np.empty(m, np.int64); start = np.zeros(nc + 1, np.int64)
    for i in range(m):
        c0 = min(n[0] - 1, int((D[i, 0] - lo[0]) / h)); c1 = min(n[1] - 1, int((D[i, 1] - lo[1]) / h)); c2 = min(n[2] - 1, int((D[i, 2] - lo[2]) / h))
        c = (c0 * n[1] + c1) * n[2] + c2; cell[i] = c; start[c + 1] += 1
    for c in range(nc): start[c + 1] += start[c]
    pos = start[:-1].copy(); order = np.empty(m, np.int64)
    for i in range(m):
        c = cell[i]; order[pos[c]] = i; pos[c] += 1
    P = np.empty((m, 3))
    for q in range(m):
        i = order[q]; P[q, 0] = D[i, 0]; P[q, 1] = D[i, 1]; P[q, 2] = D[i, 2]
    return P, start, lo, h, n


@nb.njit(cache=True)
def _query(P, start, lo, h, n, Q, out):
    n0 = n[0]; n1 = n[1]; n2 = n[2]
    for qi in range(Q.shape[0]):
        x0 = Q[qi, 0]; x1 = Q[qi, 1]; x2 = Q[qi, 2]
        f0 = (x0 - lo[0]) / h; f1 = (x1 - lo[1]) / h; f2 = (x2 - lo[2]) / h
        c0 = int(np.floor(f0)); c1 = int(np.floor(f1)); c2 = int(np.floor(f2))
        best = np.inf; r = 0
        while True:
            a0 = max(c0 - r, 0); b0 = min(c0 + r, n0 - 1)
            a1 = max(c1 - r, 0); b1 = min(c1 + r, n1 - 1)
            a2 = max(c2 - r, 0); b2 = min(c2 + r, n2 - 1)
            for i in range(a0, b0 + 1):
                ei = i == c0 - r or i == c0 + r
                for j in range(a1, b1 + 1):
                    ej = ei or j == c1 - r or j == c1 + r
                    if ej:
                        k = a2; step = 1
                    else:                                  # inner cells of this face were seen: only the two ends
                        k = c2 - r; step = 2 * r
                        if step == 0: step = 1
                    while k <= b2:
                        if k >= a2:
                            c = (i * n1 + j) * n2 + k
                            for p in range(start[c], start[c + 1]):
                                d0 = x0 - P[p, 0]; d1 = x1 - P[p, 1]; d2 = x2 - P[p, 2]
                                s = (d0 * d0 + d1 * d1) + d2 * d2
                                if s < best: best = s
                        k += step
            # every unvisited data point lies outside the box of cells c - r .. c + r: at least `bound` away
            bound = min(min(x0 - (lo[0] + (c0 - r) * h), (lo[0] + (c0 + r + 1) * h) - x0),
                        min(min(x1 - (lo[1] + (c1 - r) * h), (lo[1] + (c1 + r + 1) * h) - x1), min(x2 - (lo[2] + (c2 - r) * h), (lo[2] + (c2 + r + 1) * h) - x2)))
            if best < np.inf and bound > 0 and best <= bound * bound * (1 - 1e-12): break
            if c0 - r <= 0 and c0 + r >= n0 - 1 and c1 - r <= 0 and c1 + r >= n1 - 1 and c2 - r <= 0 and c2 + r >= n2 - 1: break
            r += 1
        out[qi] = np.sqrt(best)


@nb.njit(cache=True)
def _within(P, start, lo, h, n, Q, ub, out):
    """out[i] = (s < ub * ub) and (sqrt(s) < ub), s the squared distance to the nearest point (as cKDTree's
    query(x, distance_upper_bound=ub)[0] < ub); the search stops once no point within ub can remain."""
    n0 = n[0]; n1 = n[1]; n2 = n[2]; ub2 = ub * ub
    for qi in range(Q.shape[0]):
        x0 = Q[qi, 0]; x1 = Q[qi, 1]; x2 = Q[qi, 2]
        c0 = int(np.floor((x0 - lo[0]) / h)); c1 = int(np.floor((x1 - lo[1]) / h)); c2 = int(np.floor((x2 - lo[2]) / h))
        best = np.inf; r = 0
        while True:
            a0 = max(c0 - r, 0); b0 = min(c0 + r, n0 - 1)
            a1 = max(c1 - r, 0); b1 = min(c1 + r, n1 - 1)
            a2 = max(c2 - r, 0); b2 = min(c2 + r, n2 - 1)
            for i in range(a0, b0 + 1):
                ei = i == c0 - r or i == c0 + r
                for j in range(a1, b1 + 1):
                    ej = ei or j == c1 - r or j == c1 + r
                    if ej:
                        k = a2; step = 1
                    else:
                        k = c2 - r; step = 2 * r
                        if step == 0: step = 1
                    while k <= b2:
                        if k >= a2:
                            c = (i * n1 + j) * n2 + k
                            for p in range(start[c], start[c + 1]):
                                d0 = x0 - P[p, 0]; d1 = x1 - P[p, 1]; d2 = x2 - P[p, 2]
                                s = (d0 * d0 + d1 * d1) + d2 * d2
                                if s < best: best = s
                        k += step
            if best < ub2: break                       # found one within ub: the answer is True or decided by sqrt below
            bound = min(min(x0 - (lo[0] + (c0 - r) * h), (lo[0] + (c0 + r + 1) * h) - x0),
                        min(min(x1 - (lo[1] + (c1 - r) * h), (lo[1] + (c1 + r + 1) * h) - x1), min(x2 - (lo[2] + (c2 - r) * h), (lo[2] + (c2 + r + 1) * h) - x2)))
            if bound > ub * (1 + 1e-9): break             # nothing unvisited lies within ub
            if c0 - r <= 0 and c0 + r >= n0 - 1 and c1 - r <= 0 and c1 + r >= n1 - 1 and c2 - r <= 0 and c2 + r >= n2 - 1: break
            r += 1
        out[qi] = best < ub2 and np.sqrt(best) < ub


@nb.njit(cache=True)
def nn_dist(D, Q, per_cell=32.0):
    """distance from each row of Q to the nearest row of D (both (., 3) float64)."""
    P, start, lo, h, n = _build(D, per_cell); out = np.empty(Q.shape[0]); _query(P, start, lo, h, n, Q, out); return out


class Tree:
    """A grid over data points, queried for nearest distances many times (like a cKDTree kept for reuse)."""
    def __init__(self, D, per_cell=32.0):
        D = np.ascontiguousarray(np.asarray(D, np.float64)); self.m = len(D)
        self.P, self.start, self.lo, self.h, self.n = _build(D, per_cell)

    def within(self, Q, ub):
        Q = np.ascontiguousarray(np.asarray(Q, np.float64)); out = np.empty(len(Q), np.bool_); _within(self.P, self.start, self.lo, self.h, self.n, Q, float(ub), out); return out

    def dist(self, Q):
        Q = np.ascontiguousarray(np.asarray(Q, np.float64)); out = np.empty(len(Q)); _query(self.P, self.start, self.lo, self.h, self.n, Q, out); return out
