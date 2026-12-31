"""2.5D column labeller (d6): for low, upholstered-looking objects (sofas, beds, armchairs), everything under the seen
top surface down to the floor is inside.

Seen from above, the input is binned into vertical columns of width G.  The footprint is the set of columns holding
input points, closed with a disk of radius CLOSE columns and with its holes filled.  The top of a column is its highest
input point (columns of the footprint without points take the top of the nearest column with points).  The floor is
the lowest input point.  A point x is inside when its column is in the footprint and floor <= x_y <= top.

`solid_like(points)` is the rule that says when to use it (worked out on the 400 dev objects, checked on halves):
the object is low (height above the floor < 0.64 in program units, where the largest coordinate is 0.5) and its top is
not one flat slab (fewer than 60% of the footprint's columns have a top within 20% of the height from the highest
top).  Low objects with a flat top are mostly tables (open underneath); low objects with a stepped top are sofas,
beds and armchairs (solid down to the floor).  On dev, label IoU vs the true labels: the visibility labeller 0.495;
this choice per object 0.524 (this labeller on the chosen 22% of objects: sofa 0.70 vs 0.53, bed 0.66 vs 0.55).
"""
import numpy as np
from scipy import ndimage

G, CLOSE = 0.02, 3
LOW_H, FLAT_E, FLAT_FRAC = 0.64, 0.2, 0.6


def _disk(r):
    a = np.arange(-r, r + 1); return (a[:, None] ** 2 + a[None, :] ** 2) <= r * r


class Columns:
    def __init__(self, P, g=G, close=CLOSE, pad=0.06, convex=False, dilate=1, hull_reach=None):
        P = np.asarray(P, float); self.g = g
        self.floor = float(np.quantile(P[:, 1], 0.001))
        self.lo = P[:, [0, 2]].min(0) - pad; n = np.ceil((P[:, [0, 2]].max(0) + pad - self.lo) / g).astype(int) + 1; self.n = n
        ij = self.cell(P); k = ij[:, 0] * n[1] + ij[:, 1]
        top = np.full(n[0] * n[1], -np.inf); np.maximum.at(top, k, P[:, 1]); top = top.reshape(n)
        F0 = np.isfinite(top)
        F = ndimage.binary_closing(np.pad(F0, close + 1), _disk(close))[close + 1:-close - 1, close + 1:-close - 1]
        self.F = ndimage.binary_fill_holes(F | F0)
        if convex:                                     # footprint = convex hull of the seen columns (sofa backs, bed ends)
            from scipy.spatial import Delaunay, ConvexHull
            ii = np.argwhere(F0)
            try:
                tri = Delaunay(ii[ConvexHull(ii).vertices].astype(float))
                H = (tri.find_simplex(np.argwhere(np.ones(n, bool)).astype(float)) >= 0).reshape(n)
                if hull_reach is not None:             # m1: only hull columns within hull_reach columns of the closed footprint (an L's notch stays open)
                    H &= ndimage.distance_transform_edt(~self.F) <= hull_reach
                self.F |= H
            except Exception:
                pass
        idx = ndimage.distance_transform_edt(~F0, return_distances=False, return_indices=True)
        self.top = np.where(self.F, top[idx[0], idx[1]], -np.inf)
        if dilate > 1:                                 # top map grown by a dilate x dilate window (sparse columns)
            self.top = np.where(self.F, ndimage.grey_dilation(np.where(self.F, self.top, -9.0), size=dilate), -np.inf)

    def cell(self, X):
        return np.clip(((X[:, [0, 2]] - self.lo) / self.g).astype(int), 0, self.n - 1)

    def __call__(self, X):
        X = np.asarray(X, float); ij = self.cell(X)
        inb = ((X[:, [0, 2]] >= self.lo) & (X[:, [0, 2]] < self.lo + self.n * self.g)).all(1)
        i, j = ij[:, 0], ij[:, 1]; y = X[:, 1]
        return inb & self.F[i, j] & (y <= self.top[i, j]) & (y >= self.floor)

    def stats(self):
        T = self.top[self.F]; H = float(T.max() - self.floor)
        return H, float((T > T.max() - FLAT_E * H).mean())


def solid_like(C):
    """C: a Columns made with the plain footprint (labeller() keeps the decision in C.solid)."""
    if hasattr(C, "solid"): return C.solid
    H, flat = C.stats()
    return H < LOW_H and flat < FLAT_FRAC


def _grid_points(n, lo=-0.75, hi=0.75):
    h = (hi - lo) / n; o = lo + 0.5 * h
    return np.stack(np.meshgrid(*[o + h * np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3), np.full(3, o), h


RIM, UNDER_Q, UNDER_A = 3, 0.05, 0.75


def underside(P, C0):
    """Height of the underside of a solid that stands on legs (d2).  Sofas and beds are not solid to the floor: their
    base sits 5-25% of the height above the lowest seen point (the feet).  The rim columns of the footprint (footprint
    minus its RIM-column erosion) see the skirt from the side; the UNDER_Q quantile of their lowest seen points, moved
    UNDER_A of the way up from the floor, is the underside.  Label IoU on the dev objects that solid_like takes:
    0.690 -> 0.746 (+0.056 +- 0.007; seed 1: +0.057 +- 0.007); higher quantiles or the full way up overshoot."""
    k = C0.cell(P); low = np.full(C0.n, np.inf); np.minimum.at(low, (k[:, 0], k[:, 1]), P[:, 1])
    rim = C0.F & ~ndimage.binary_erosion(C0.F, iterations=RIM); v = low[rim & np.isfinite(low)]
    if len(v) == 0: return C0.floor
    return C0.floor + UNDER_A * max(float(np.quantile(v, UNDER_Q)) - C0.floor, 0.0)


def labeller(P, n=64, convex=True, hull_reach=None):
    """The column labeller: label(X) -> bool, with label.grid = (inside bool grid (n,n,n), origin, h) like
    visibility.labeller.  For solid_like objects the floor is raised to `underside` (d2)."""
    C0 = Columns(P); solid = solid_like(C0)      # the rule is stated on the plain (closed) footprint
    C = Columns(P, convex=convex, hull_reach=hull_reach); C.solid = solid
    if solid and UNDER_A > 0: C.floor = underside(np.asarray(P, float), C0)
    g, o, h = _grid_points(n)
    C.grid = (C(g).reshape(n, n, n), o, h)
    return C


class Within:
    """`label` cut to the column envelope of the points: inside only if also in the footprint (closed with a 3-column
    disk) and not above the seen top of its column (top map grown by a 3x3 window).  For the objects that keep the
    visibility labeller: it removes what the rays fill above the seen tops (open lamp shades, plant foliage) and beside
    the footprint (d6; dev label IoU on the 312 objects that are not solid_like 0.495 -> 0.514)."""
    def __init__(self, label, P):
        self.label = label; self.E = Columns(P, dilate=3)
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (ins & self.E(g).reshape(ins.shape), o, h)

    def __call__(self, X):
        return self.label(X) & self.E(X)
