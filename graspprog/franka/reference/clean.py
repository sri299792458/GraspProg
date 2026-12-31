"""Remove stray points of a single view on a table (c4).

A view of an object on a table (1 in 4 single views of the round's training data) lets table pixels next to the
object's outline into the cloud: some lie metres away (table far behind the object), some on the table right next to
the object's base.  Those metres-away points also set the voxel size in decompose (ext / 100), so they must go before
anything else.

clean(X, view) -> boolean mask of the points to keep.  view: the cloud is a single camera view (given:
sqg4.contract.Scene).  A complete cloud, or a view of under 10 distinct points, keeps every point.  For a view:
  1. single linkage of the distinct points with link L = max(LINK_MULT x sp, LINK_MIN), sp = the SP_PCT-th percentile
     of the nearest-neighbour distances (5 x the 25th percentile, at least 1.5 cm) -> connected pieces;
  2. the object piece = the piece with the largest seen area (number of points x min(its median spacing, SP_HI)^2)
     among the dense ones (median spacing <= SP_HI = 8 mm; if none is dense, the piece with the most points): far
     table regions are sparse (a pixel there spans centimetres);
  3. keep the object piece, the pieces within KEEP_D of it, and pieces at least BIG x its number of points and as
     dense (spacing <= SIM x its own); drop the rest;
  4. table_drop(): if the dropped points lie on one plane (the table), also drop the kept points less than TABLE_TOL
     above that plane.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

LINK_MULT, LINK_MIN = 5.0, 0.015
SP_PCT = 25
SP_HI = 0.008   # median spacing of an object piece seen from 0.3-0.6 m (a pixel spans ~1.2-2.5 mm)
KEEP_D = 0.15
BIG = 0.3
TABLE_TOL, TABLE_MIN, TABLE_SPAN, TABLE_LEFT, TABLE_MIN_LEFT = 0.001, 10, 0.3, 0.0, 30  # table plane from the far points (c4)
SIM = 1.5


def clean(X, view, keep_d=KEEP_D):
    X = np.asarray(X, float)
    U, inv = np.unique(X, axis=0, return_inverse=True); inv = inv.ravel()
    if len(U) < 10 or not view: return np.ones(len(X), bool)                         # a complete cloud keeps every point
    t = cKDTree(U); nn = t.query(U, 2)[0][:, 1]; sp = float(np.percentile(nn, SP_PCT))
    pr = t.query_pairs(max(LINK_MULT * sp, LINK_MIN), output_type="ndarray")
    G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(U), len(U)))
    nc, lab = connected_components(G, directed=False)
    if nc == 1: return np.ones(len(X), bool)
    u = np.bincount(lab, minlength=nc)
    spc = np.array([np.median(nn[lab == c]) if u[c] > 1 else np.inf for c in range(nc)])
    ok = spc <= SP_HI
    area = u * np.minimum(spc, SP_HI) ** 2                 # seen area of the piece (dense lines of edge pixels are small)
    main = int(np.argmax(np.where(ok, area, -1))) if ok.any() else int(np.argmax(u))
    tm = cKDTree(U[lab == main])
    dist = tm.query(U)[0]
    dc = np.full(nc, np.inf); np.minimum.at(dc, lab, dist)
    keep_c = (dc <= keep_d) | ((spc <= SIM * spc[main]) & (u >= BIG * u[main])); keep_c[main] = True   # a far piece as big as the object stays
    keep = keep_c[lab[inv]]
    return keep & ~table_drop(X, keep)


def _plane(P):
    c = P.mean(0); _, _, vt = np.linalg.svd(P - c, full_matrices=False); n = vt[2]; return n, -n @ c


def table_drop(X, keep, tol=None):
    """Table view (c4): the dropped far points are table pixels and lie on the table plane (median inlier share 1.0
    on stored views; alone views have no far points).  Fit that plane (RANSAC over the far points, 200 tries, 1 cm),
    refit it twice on the far points within 1 cm of it (the far points only), and drop the kept points less than
    TABLE_TOL (1 mm) above it or below it (the strip of table pixels joined to the object's base, which c2's extrusion
    turns into solid columns).  Fires only when at least TABLE_MIN far unique points spanning TABLE_SPAN exist and 80%
    of them lie within 1 cm of one plane; does nothing if fewer than TABLE_MIN_LEFT distinct points would be left.
    -> boolean mask over X of the points to drop."""
    tol = TABLE_TOL if tol is None else tol
    F = np.unique(X[~keep], axis=0)
    if len(F) < TABLE_MIN or np.linalg.norm(F.max(0) - F.min(0)) < TABLE_SPAN: return np.zeros(len(X), bool)
    rng = np.random.default_rng(0); best = (0, None)
    for _ in range(200):
        s = F[rng.choice(len(F), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn; d = -n @ s[0]; c = int((np.abs(F @ n + d) < 0.01).sum())
        if c > best[0]: best = (c, (n, d))
    if best[1] is None or best[0] < 0.8 * len(F): return np.zeros(len(X), bool)
    n, d = best[1]; K = X[keep]; sd = K @ n + d
    if np.median(sd) < 0: n, d, sd = -n, -d, -sd
    for _ in range(2):                         # refit on the far table points only: with the kept points within 1 cm
        Fi = F[np.abs(F @ n + d) < 0.01]       # (mostly the object's own base) the plane rose ~5 mm into the object
        n2, d2 = _plane(Fi)                    # and cut 5-33% of it away on ~1 in 5 table views (h3, sqg8 board 1120-204259-032)
        if n2 @ n < 0: n2, d2 = -n2, -d2
        n, d = n2, d2; sd = K @ n + d
    out = np.zeros(len(X), bool); out[np.flatnonzero(keep)[sd < tol]] = True
    left = len(np.unique(X[keep & ~out], axis=0)); before = len(np.unique(X[keep], axis=0))
    if left < max(TABLE_MIN_LEFT, TABLE_LEFT * before): return np.zeros(len(X), bool)    # the object piece was mostly table: leave it
    return out
