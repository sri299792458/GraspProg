"""Table views: drop the strip of table pixels along the object's outline (g4).

In a table view of the round's training renderer the object's outline in the image is noisy, so pixels up to ~2 px
outside the true outline are kept.  clean.py drops the ones that see the table or background far away (and, from the
plane of those far points, the strip next to the base: c4) - but in about 60% of table views there are no far points,
and the strip stays: on dev (seed 0) 11% of the kept unique points of a table view lie > 3 mm off the object, a quarter
of them > 2 cm.

Seen from the given camera (camera.given, camera.image), those strip points are (dev, 91 table views): within ~2 px of
an object pixel (median 1.4 px, 90% < 2.3 px) and BEHIND it by a depth jump (median 5 cm, 90% > 1.9 cm), and they lie
on one plane, the table.  Object faces seen at a grazing angle also give depth jumps between neighbouring pixels, but there the
nearer pixel lies on the same plane; on the table, the nearer pixel is the object, off the plane.  So:
  1. pairs (p, q) of points within RM image spacings (one spacing = the median image distance to the nearest
     neighbour, at least 1 pixel) of each other with q nearer than p by more than J;
  2. RANSAC over the far points p for the plane with the most points p whose q lies > OFF off the plane ("supported"),
     minus LAM x the plane's other inliers;
  3. accept only a plane that looks like a table under an object: >= MIN_SUP supported points, at most UNS_FR x that
     many unsupported inliers, the rest of the points on the camera's side of it (>= SIDE), a median jump >= GAP, and
     facing the camera (|cos| between its normal and the view direction >= COSV);
  4. drop the points within PT of it (unless fewer than 20 points would be left).
The thresholds were set on those dev table views.  On dev table views it removes 60% of the strip points the earlier steps left (on 280 table views of other objects 64%),
and fires on 3 of 270 alone views (other objects: 4 of 237), dropping 0.03-0.06% of real object points overall.
"""
import numpy as np
from scipy.spatial import cKDTree
import camera

J, RM, OFF, PT, LAM, ITERS = 0.012, 2.6, 0.01, 0.003, 3.0, 400
MIN_SUP, UNS_FR, SIDE, GAP, COSV = 25, 0.2, 0.95, 0.03, 0.8


def _pairs(I, z):
    t = cKDTree(I); s = float(np.median(t.query(I, 2)[0][:, 1])); R = RM * max(s, 1.0)
    pr = t.query_pairs(R, output_type="ndarray")
    if len(pr) == 0: return np.zeros((0, 2), int)
    a, b = pr[:, 0], pr[:, 1]; sw = z[a] < z[b]; p = np.where(sw, b, a); q = np.where(sw, a, b)     # p behind q
    keep = z[p] - z[q] > J
    return np.stack([p[keep], q[keep]], 1)


def _support(U, PQ, n, d):
    sd = U @ n + d; inl = np.abs(sd) < PT
    ok = inl[PQ[:, 0]] & (np.abs(sd[PQ[:, 1]]) > OFF)
    sup = np.zeros(len(U), bool); sup[PQ[ok, 0]] = True
    return sd, inl, sup


def strip(X, cam):
    """X: the points of a view kept so far; cam: the given camera (camera.given: C, look, pixel) or None.
    -> boolean mask over X of the strip points to drop (all False when no table plane is accepted)."""
    X = np.asarray(X, float); none = np.zeros(len(X), bool)
    if cam is None: return none
    C, look, pixel = cam
    U, inv = np.unique(X, axis=0, return_inverse=True); inv = inv.ravel()
    if len(U) < 50: return none
    I, z, _ = camera.image(U, C, look, pixel)
    PQ = _pairs(I, z); cand = np.unique(PQ[:, 0]) if len(PQ) else np.zeros(0, int)
    if len(cand) < MIN_SUP: return none
    rng = np.random.default_rng(0); best = (-np.inf, None)
    for _ in range(ITERS):
        s = U[rng.choice(cand, 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn; d = -n @ s[0]; _, inl, sup = _support(U, PQ, n, d)
        sc = sup.sum() - LAM * (inl & ~sup).sum()
        if sc > best[0]: best = (sc, (n, d))
    if best[1] is None: return none
    n, d = best[1]; sd, inl, sup = _support(U, PQ, n, d)
    ns, nu = int(sup.sum()), int((inl & ~sup).sum())
    if ns < MIN_SUP or nu > UNS_FR * ns: return none
    cs = np.sign(C @ n + d); other = ~inl
    side = float(np.mean(sd[other] * cs > PT)) if other.any() else 0.0
    g = PQ[sup[PQ[:, 0]]]; gap = float(np.median(z[g[:, 0]] - z[g[:, 1]]))
    v = look - C; cosv = abs(n @ v) / np.linalg.norm(v)
    if side < SIDE or gap < GAP or cosv < COSV: return none
    drop = inl[inv]
    if (~drop).sum() < 20: return none
    return drop
