"""Inside/outside estimate for an OPEN cloud (what a camera saw), by ray visibility on a voxel grid (d5).

A voxel is inside when most rays from it are stopped by the seen surface (points as voxels, grown by `dil` voxels)
or by the floor (the lowest seen point: furniture stands on the floor, which the camera never shows as part of the
object).  Rays are integer directions on the grid, every primitive vector with components in -m..m, each weighted by
the solid angle it stands for; whether anything lies along a ray is found for all voxels at once by doubling
(reach_1 = occ shifted by d, reach_2k = reach_k | reach_k shifted by k*d).
"""
import numpy as np
from math import gcd
from scipy import ndimage
import grids_nb, knn_nb
NB = True   # (fast-shape) ray sums through grids_nb (same numbers)

LO, HI = -0.75, 0.75


def directions(m=2):
    D = []
    r = range(-m, m + 1)
    for a in r:
        for b in r:
            for c in r:
                if (a, b, c) != (0, 0, 0) and gcd(gcd(abs(a), abs(b)), abs(c)) == 1: D.append((a, b, c))
    D = np.array(D)
    u = D / np.linalg.norm(D, axis=1, keepdims=True)
    rng = np.random.default_rng(0); S = rng.normal(size=(20000, 3)); S /= np.linalg.norm(S, axis=1, keepdims=True)
    w = np.bincount(np.argmax(S @ u.T, 1), minlength=len(D)).astype(float); w /= w.sum()
    return D, u, w


def shift(A, s):
    """out[v] = A[v + s], False beyond the grid."""
    out = np.zeros_like(A)
    src, dst = [], []
    for k, n in zip(s, A.shape):
        if k >= 0: src.append(slice(k, n)); dst.append(slice(0, n - k))
        else: src.append(slice(0, n + k)); dst.append(slice(-k, n))
    if all(sl.start is None or sl.stop is None or sl.stop > sl.start for sl in src):
        out[tuple(dst)] = A[tuple(src)]
    return out


def blocked(occ, d):
    """For every voxel v: is any occ[v + k d], k >= 1, set?"""
    R = shift(occ, d); k = 1; n = max(occ.shape)
    while k * max(abs(np.asarray(d))) < n:
        R = R | shift(R, tuple(k * np.asarray(d))); k *= 2
    return R


def grid_of(n):
    h = (HI - LO) / n
    return h, LO + 0.5 * h


def score_grid(points, n=64, dil=1, m=2, floor=True, up=False, extra=None):
    """-> (score, origin, h, occ): score = solid-angle share of the rays from each voxel centre that are stopped.
    extra: optional bool grid of further stopping voxels (virtual walls); they are labelled outside (score 0)."""
    h, o = grid_of(n)
    i = np.clip(np.floor((points - LO) / h).astype(int), 0, n - 1)
    occ = np.zeros((n, n, n), bool); occ[i[:, 0], i[:, 1], i[:, 2]] = True
    if dil: occ = ndimage.binary_dilation(occ, iterations=dil)
    stop = occ.copy()
    if floor:
        jf = int(np.floor((points[:, 1].min() - LO) / h))
        stop[:, :max(jf, 0), :] = True
    if extra is not None: stop |= extra
    D, u, w = directions(m)
    if up:
        keep = D[:, 1] >= 0; w = np.where(D[:, 1] == 0, 0.5, 1.0) * w * keep; w = w / w.sum()
    sc = np.zeros((n, n, n), np.float32)
    if NB: (grids_nb.add_blocked_bits if stop.shape[2] == 64 else grids_nb.add_blocked)(sc, np.ascontiguousarray(stop), np.ascontiguousarray(D, np.int64), np.ascontiguousarray(w, float))
    else:
      for d, wi in zip(D, w):
        if wi == 0: continue
        sc += wi * blocked(stop, tuple(d))
    if floor: sc[:, :max(jf, 0), :] = 0
    if extra is not None: sc[extra] = 0
    return sc, np.full(3, o), h, occ


CORNER_TIE, CORNER_RATIO = 1.05, 0.6   # m3: see corner_pick


def side_dist(Q, lo, hi):
    """Mean distance of the points Q (n, 2), in a rectangle's axes, to the nearest side of the rectangle [lo, hi]."""
    return float(np.mean(np.minimum(np.abs(Q - lo), np.abs(Q - hi)).min(1)))


def corner_pick(areas, dists):
    """(m3) Which candidate rectangle (one per turn) is the footprint's: the smallest by area, unless among those within
    CORNER_TIE of the smallest area one has its sides much closer to the points (mean side distance < CORNER_RATIO x the
    smallest's).  Two seen faces meeting at a corner (an L, the rest of a box unseen) have two equal-area rectangles:
    around the L and along its hypotenuse; the hypotenuse one turned the object's frame and put a virtual wall through
    the middle of the box (cabinets 83379_11, 82647_51, 83678_148, 82271_18).  On 2,234 training objects it changes the
    turn of 11 (6 cabinets)."""
    areas = np.asarray(areas, float); dists = np.asarray(dists, float); i0 = int(np.argmin(areas))
    if not CORNER_RATIO: return i0
    ok = areas <= CORNER_TIE * areas[i0]; i = int(np.argmin(np.where(ok, dists, np.inf)))
    return i if dists[i] < CORNER_RATIO * dists[i0] else i0


def min_area_yaw(P, step=1.0):
    """Minimum-area rectangle around the points seen from above -> (2, 2) rows: its two axes in the (x, z) plane.
    (m3) corner_pick decides between near-equal areas."""
    xz = P[:, [0, 2]]; Us, A, Dd = [], [], []
    for a in np.radians(np.arange(0, 90, step)):
        c, s = np.cos(a), np.sin(a); U = np.array([[c, s], [-s, c]]); Q = xz @ U.T
        Us.append(U); A.append(np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])); Dd.append(side_dist(Q, Q.min(0), Q.max(0)))
    return Us[corner_pick(A, Dd)]


def wall_mask(points, N, n, ratio=0.05, cos=0.5, margin=1.0, band=0.0):
    """Virtual walls behind the sides the camera did not see.  For each of the 4 vertical sides of the minimum-area
    rectangle: share of the points whose outward normal is within 60 deg of that side's outward direction.  A side whose
    share is below `ratio` x the largest side's share gets a wall: the half-space beyond it (+ margin voxels) stops
    rays.  (Furniture stands against room walls; the side facing the room wall is the one the camera never saw.)"""
    h, o = grid_of(n)
    U = min_area_yaw(points)
    ax = o + h * np.arange(n)
    X, Z = np.meshgrid(ax, ax, indexing="ij")
    xz = points[:, [0, 2]]; Nxz = N[:, [0, 2]]
    sides = [sgn * U[k] for k in range(2) for sgn in (1, -1)]
    if band: shares = [float((((Nxz @ d) > cos) & (xz @ d > (xz @ d).max() - band)).mean()) for d in sides]
    else: shares = [float(((Nxz @ d) > cos).mean()) for d in sides]
    m = np.zeros((n, n), bool)
    for d, share in zip(sides, shares):
        if share < ratio * max(shares):
            m |= (X * d[0] + Z * d[1]) > (xz @ d).max() + margin * h
    return np.repeat(m[:, None, :], n, axis=1)


_PCA = {}


def pca_normals(P, k=12):
    """(fast-shape: the last result is kept; sightline asks for the same points' normals with the same code.)"""
    P = np.asarray(P); key = (P.dtype.str, P.shape, k, P.tobytes())
    if key not in _PCA: _PCA.clear(); _PCA[key] = _pca_normals(P, k)
    return _PCA[key].copy()


def _pca_normals(P, k=12):
    from scipy.spatial import cKDTree
    _, nb = cKDTree(P).query(P, k=k); Q = P[nb] - P[nb].mean(1, keepdims=True)
    _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q)); return v[:, :, 0]


def top_map(points, r=0.03, cell=0.01):
    """-> function x -> the highest input point within about r of x seen from above (-inf where there is none):
    a height map on `cell` columns, grown by a disk of r / cell columns (grey dilation)."""
    lo = points[:, [0, 2]].min(0) - r - cell; ij = np.floor((points[:, [0, 2]] - lo) / cell).astype(int)
    shp = ij.max(0) + int(np.ceil(r / cell)) + 2
    T = np.full(shp, -np.inf); np.maximum.at(T, (ij[:, 0], ij[:, 1]), points[:, 1])
    k = int(round(r / cell)); a = np.arange(-k, k + 1); disk = (a[:, None] ** 2 + a[None, :] ** 2) <= k * k
    T = ndimage.maximum_filter(T, footprint=disk, mode="constant", cval=-np.inf)

    def top(x):
        c = np.floor((np.asarray(x, float)[:, [0, 2]] - lo) / cell).astype(int)
        ok = np.all((c >= 0) & (c < shp), 1); out = np.full(len(c), -np.inf)
        out[ok] = T[c[ok, 0], c[ok, 1]]
        return out
    return top


def horizontal_score(stop, trust=None):
    """Solid-angle share of the HORIZONTAL rays (the 16 grid directions (a, 0, b), |a|, |b| <= 2) from each voxel that
    are stopped by `stop`, each direction weighted by the azimuth it stands for (d6)."""
    D = [(a, 0, b) for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0) and gcd(abs(a), abs(b)) == 1]
    ang = np.array([np.arctan2(b, a) for a, _, b in D]); k = np.argsort(ang); ang = ang[k]; D = [D[i] for i in k]
    w = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]])); w = (w + np.roll(w, 1)) / 2; w = w / w.sum()
    sc = np.zeros(stop.shape, np.float32)
    if NB and trust is None:
        (grids_nb.add_blocked_bits if stop.shape[2] == 64 else grids_nb.add_blocked)(sc, np.ascontiguousarray(stop), np.array(D, np.int64), np.asarray(w, float)); return sc
    for d, wi in zip(D, w):
        b = blocked(stop, d)
        if trust is None: sc += wi * b
        else: sc += wi * (1 - (~b) * trust(np.array([d[0], d[2]], float) / np.hypot(d[0], d[2])))
    return sc


def seen_escape(stop, N, ratio=0.5, cos=0.5):
    """(d5) Per voxel: share of the horizontal rays toward WELL-SEEN azimuths (many points' outward normals face them:
    >= ratio x the most-faced azimuth's share) that escape `stop`.  The camera stood on those sides, so space it could
    see through from there (between the legs of a stool seen from one side) is not inside, even when walls close the
    unseen sides."""
    D = [(a, 0, b) for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0) and gcd(abs(a), abs(b)) == 1]
    Nxz = N[:, [0, 2]]
    share = np.array([float(((Nxz @ (np.array([a, b], float) / np.hypot(a, b))) > cos).mean()) for a, _, b in D])
    use = share >= ratio * share.max()
    esc = np.zeros(stop.shape, np.float32)
    for d, u in zip(D, use):
        if u: esc += ~blocked(stop, d)
    return esc / max(use.sum(), 1)


_LIN = {}


def linearity(P, k=48):
    """(d1) per point: (l1 - l2) / l1 of the PCA eigenvalues of its k nearest points: ~1 on a thin bar, small on a panel.
    (fast-shape: the last result is kept; decompose and the labeller ask for the same points.)"""
    P = np.asarray(P, float); key = (P.shape, k, P.tobytes())
    if key not in _LIN: _LIN.clear(); _LIN[key] = _linearity(P, k)
    return _LIN[key].copy()


def _linearity(P, k=48):
    from scipy.spatial import cKDTree
    _, nb = cKDTree(P).query(P, k=min(k, len(P))); Q = P[nb] - P[nb].mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", Q, Q))[:, ::-1]
    return (ev[:, 0] - ev[:, 1]) / np.maximum(ev[:, 0], 1e-12)


def voxels(P, n, o, h, dil=1):
    """(d1) the points as voxels of the labeller's grid (as score_grid does), grown by dil."""
    occ = np.zeros((n, n, n), bool)
    if len(P):
        i = np.clip(np.floor((P - (np.asarray(o) - h / 2)) / h).astype(int), 0, n - 1); occ[i[:, 0], i[:, 1], i[:, 2]] = True
    return ndimage.binary_dilation(occ, iterations=dil) if dil else occ


def labeller(points, thr=0.8, n=64, near=0.02, front=0.0, knn=4, walls=0.05, top_r=0.03, horiz=0.6, smooth=0, trust=0, wband=0.0, bars=0.0, bar_k=48, seen_gate=0.0, seen_ratio=0.5, **kw):
    """label(x) -> bool.  Farther than `near` from every input point: stopped share of rays >= thr.  Closer: the side of
    the oriented tangent planes of the knn nearest points (inverse-distance weighted signed offset < front), normals
    oriented towards the less stopped side.  walls: ratio of wall_mask (0 = no walls); the normals are oriented on the
    score without walls, then the score is recomputed with them.  top_r: nothing is inside above the highest input
    point within top_r of it seen from above, nor where no input point lies within top_r seen from above (the camera
    sees furniture from above, so the top is seen; label IoU dev 400: +0.009, lamps/plants/pillows/cabinets most).
    horiz (d6): farther than `near`, inside also needs >= horiz of the horizontal rays stopped (points and walls; the
    floor plays no part), which empties the space under table tops and seats that the floor and the slab otherwise
    close (label IoU on the 312 dev objects that keep this labeller: 0.513 -> 0.523; table +0.04, chair +0.013).
    bars (d1): points on thin bars (legs, stretchers, the arms of a star base, poles: PCA linearity of their bar_k
    nearest points >= bars) do not stop the horizontal rays of the gate, so space surrounded only by bars (between the
    legs and stretcher rings of stools and chairs, over star bases, under table aprons' legs) is not closed by them.
    smooth: the tangent-plane offset is measured from each point projected onto the plane through the centroid of its
    `smooth` nearest points (averages out the camera's depth noise; label IoU dev 200: +0.004 +- 0.0006, but the whole program
    gained only +0.0009 +- 0.0010 on dev, so it is off by default).
    label.grid = (inside bool grid, origin, h)."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, float)
    sc, o, h, occ = score_grid(points, n=n, **kw)
    look = lambda X: ndimage.map_coordinates(sc, ((np.asarray(X, float) - o) / h).T, order=1, mode="constant", cval=0.0)
    if NB: look = lambda X: grids_nb.map_linear(sc, np.ascontiguousarray(X, float), np.asarray(o, float), float(h))   # (fast-shape) same numbers
    N = pca_normals(points)
    N = np.where((look(points + 2 * h * N) > look(points - 2 * h * N))[:, None], -N, N)
    W = wall_mask(points, N, n, ratio=walls, band=wband) if walls else None
    if walls:
        sc, o, h, occ = score_grid(points, n=n, extra=W, **kw)
    if horiz:
        tr = None
        if trust:                                   # an escape toward a side few points face is weak evidence of free space
            Nxz = N[:, [0, 2]]; seen = lambda d: float(((Nxz @ d) > 0.5).mean())
            az = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
            smax = max(seen(d) for d in az)
            tr = lambda d: min(1.0, seen(d) / (trust * smax + 1e-9))
        occ_h = occ if not bars else voxels(points[linearity(points, bar_k) < bars], n, o, h)
        hs = horizontal_score(occ_h if W is None else occ_h | W, tr)
        lookh = lambda X: ndimage.map_coordinates(hs, ((np.asarray(X, float) - o) / h).T, order=1, mode="constant", cval=0.0)
        if NB: lookh = lambda X: grids_nb.map_linear(hs, np.ascontiguousarray(X, float), np.asarray(o, float), float(h))
        if seen_gate:
            es = seen_escape(occ_h if W is None else occ_h | W, N, seen_ratio)
            looks = lambda X: ndimage.map_coordinates(es, ((np.asarray(X, float) - o) / h).T, order=1, mode="constant", cval=0.0)
    tree = cKDTree(points)
    gtree = knn_nb.Tree(points) if NB else None
    Q = points
    if smooth:                                      # tangent-plane anchors: each point projected onto the plane of its smooth neighbours
        _, nb = tree.query(points, k=smooth); c = points[nb].mean(1)
        Q = points - np.einsum("ni,ni->n", points - c, N)[:, None] * N

    memo = {}                                       # (fast-shape) look, lookh, near test of the last array asked (margin asks again)

    def parts_of(x):
        if memo.get("x") is not x:
            memo.clear(); memo["x"] = x; memo["look"] = look(x); memo["lookh"] = lookh(x) if horiz else None
            memo["near"] = (gtree.within(x, near) if NB else tree.query(x, k=1, distance_upper_bound=near)[0] < near) if near > 0 else None
        return memo["look"], memo["lookh"], memo["near"]

    def label(x):
        x = np.asarray(x, float)
        if NB:
            lk, lh, nr = parts_of(x); out = lk >= thr
            if horiz: out &= lh >= horiz
        else:
            out = look(x) >= thr
            if horiz: out &= lookh(x) >= horiz
        if horiz and seen_gate: out &= looks(x) < seen_gate
        if near > 0:                                # (d2: knn query only for the points within `near`; same result, faster)
            m = parts_of(x)[2].copy() if NB else tree.query(x, k=1, distance_upper_bound=near)[0] < near
            d, j = tree.query(x[m], k=knn)
            s = np.einsum("mki,mki->mk", x[m][:, None] - Q[j], N[j]); wgt = 1 / (d + 1e-3)
            out[m] = (s * wgt).sum(1) / wgt.sum(1) < front
        if top_r: out &= x[:, 1] <= top(x)
        return out
    if top_r: top = top_map(points, top_r)
    g = np.stack(np.meshgrid(*[o[0] + h * np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    label.grid = (label(g).reshape(n, n, n), o, h)
    label.score = sc

    def margin(x):                                  # (d1) how far the far-field decision is from its thresholds; inf where
        x = np.asarray(x, float)                    # the near band or the top cut decides
        if NB:
            lk, lh, nr = parts_of(x); mg = lk - thr
            if horiz: mg = np.minimum(mg, lh - horiz)
            if near > 0: mg[nr] = np.inf
        else:
            mg = look(x) - thr
            if horiz: mg = np.minimum(mg, lookh(x) - horiz)
            if near > 0: mg[tree.query(x, k=1, distance_upper_bound=near)[0] < near] = np.inf
        if top_r: mg[x[:, 1] > top(x)] = np.inf
        return mg
    label.margin = margin
    return label
