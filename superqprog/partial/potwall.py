"""Hollow round containers (vases, plant pots, bins) as thin ring walls (e3).

In the complete meshes a vase or a pot is a closed thin wall around a vertical axis with an empty inside (training
objects: in the core of the bounding box the true inside share is median 0 for vases and plants).  The labellers fill
it solid.  Here the wall is found in the seen points and built from parts bent into almost full circles (as e2's
rings.py does for lamp shades), one per height band, plus a bottom disc.

find_pot(P) -> (parts, info) or ([], info):
  1. axis: circles (RANSAC) fitted to thin height slabs in the lower part of the object; the axis is the median of the
     good slabs' centres, then refined by Gauss-Newton on all wall points (radius free per height bin).
  2. profile: per height bin the wall radius (median distance of the bin's points from the axis), the share of the bin's
     points on it, the arc they cover.  The wall runs from the lowest bin up while bins are wall-like.
  3. gate: the wall covers enough of the height, its points are on it, the seen arc is wide, and no seen surface closes
     its top (seen points near the axis at the top of the wall: a pouf, a stool, a solid drum).
  4. parts: up to MAX_BANDS ring parts (bands of nearly equal radius; outer surface on the seen points), a bottom disc
     (up to the highest seen surface inside the wall, e.g. the soil, when there is one).
"""
import numpy as np
from primitive import Primitive
import pcg_nb
NB = True   # (fast-shape) _ransac in numba with numpy's PCG64 draws (same results)

SLAB_TOP = 0.95       # slabs for the axis between 8% and this share of the height
MODE_AXIS = True      # axis from the largest group of agreeing slab circles
NBIN = 12             # height bins over the object's height
SLAB = 0.04           # half-height of the slabs used to find the axis (share of the height)
TOL = 0.012           # inlier distance to the wall (program units)
REL_TOL = 0.08        # ... or this share of the radius, whichever is larger
MIN_SHARE = 0.6       # share of a bin's points on the wall
MIN_ARC = 0.8         # the seen arc of a wall bin, in units of pi
MIN_COV = 0.3         # share of 36 angular sectors around the axis that hold wall points (legs on a circle: few)
MAX_SOIL = 0.4        # no pot when a seen surface inside the wall lies above this share of the height
BRIDGE = True         # the wall may run across one bin that is not wall-like (a shoulder) when the next one is
MIN_MED_COV = 0.45    # gate on the whole wall: median sector coverage of its bins ...
MIN_MED_SHARE = 0.7   # ... and median share of the bins' points on the wall
MIN_MED_ARC = 1.2     # ... and median seen arc (units of pi): legs on a circle and walls seen from one side are left alone
FLOOR_MED_ARC = 0.9   # m3: a wall standing on the floor may be seen over a smaller arc (vases seen from one side); raised walls keep MIN_MED_ARC (a tub chair on legs passed at 1.0)
RAISED = True         # also a wall that does not reach the floor but runs up to the top (a pot on legs)
MIN_EXTENT_RAISED = 0.4
MIN_EXTENT = 0.6      # the wall must cover this share of the object's height, from the bottom
MAX_Q90 = 0.12        # 90% quantile of |residual| / radius
CAP_R = 0.5           # top closed: seen points within CAP_R x radius of the axis near the top of the wall ...
CAP_SHARE = 0.15      # ... make up this share of the points there
R_MIN, R_MAX = 0.03, 0.5
BAND_DR = 0.012       # largest change of the radius within one band
MAX_BANDS = 5
HALF_T_MIN = 0.006    # smallest half-thickness of a wall
HT_MUL = 1.5          # half-thickness = HT_MUL x the 90% quantile of the wall points' |residual| (>= HALF_T_MIN)
INWARD = 0.0          # the wall's midline lies INWARD x half-thickness inside the median radius of the seen points
BOTTOM_T = 0.02       # thickness of the bottom disc
CONES = True          # m3: wall as <= CONE_SEGS cone segments through the bins' radii instead of stacked bands
CONE_SEGS, CONE_TOL = 3, 0.012
ARC = 0.995           # share of the full circle a ring part spans (a closed loop is not allowed)


def _circle3(p):
    (ax, ay), (bx, by), (cx, cy) = p
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12: return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d; uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    c = np.array([ux, uy]); return c, float(np.linalg.norm(p[0] - c))


def _ransac(Q, rng, n_try=150):
    best, bi = 0, None
    if len(Q) < 12: return None
    if NB:                                          # (fast-shape) the same draws and circles in numba (pcg_nb)
        st = pcg_nb.get(rng); f, cx, cy, r, best = pcg_nb.ransac(np.ascontiguousarray(Q, float), st, n_try, R_MIN, R_MAX, TOL, REL_TOL, 1); pcg_nb.put(rng, st)
        return (np.array([cx, cy]), float(r), best / len(Q)) if f else None
    for _ in range(n_try):
        cr = _circle3(Q[rng.choice(len(Q), 3, replace=False)])
        if cr is None or not (R_MIN < cr[1] < R_MAX): continue
        tol = max(TOL, REL_TOL * cr[1])
        k = int((np.abs(np.linalg.norm(Q - cr[0], axis=1) - cr[1]) < tol).sum())
        if k > best: best, bi = k, cr
    return None if bi is None else (bi[0], bi[1], best / len(Q))


def _arc(Q, c):
    if len(Q) < 2: return 0.0
    ang = np.sort(np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]))
    return (2 * np.pi - np.max(np.diff(np.r_[ang, ang[0] + 2 * np.pi]))) / np.pi


def _cov(Q, c, n=36):
    if len(Q) == 0: return 0.0
    a = np.floor((np.arctan2(Q[:, 1] - c[1], Q[:, 0] - c[0]) + np.pi) / (2 * np.pi) * n).astype(int) % n
    return len(np.unique(a)) / n


def _profile(P, c, edges):
    """per bin: radius (median distance), share on the wall, arc of the wall points, q90 of |residual|, count."""
    d = np.linalg.norm(P[:, [0, 2]] - c, axis=1); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (P[:, 1] >= a) & (P[:, 1] < b)
        if m.sum() < 8: out.append(None); continue
        r = float(np.median(d[m])); tol = max(TOL, REL_TOL * r); on = np.abs(d[m] - r) < tol
        out.append(dict(r=r, share=float(on.mean()), arc=_arc(P[m][on][:, [0, 2]], c), cov=_cov(P[m][on][:, [0, 2]], c), q90=float(np.quantile(np.abs(d[m][on] - r), 0.9)) if on.any() else 1.0,
                        n=int(m.sum()), idx=np.nonzero(m)[0][on]))
    return out


def _refine_axis(P, c, edges, prof, iters=8):
    """Gauss-Newton on the axis centre (x, z) and one radius per wall bin."""
    bins = [i for i, b in enumerate(prof) if b is not None and b["share"] >= MIN_SHARE]
    if not bins: return c
    idx = np.concatenate([prof[i]["idx"] for i in bins]); bi = np.concatenate([np.full(len(prof[i]["idx"]), j) for j, i in enumerate(bins)])
    Q = P[idx][:, [0, 2]]; th = np.r_[c, [prof[i]["r"] for i in bins]]
    for _ in range(iters):
        D = Q - th[:2]; dd = np.maximum(np.linalg.norm(D, axis=1), 1e-9); res = dd - th[2 + bi]
        J = np.zeros((len(Q), len(th))); J[:, 0] = -D[:, 0] / dd; J[:, 1] = -D[:, 1] / dd; J[np.arange(len(Q)), 2 + bi] = -1
        w = 1.0 / np.maximum(1.0, np.abs(res) / TOL)                       # Huber-like
        step = np.linalg.lstsq(J * w[:, None], -res * w, rcond=None)[0]; th = th + step
        if np.abs(step).max() < 1e-7: break
    return th[:2]


def ring_part(c, r, ylo, yhi, half_t, note="e3 pot wall"):
    """A box-like slab bent about its z axis into an almost full circle of radius r (wall midline) around the vertical
    axis through c = (x, z), spanning heights ylo .. yhi (e2's rings.ring_part)."""
    x = np.array([1.0, 0.0, 0.0]); yv = np.array([0.0, 1.0, 0.0]); z = np.cross(x, yv)
    R = np.stack([x, yv, z], 1); t = np.array([c[0], 0.5 * (ylo + yhi), c[1]]) - r * x
    return Primitive(size=np.array([half_t, 0.5 * (yhi - ylo), ARC * np.pi * r]), shape=np.array([0.1, 0.1]), R=R, t=t,
                     bend=np.array([1.0 / r, 0.0, 0.0, 0.0, 0.0, 0.0]), note=note)


def disc_part(c, r, ylo, yhi, note="e3 pot bottom"):
    R = np.stack([np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0])], 1)   # local z vertical
    return Primitive(size=np.array([r, r, 0.5 * (yhi - ylo)]), shape=np.array([0.1, 1.0]), R=R, t=np.array([c[0], 0.5 * (ylo + yhi), c[1]]), note=note)


def _simplify(y, r, tol, kmax):
    """Douglas-Peucker on the profile points (y, r): indices of the kept vertices (first and last always), at most kmax
    segments: split at the point farthest from the chord while it is farther than tol."""
    keep = [0, len(y) - 1]
    while len(keep) - 1 < kmax:
        best = None
        for a, b in zip(keep[:-1], keep[1:]):
            if b - a < 2: continue
            t = (y[a + 1:b] - y[a]) / max(y[b] - y[a], 1e-12); d = np.abs(r[a + 1:b] - (r[a] + t * (r[b] - r[a])))
            i = int(np.argmax(d))
            if d[i] > tol and (best is None or d[i] > best[0]): best = (d[i], a + 1 + i)
        if best is None: break
        keep = sorted(keep + [best[1]])
    return keep


def cone_wall(c, W, be):
    """(m3) The wall bins W (radius r, residual q90 per bin, bin edges be) as at most CONE_SEGS cone segments through the
    bins' (mid height, radius), ends at the wall's bottom and top; each segment one bent slab (rings.cone_part), split
    where the contract's bend limit needs it.  None when a piece would break the contract (caller keeps the bands)."""
    from rings import cone_part
    ym = 0.5 * (be[:-1] + be[1:]); rs = np.array([b["r"] for b in W]); q = np.array([b["q90"] for b in W])
    ht = max(HALF_T_MIN, HT_MUL * float(np.median(q)))                  # one thickness for the whole wall
    rs = rs.copy()
    for i in range(1, len(rs) - 1):                                     # a single bin off both neighbours the same way (a bridged
        dl, dr = rs[i] - rs[i - 1], rs[i] - rs[i + 1]                   # shoulder bin, soil or a handle): not a vertex of the outline
        if dl * dr > 0 and min(abs(dl), abs(dr)) > 2 * CONE_TOL: rs[i] = 0.5 * (rs[i - 1] + rs[i + 1])
    if len(rs) >= 3 and rs[0] - rs[1] > 2 * CONE_TOL: rs[0] = rs[1]    # a wider bottom bin: floor-edge or foot points, not the wall
    ym = np.concatenate([[be[0]], ym, [be[-1]]]); rs = np.concatenate([[rs[0]], rs, [rs[-1]]]); q = np.concatenate([[q[0]], q, [q[-1]]])   # ends: the end bins' radii held to the wall's bottom and top
    keep = _simplify(ym, rs, CONE_TOL, CONE_SEGS); out = []
    for a, b in zip(keep[:-1], keep[1:]):
        A = np.array([rs[a], ym[a]]); B = np.array([rs[b], ym[b]]); L = float(np.linalg.norm(B - A))
        rmin = min(rs[a], rs[b])
        if rmin < ht * 1.01 or rmin < R_MIN: return None
        ns = max(1, int(np.ceil(0.5 * L / (0.95 * rmin))))
        for k in range(ns):
            out.append(cone_part(c, A + (B - A) * k / ns, A + (B - A) * (k + 1) / ns, ht, note="e3 pot wall (m3 cone)"))
    return out


def find_pot(P, seed=0):
    P = np.asarray(P, float); y0, y1 = P[:, 1].min(), P[:, 1].max(); H = y1 - y0
    info = dict(ok=False)
    if H < 0.05 or len(P) < 100: return [], info
    rng = np.random.default_rng(seed)
    fits = []
    for fr in np.arange(0.08, SLAB_TOP, 0.08):
        m = np.abs(P[:, 1] - (y0 + fr * H)) < SLAB * H
        f = _ransac(P[m][:, [0, 2]], rng)
        if f is not None and f[2] >= MIN_SHARE: fits.append(f)
    info["nslab"] = len(fits)
    if len(fits) < 2: return [], info
    C = np.array([f[0] for f in fits]); rr = np.array([f[1] for f in fits])
    if MODE_AXIS:                                   # the largest group of slabs that agree on the axis (legs below a pot disagree)
        near = np.linalg.norm(C[:, None] - C[None], axis=2) < 0.1 * np.maximum(rr[:, None], rr[None])
        grp = near[int(np.argmax(near.sum(1)))]
        if grp.sum() < 2: return [], info
        C = C[grp]; fits = [f for f, g in zip(fits, grp) if g]
    c = np.median(C, 0)
    info["cstd"] = float(np.median(np.linalg.norm(C - c, axis=1)) / max(np.median([f[1] for f in fits]), 1e-6))
    edges = y0 + H * np.linspace(0, 1, NBIN + 1); edges[-1] += 1e-9
    prof = _profile(P, c, edges); c = _refine_axis(P, c, edges, prof); prof = _profile(P, c, edges)
    good = [b is not None and b["share"] >= MIN_SHARE and b["arc"] >= MIN_ARC and b["cov"] >= MIN_COV and b["q90"] <= MAX_Q90 * b["r"] and R_MIN < b["r"] < R_MAX for b in prof]
    # the wall: from the lowest bin (allow the first bin to fail: a foot or the floor edge) up while bins are wall-like;
    # RAISED: else the highest run that reaches the top bin (a pot on legs or a stand)
    start = 0 if good[0] else (1 if good[1] else None)
    raised = False
    if start is None and RAISED and (good[NBIN - 1] or good[NBIN - 2]):
        start = NBIN - 1 if good[NBIN - 1] else NBIN - 2
        while start - 1 >= 0 and good[start - 1]: start -= 1
        raised = True
    if start is None: return [], info
    end = start
    while True:
        if end + 1 < NBIN and good[end + 1]: end += 1
        elif BRIDGE and end + 2 < NBIN and good[end + 2] and prof[end + 1] is not None:     # one bin that is not a wall (a vase's
            b = prof[end + 1]; d = np.linalg.norm(P[(P[:, 1] >= edges[end + 1]) & (P[:, 1] < edges[end + 2])][:, [0, 2]] - c, axis=1)
            lo_, hi_ = np.quantile(d, [0.1, 0.9]); b["r"] = float(0.5 * (lo_ + hi_)); b["q90"] = float(0.5 * (hi_ - lo_))   # shoulder): its radial span
            end += 2
        else: break
    info.update(start=start, end=end, extent=(end - start + 1) / NBIN, raised=raised)
    if info["extent"] < (MIN_EXTENT_RAISED if raised else MIN_EXTENT): return [], info
    W = [prof[i] for i in range(start, end + 1)]
    ylo, yhi = edges[start] if start == 0 else edges[start], edges[end + 1]
    if start <= 1: ylo = y0                                             # down to the floor
    yhi = min(yhi, y1)
    # closed top: seen points near the axis close to the top of the wall
    dd = np.linalg.norm(P[:, [0, 2]] - c, axis=1); rt = W[-1]["r"]
    top = np.abs(P[:, 1] - yhi) < 0.08 * H
    info["cap"] = float((top & (dd < CAP_R * rt)).sum() / max(top.sum(), 1))
    info["cov"] = float(np.median([b["cov"] for b in W])); info["arc"] = float(np.median([b["arc"] for b in W])); info["share"] = float(np.median([b["share"] for b in W]))
    info["r"] = float(max(b["r"] for b in W)); info["c"] = c; info["ylo"] = float(ylo); info["yhi"] = float(yhi); info["H"] = float(H)
    if info["cap"] >= CAP_SHARE or info["cov"] < MIN_MED_COV or info["arc"] < (MIN_MED_ARC if raised else FLOOR_MED_ARC) or info["share"] < MIN_MED_SHARE: return [], info
    # inner surface (soil): highest dense group of seen points well inside the wall
    inner = (dd < 0.6 * np.interp(P[:, 1], 0.5 * (edges[start:end + 1] + edges[start + 1:end + 2]), [b["r"] for b in W])) & (P[:, 1] > ylo) & (P[:, 1] < yhi)
    soil = float(np.quantile(P[inner, 1], 0.9)) if inner.sum() >= 20 else None
    info["soil"] = -1.0 if soil is None else (soil - ylo) / max(yhi - ylo, 1e-9)    # share of the wall's height
    if info["soil"] >= MAX_SOIL: return [], info                       # a high surface inside the wall: a tub chair's seat, a filled planter
    # bands of nearly equal radius
    rs = np.array([b["r"] for b in W]); q = np.array([b["q90"] for b in W]); bounds = [0]
    for i in range(1, len(W)):
        seg = rs[bounds[-1]:i + 1]
        if seg.max() - seg.min() > BAND_DR: bounds.append(i)
    while len(bounds) > MAX_BANDS:                                      # merge the two most similar neighbours
        mids = [rs[bounds[j]:bounds[j + 1] if j + 1 < len(bounds) else len(W)].mean() for j in range(len(bounds))]
        j = int(np.argmin(np.abs(np.diff(mids)))) + 1; bounds.pop(j)
    bounds.append(len(W)); parts = []
    be = edges[start:end + 2].copy(); be[0] = ylo; be[-1] = yhi
    if CONES:                                                           # m3: the wall as a few straight cone segments (smooth outline)
        cp = cone_wall(c, W, be)
        if cp is not None: bounds = None; parts = cp
    for a, b in (zip(bounds[:-1], bounds[1:]) if bounds is not None else []):
        seg = rs[a:b]; ht = max(HALF_T_MIN, HT_MUL * float(np.median(q[a:b]))) + 0.5 * (seg.max() - seg.min())
        ro = 0.5 * (seg.max() + seg.min()); rm = ro - INWARD * ht
        yl, yh = be[a], be[b]
        if rm < ht * 1.01 or rm < R_MIN: return [], info                  # the contract: bend radius >= own half-sizes
        ns = int(np.ceil(0.5 * (yh - yl) / (0.98 * rm)))                  # ... and >= own half-height: split tall bands
        for k in range(ns): parts.append(ring_part(c, rm, yl + (yh - yl) * k / ns, yl + (yh - yl) * (k + 1) / ns, ht))
    rb = rs[0] if bounds is not None or len(rs) < 2 else float(min(rs[0], rs[1]))   # m3: with cone walls the disc matches the outline's foot
    top_b = ylo + BOTTOM_T if soil is None else max(soil, ylo + BOTTOM_T)
    parts.append(disc_part(c, rb, ylo, top_b))
    info["ok"] = True; info["nparts"] = len(parts)
    return parts, info


class Zone:
    """The space the pot's parts stand for: within the wall's outer radius + pad of its axis, between its bottom and
    top (each grown by pad).  zone(X) -> bool."""
    def __init__(self, info, pad=0.03):
        self.c = np.asarray(info["c"], float); self.rmax = info["r"] + pad; self.ylo = info["ylo"] - pad; self.yhi = info["yhi"] + pad

    def __call__(self, X):
        X = np.asarray(X, float)
        return (np.linalg.norm(X[:, [0, 2]] - self.c, axis=1) < self.rmax) & (X[:, 1] > self.ylo) & (X[:, 1] < self.yhi)


class Without:
    """label outside the pot's zone, nothing inside it (the pot's parts stand for it); .grid like the labellers."""
    def __init__(self, label, zone):
        self.label, self.zone = label, zone
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (ins & ~zone(g).reshape(ins.shape), o, h)

    def __call__(self, X):
        return self.label(X) & ~self.zone(X)
