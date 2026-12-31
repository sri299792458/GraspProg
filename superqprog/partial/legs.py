"""(m4, swarm12) Legs and posts as whole straight rods.

Why: the label-volume fit (greedy boxes + refine) covers thin members badly: legs come out as short stubs, float above
the floor, stop below the seat, are missing, or become small tilted fragments; the trained network draws each leg as one
straight rod from the floor to the seat.  Here thin straight runs of seen points are found directly:

1. bar points: PCA of the K nearest points is a line ((l1 - l2) / l1 >= LIN) whose direction is within TILT of the
   vertical (legs, posts, poles; splayed legs included).
2. bar points are linked when closer than LINK and their directions agree (|d.d'| >= DIR_AGREE); each linked group with
   >= MIN_PTS points is one candidate run.  Its axis is the PCA line of its points; it is kept when it is long
   (>= MIN_LEN of the object's height) and thin (length >= SLENDER x width).
3. the rod is extended along its axis: down to the floor (lowest seen point) when its foot is within FOOT of the
   height above it (things stand on the floor), and up into the part above when one is met within REACH of the height.
4. existing parts that mostly lie inside the rods' tubes (stubs and fragments of the same legs) are dropped.

All rules are about thin straight runs of points; nothing about kinds of furniture."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from primitive import Primitive, implicit

K = 24
LIN = 0.7
TILT_MIN_PTS, TILT_TRUST = 18, 15.0   # a near-vertical run of fewer points tilted more than this is dropped (81286_144)
PLUMB_DEG, PLUMB_TOL = 0.0, 0.02     # a near-vertical run is stood exactly vertical when that fits about as well
TILT = 40.0          # degrees from the vertical
LINK = 0.04
DIR_AGREE = 0.85
MIN_PTS = 15
MIN_LEN = 0.12       # of the height
SLENDER = 4.0
SPLIT_SHARE = 0.2
BUNDLE_LINES, BUNDLE_SHARE = 5, 0.08   # a group wider than two rods (narrow spread > 2 R_MAX) is split into up to 5 lines
FLAT_RATIO, SPLIT_TOL = 2.5, 0.012   # a run 2.5x wider one way than the other across its axis is split into two lines (RANSAC, tol)
ANY_DIR = True       # also thin runs in other directions (stretchers, rails, frame bars, splayed legs)
MIN_PTS_BAR, MIN_LEN_BAR, REACH_BAR = 20, 0.15, 0.15   # for those: points, length (of the height), reach of each end (of the largest extent)
MIN_PTS_FOOT, MIN_LEN_FOOT, SLENDER_FOOT, FOOT_SHORT = 10, 0.06, 2.5, 0.03   # short runs that stand on the floor (feet)
FOOT = 0.15          # of the height: a foot this close above the floor is extended to it
REACH = 0.4          # of the height: extended upward at most this far to meet a part
R_MIN, R_MAX = 0.006, 0.035
BURIED = 0.7         # a rod whose axis lies this much inside the other parts is not added (edges of solid parts)
SHAPE = (0.2, 1.0)   # flat ends, round cross-section
COVER = 0.7          # a part with >= this share of its seen points on a run's axis (within 2 r + ON_R) is dropped
ON_R = 0.02


def _pca(P):
    _, nb = cKDTree(P).query(P, k=min(K, len(P)))
    Q = P[nb] - P[nb].mean(1, keepdims=True)
    ev, evec = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    lin = (ev[:, 2] - ev[:, 1]) / np.maximum(ev[:, 2], 1e-12)
    return lin, evec[:, :, 2]


def _axis(Q, mu, d):
    """(m4) The run's axis: the PCA direction d, or exactly vertical when it is within PLUMB_DEG of the vertical and a
    vertical line through the points' centre fits them about as well (short runs give noisy PCA tilts: 81286_144)."""
    d = d / np.linalg.norm(d)
    if abs(d[1]) < np.cos(np.radians(PLUMB_DEG)): return d
    def res(a):
        V = Q - mu; return float(np.quantile(np.linalg.norm(V - np.outer(V @ a, a), axis=1), 0.9))
    up = np.array([0.0, 1.0, 0.0])
    ru = res(up)
    return up if ru <= res(d) + PLUMB_TOL else d


def _frame(z):
    z = z / np.linalg.norm(z)
    if z[1] < 0: z = -z
    x = np.cross([0.0, 0.0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.stack([x, y, z], 1)          # columns: local x, y, z in the object frame


def find_runs(P):
    """-> list of dict(c, R, lo, hi, r, idx, vert): straight thin runs of seen points (PCA runs, plus vertical posts
    found as stacks of small slice blobs that lie away from every PCA run)."""
    runs = _pca_runs(P)
    if COLUMNS and len(P) >= 50:
        cols = columns(P)
        if cols: runs = _merge(P, runs + cols, float(np.ptp(P[:, 1])))   # a post and the PCA pieces on the same line are one run
    return runs


def _pca_runs(P):
    """Straight thin runs of seen points from the PCA of their neighbourhoods."""
    if len(P) < 50: return []
    lin, d = _pca(P)
    cos_t = np.cos(np.radians(TILT))
    bar = np.where((lin >= LIN) & ((np.abs(d[:, 1]) >= cos_t) | ANY_DIR))[0]
    if len(bar) < MIN_PTS: return []
    B = P[bar]; D = d[bar]
    pr = cKDTree(B).query_pairs(LINK, output_type="ndarray")
    if len(pr) == 0: return []
    ok = np.abs(np.einsum("ij,ij->i", D[pr[:, 0]], D[pr[:, 1]])) >= DIR_AGREE
    pr = pr[ok]
    G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(B), len(B)))
    nc, lab = connected_components(G, directed=False)
    H = P[:, 1].max() - P[:, 1].min()
    runs = []
    groups = []
    for c in range(nc):
        m = lab == c
        idx = np.where(m)[0]
        if m.sum() >= 2 * MIN_PTS and _flat(B[m]):                      # two bars side by side (crossing A-frame legs): split
            sp = _split_lines(B[m])
            if len(sp) == 2 and min(len(g) for g in sp) >= SPLIT_SHARE * len(idx) and not any(_flat(B[idx[g]]) for g in sp):
                groups += [idx[g] for g in sp]; continue
        elif m.sum() >= 3 * MIN_PTS and _cross(B[m])[1] > 2 * R_MAX:      # a bundle of bars meeting at one end (tripod legs): split
            sp = [g for g in _split_lines(B[m], n_lines=BUNDLE_LINES) if len(g) >= BUNDLE_SHARE * len(idx) and not _flat(B[idx[g]])]
            if len(sp) >= 2: groups += [idx[g] for g in sp]; continue
        groups.append(idx)
    for g in groups:
        m = np.zeros(len(B), bool); m[g] = True
        if m.sum() < MIN_PTS_FOOT: continue
        if m.sum() < MIN_PTS and B[m][:, 1].min() - P[:, 1].min() > FOOT_SHORT * H: continue
        Q = B[m]; mu = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - mu, full_matrices=False)
        R = _frame(_axis(Q, mu, vt[0])); R0 = _frame(vt[0])
        vert = R[1, 2] >= cos_t
        if not vert and (not ANY_DIR or m.sum() < MIN_PTS_BAR): continue
        if vert and m.sum() < TILT_MIN_PTS and R[1, 2] < np.cos(np.radians(TILT_TRUST)): continue   # few points: their tilt is not trusted
        L = (Q - mu) @ R; L0 = (Q - mu) @ R0                               # thickness across the PCA axis (a snapped axis adds the drift)
        lo, hi = np.quantile(L[:, 2], [0.01, 0.99])
        w = max(np.quantile(L0[:, 0], 0.9) - np.quantile(L0[:, 0], 0.1), np.quantile(L0[:, 1], 0.9) - np.quantile(L0[:, 1], 0.1))
        if w / 2 > R_MAX: continue                                       # not one thin rod (several bars, a panel edge)
        r = float(max(w / 2, R_MIN))
        low = (mu + lo * R[:, 2])[1] - P[:, 1].min() <= FOOT_SHORT * H        # a short run standing on the floor (feet)
        if not vert: low = False
        if hi - lo < (MIN_LEN_FOOT if low else MIN_LEN if vert else MIN_LEN_BAR) * H or hi - lo < (SLENDER_FOOT if low else SLENDER) * 2 * r: continue
        runs.append(dict(c=mu, R=R, lo=float(lo), hi=float(hi), r=r, idx=bar[m], vert=bool(vert)))
    return _merge(P, runs, H)


def _cross(Q):
    """Spreads (10-90%) of points Q across their main axis, wide and narrow."""
    mu = Q.mean(0); _, _, vt = np.linalg.svd(Q - mu, full_matrices=False); L = (Q - mu) @ vt[1:].T
    return [float(np.quantile(L[:, i], 0.9) - np.quantile(L[:, i], 0.1)) for i in (0, 1)]


def _flat(Q):
    wide, narrow = _cross(Q)
    return wide > FLAT_RATIO * max(narrow, 2 * R_MIN)


def _split_lines(Q, tol=SPLIT_TOL, tries=200, seed=0, n_lines=2):
    """Up to n_lines straight lines through Q (sequential RANSAC, inliers within tol); -> list of index arrays (each
    >= MIN_PTS)."""
    rng = np.random.default_rng(seed); left = np.arange(len(Q)); out = []
    for _ in range(n_lines):
        if len(left) < MIN_PTS: break
        best = None
        for _ in range(tries):
            i, j = rng.choice(left, 2, replace=False); d = Q[j] - Q[i]; n = np.linalg.norm(d)
            if n < 1e-6: continue
            d /= n; V = Q[left] - Q[i]; dist = np.linalg.norm(V - np.outer(V @ d, d), axis=1)
            inl = left[dist < tol]
            if best is None or len(inl) > len(best): best = inl
        if best is None or len(best) < MIN_PTS: break
        out.append(best); left = np.setdiff1d(left, best)
    return out


def _fit(P, idx, H):
    Q = P[idx]; mu = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - mu, full_matrices=False)
    R = _frame(_axis(Q, mu, vt[0])); L = (Q - mu) @ R
    lo, hi = np.quantile(L[:, 2], [0.01, 0.99])
    w = max(np.quantile(L[:, 0], 0.9) - np.quantile(L[:, 0], 0.1), np.quantile(L[:, 1], 0.9) - np.quantile(L[:, 1], 0.1))
    return dict(c=mu, R=R, lo=float(lo), hi=float(hi), r=float(np.clip(w / 2, R_MIN, R_MAX)), idx=idx, vert=bool(R[1, 2] >= np.cos(np.radians(TILT))))


def _dist_to_axis(X, u):
    L = (X - u["c"]) @ u["R"]
    s = np.clip(L[:, 2], u["lo"], u["hi"])
    return np.linalg.norm(X - (u["c"] + s[:, None] * u["R"][:, 2][None, :]), axis=1), L[:, 2]


def _merge(P, runs, H):
    """Runs that lie on one line (pieces of the same leg, broken where the camera saw it badly) are joined."""
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                a, b = runs[i], runs[j]
                if abs(a["R"][:, 2] @ b["R"][:, 2]) < 0.97: continue
                za = a["R"][:, 2]; ends = b["c"] + np.outer([b["lo"], b["hi"]], b["R"][:, 2])
                perp = np.linalg.norm((ends - a["c"]) - np.outer((ends - a["c"]) @ za, za), axis=1)
                if perp.max() > 2 * max(a["r"], b["r"]) + 0.03: continue
                u = _fit(P, np.concatenate([a["idx"], b["idx"]]), H)
                runs = [r for k, r in enumerate(runs) if k not in (i, j)] + [u]; changed = True; break
            if changed: break
    return runs


def _inside_any(prims, X):
    if not prims: return np.zeros(len(X), bool)
    return np.min([implicit(p, X) for p in prims], 0) < 1.0


def rods(P, prims):
    """Rods for the runs found in P; parts that stand for the same legs (stubs, fragments) are dropped.
    -> (kept parts, rods)."""
    runs = find_runs(P)
    if not runs: return prims, []
    y0 = P[:, 1].min(); H = P[:, 1].max() - y0
    for u in runs:
        z = u["R"][:, 2]; foot = u["c"] + u["lo"] * z
        if foot[1] - y0 <= FOOT * H and z[1] > 0.2:
            u["lo"] = u["lo"] - (foot[1] - y0) / z[1]; u["floor"] = True   # down to the floor along the axis
    # a part stands for a leg when its seen points lie on the leg's line, from the floor up to REACH above the run
    D = float(np.ptp(P, 0).max())
    probe = [dict(u, hi=u["hi"] + REACH * H) if u["vert"] else dict(u, lo=u["lo"] - REACH_BAR * D, hi=u["hi"] + REACH_BAR * D) for u in runs]
    owner = [next((k for k, v in enumerate(probe) if _on_run(p, P, v)), -1) for p in prims]
    keep = [p for p, k in zip(prims, owner) if k < 0]
    out, cand = [], []
    for k in sorted(range(len(runs)), key=lambda k: not runs[k]["vert"]):   # legs first: bars may end on them
        u = runs[k]
        c, R, lo, hi, r = u["c"], u["R"], u["lo"], u["hi"], u["r"]; z = R[:, 2]
        for p, o in zip(prims, owner):                               # the rod spans at least the pieces it replaces
            if o != k: continue
            e = np.abs(p.R.T @ z) @ p.size; s0 = (p.t - c) @ z
            hi = max(hi, s0 + e); lo = min(lo, s0 - e) if not u.get("floor") else lo
        reach = REACH * H if u["vert"] else REACH_BAR * D
        hi, top = _reach(keep + out, c, R, r, hi, +1, reach)         # up into the part above (a bar: into the part at its end)
        bot = bool(u.get("floor"))
        if not bot: lo, bot = _reach(keep + out, c, R, r, lo, -1, reach)   # down into the part below (hung or raised runs; a bar's other end)
        s = np.linspace(lo, hi, 25)
        grown = [Primitive(size=q.size + 2 * r, shape=q.shape, R=q.R, t=q.t, taper=q.taper) for q in keep]
        if _inside_any(grown, c + s[:, None] * z[None, :]).mean() >= BURIED:   # an edge of a solid part: no rod, its pieces stay
            keep += [p for p, o in zip(prims, owner) if o == k]; continue
        rod = Primitive(size=np.array([r, r, 0.5 * (hi - lo)]), shape=np.array(SHAPE), R=R, t=c + 0.5 * (lo + hi) * z, note="m4 leg rod" if u["vert"] else "m4 bar rod")
        if u["vert"]: out.append(rod)
        else: cand.append((k, rod, lo, hi, top, bot))
    for i, (k, rod, lo, hi, top, bot) in enumerate(cand):          # a bar must meet something at one end at least (bars may meet bars)
        u = runs[k]; c, R, r = u["c"], u["R"], u["r"]; z = R[:, 2]
        others = keep + out + [q for j, (_, q, *_) in enumerate(cand) if j != i]
        if not top: hi, top = _reach(others, c, R, r, hi, +1, REACH_BAR * D)
        if not bot: lo, bot = _reach(others, c, R, r, lo, -1, REACH_BAR * D)
        if not (top or bot):                                           # touches nothing: a floating bar
            keep += [p for p, o in zip(prims, owner) if o == k]; continue
        out.append(Primitive(size=np.array([r, r, 0.5 * (hi - lo)]), shape=rod.shape, R=R, t=c + 0.5 * (lo + hi) * z, note=rod.note))
    return keep, out


def _reach(prims, c, R, r, end, sign, dist):
    """Move the end of a rod (axis position `end`) by up to `dist` in direction `sign` until it meets a part (tested
    on the axis and on a ring of radius r around it); unchanged when none is met."""
    z = R[:, 2]; s = end + sign * np.linspace(0, dist, 60)
    hit = np.zeros(len(s), bool)
    for a in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        o = r * (np.cos(a) * R[:, 0] + np.sin(a) * R[:, 1])
        hit |= _inside_any(prims, c + o + s[:, None] * z[None, :])
    if not hit.any(): return end, False
    return float(s[np.argmax(hit)]) + sign * r, True


def _on_run(p, P, u):
    """A part stands for this run (a stub or fragment of the same leg) when most of the seen points it holds lie on the
    run's axis segment (within ON_R) and its own volume centre is near the axis."""
    a = np.asarray(p.size); o = np.argsort(a); zl = p.R[:, o[2]]
    small = np.prod(a) <= 0.5 * u["r"] ** 2 * max(u["hi"] - u["lo"], 1e-6)
    along = a[o[2]] >= 2 * a[o[1]] and abs(zl @ u["R"][:, 2]) >= np.cos(np.radians(20))
    if not (small or along): return False                     # only rod-like pieces along the run, or crumbs
    m = implicit(p, P) < 1.5
    if m.sum() < 5: return False
    d, _ = _dist_to_axis(P[m], u)
    if (d < 2 * u["r"] + ON_R).mean() < COVER: return False
    X = p.t + (np.random.default_rng(0).uniform(-1, 1, (300, 3)) * p.size) @ p.R.T     # and most of its own volume is in the tube
    X = X[implicit(p, X) < 1.0]
    if len(X) < 10: return True
    dv, _ = _dist_to_axis(X, u)
    return (dv < 2 * u["r"] + ON_R).mean() >= COVER


FEET = True          # short feet under a raised body, too few points for the PCA runs (sofas, ottomans, cabinets)
FOOT_SLAB = 0.12     # of the height: the lowest slab of seen points, where only feet reach
FOOT_LINK = 0.025
FOOT_MAX_W = 0.07    # a foot's footprint is at most this wide (program units)
FOOT_MIN_PTS = 3
FOOT_GROUND, FOOT_MAX_N, FOOT_SEP, FOOT_RIM = 0.03, 6, 0.12, 0.12   # a foot reaches the floor; at most 6, apart, near the outline
FOOT_LOWEST = 0.005
FOOT_COVERED = 0.05
FOOT_SPREAD = 0.5
FOOT_SAME = 0.04     # blobs whose centres seen from above are this close are pieces of one foot
FOOT_REACH = 0.45    # of the height: a foot goes up into the first part above within this
FOOT_TOP_MAX = 0.10  # of the height: feet are taken to be at most this tall (bodies are raised at most this far)
FOOT_RAISE = 3       # with >= this many feet, the bodies above are raised to the feet's top


def _blobs(S):
    """Connected groups (links < FOOT_LINK) of the points S -> list of arrays."""
    if len(S) == 0: return []
    pr = cKDTree(S).query_pairs(FOOT_LINK, output_type="ndarray")
    G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])) if len(pr) else ([], ([], [])), shape=(len(S), len(S)))
    nc, lab = connected_components(G, directed=False)
    return [S[lab == c] for c in range(nc)]


def _width(Q): return max(np.ptp(Q[:, 0]), np.ptp(Q[:, 2]))


def foot_height(P):
    """-> (blobs of the lowest slab that are feet, height above the floor up to which the seen points stay separate small
    blobs), or ([], 0) when the lowest slab is not made of >= 2 small blobs only."""
    y0 = P[:, 1].min(); H = np.ptp(P[:, 1])
    B = _blobs(P[P[:, 1] <= y0 + FOOT_SLAB * H])
    if any(_width(Q) > FOOT_MAX_W and len(Q) >= FOOT_MIN_PTS for Q in B): return [], 0.0
    groups = []                                                      # pieces of the same sparse foot: one foot
    for Q in sorted(B, key=len, reverse=True):
        c = np.median(Q[:, [0, 2]], 0)
        k = next((i for i, g in enumerate(groups) if np.linalg.norm(np.median(g[:, [0, 2]], 0) - c) <= FOOT_SAME), -1)
        if k >= 0: groups[k] = np.vstack([groups[k], Q])
        else: groups.append(Q)
    feet_ = [Q for Q in groups if len(Q) >= FOOT_MIN_PTS and _width(Q) <= FOOT_MAX_W and Q[:, 1].min() <= y0 + FOOT_GROUND * H]   # feet stand on the floor
    if not 2 <= len(feet_) <= FOOT_MAX_N: return [], 0.0
    if min(Q[:, 1].min() for Q in feet_) > y0 + FOOT_LOWEST * H: return [], 0.0   # the lowest seen point is on a foot (not a rounded bottom)               # many small blobs: a skirt or a rounded bottom seen in bits
    C = np.array([np.median(Q[:, [0, 2]], 0) for Q in feet_]); diag = float(np.linalg.norm(np.ptp(P[:, [0, 2]], 0)))
    dm = np.linalg.norm(C[:, None] - C[None], axis=2) + np.eye(len(C)) * 1e9
    if dm.min() < FOOT_SEP * diag: return [], 0.0                       # feet stand apart
    rim = np.min(np.abs(np.concatenate([C - np.quantile(P[:, [0, 2]], 0.02, 0), np.quantile(P[:, [0, 2]], 0.98, 0) - C], 1)), 1)
    if (rim > FOOT_RIM * diag).any(): return [], 0.0                     # feet stand near the outline seen from above
    ext = np.ptp(P[:, [0, 2]], 0)                                     # feet under a body stand in both directions (not along one edge: the
    if len(C) >= 3 and (np.ptp(C, 0) < FOOT_SPREAD * ext).any(): return [], 0.0   # rounded bottom of a disc or roll standing on the floor)
    h = FOOT_SLAB * H
    for f in np.arange(FOOT_SLAB + 0.01, FOOT_TOP_MAX + 1e-9, 0.01):
        B = _blobs(P[P[:, 1] <= y0 + f * H])
        if any(_width(Q) > FOOT_MAX_W and len(Q) >= FOOT_MIN_PTS for Q in B): break
        h = f * H
    return feet_, float(min(h, FOOT_TOP_MAX * H))


def raise_bodies(prims, y_cut, min_w):
    """Upright parts wider than min_w that reach below y_cut get their bottom face raised to y_cut (the underside of a
    body standing on feet)."""
    out = []
    for p in prims:
        j = int(np.argmax(np.abs(p.R[1, :])))
        a = np.array(p.size, float); w = max(a[k] for k in range(3) if k != j)
        if abs(p.R[1, j]) < np.cos(np.radians(10)) or w < min_w or p.note.startswith("m4 "): out.append(p); continue
        bot, top = p.t[1] - a[j], p.t[1] + a[j]
        if bot >= y_cut - 0.005 or top <= y_cut + 0.05: out.append(p); continue
        a[j] = 0.5 * (top - y_cut); t = p.t.copy(); t[1] = 0.5 * (top + y_cut)
        out.append(Primitive(size=a, shape=p.shape, R=p.R, t=t, taper=p.taper, bend=p.bend, note=p.note + " (raised onto feet)"))
    return out


def feet(P, prims, rods_now):
    """Short legs under a raised body: the lowest slab of the seen points falls apart into >= 2 small separate blobs
    (and nothing large: a skirt or base to the floor is one long blob).  Each blob is a foot: a vertical rod from the
    floor up into the first part above it.  Blobs near an existing rod are skipped.  -> list of new rods."""
    y0 = P[:, 1].min(); H = np.ptp(P[:, 1])
    blobs, _ = foot_height(P)
    if not blobs: return []
    out = []
    R = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])               # columns x, -z, y: local z is up; a proper rotation
    for Q in blobs:
        c = np.array([np.median(Q[:, 0]), y0, np.median(Q[:, 2])])
        r = float(np.clip(0.5 * max(np.ptp(Q[:, 0]), np.ptp(Q[:, 2])), R_MIN, 0.03))
        if any(np.linalg.norm(((c - q.t) - ((c - q.t) @ q.R[:, 2]) * q.R[:, 2])) < 2 * max(r, q.size[0]) + 0.02 for q in rods_now): continue
        low = c + np.array([0.0, FOOT_COVERED * H, 0.0])                   # a part already stands there (a leg the fit made): no foot
        grown = [Primitive(size=q.size + r + 0.01, shape=q.shape, R=q.R, t=q.t, taper=q.taper) for q in prims + rods_now]
        if _inside_any(grown, low[None, :])[0]: continue
        hi, hit = _reach(prims, c, R, r, 0.0, +1, FOOT_REACH * H)
        if not hit or hi < 0.02 * H: continue
        out.append(Primitive(size=np.array([r, r, 0.5 * hi]), shape=np.array(SHAPE), R=R, t=c + np.array([0, 0.5 * hi, 0]), note="m4 foot rod"))
    return out


POSTS_UNDER = True   # (m4) seen points in the gap under a part that floats become posts down to what is below
PU_GROUND, PU_LINK, PU_MIN_PTS, PU_SPAN, PU_RMAX, PU_MIN_W, PU_MIN_GAP = 0.04, 0.03, 6, 0.5, 0.03, 0.08, 0.08


def _samples(p, n=2000, seed=0):
    X = p.t + (np.random.default_rng(seed).uniform(-1, 1, (n, 3)) * p.size) @ p.R.T
    return X[implicit(p, X) < 1.0]


def posts_under(P, prims):
    """(m4) A part whose bottom floats (nothing within 2 cm below it, not on the floor) may stand on posts the label fit
    missed (a small raised top on short posts, 83400_86): the seen points in the gap between its bottom and the first
    part (or the floor) below, inside its footprint and outside every part, are grouped seen from above (links < 3 cm);
    a group of >= 6 points that spans >= half the gap and is thin becomes a vertical rod across the gap.  -> new rods."""
    y0 = P[:, 1].min(); H = np.ptp(P[:, 1])
    if not prims: return []
    ins = np.min([implicit(q, P) for q in prims], 0) < 1.0
    rods_ = [q for q in prims if np.sort(q.size)[2] >= 3 * np.sort(q.size)[1]]
    free_all = ~ins
    up = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
    out = []
    for i, p in enumerate(prims):
        if p.note.startswith("m4 "): continue
        a = np.sort(np.asarray(p.size));
        if a[2] >= 3 * a[1]: continue                                     # rods (legs, bars) are not tops
        X = _samples(p)
        if len(X) < 30: continue
        bot = float(np.quantile(X[:, 1], 0.02))
        if bot - y0 <= PU_GROUND * H: continue
        foot = X[X[:, 1] <= bot + min(0.25 * (np.quantile(X[:, 1], 0.98) - bot), 0.03)][:, [0, 2]]
        if len(foot) < 10 or min(np.ptp(foot[:, 0]), np.ptp(foot[:, 1])) < PU_MIN_W: continue   # its underside is wide both ways
        others = [q for j, q in enumerate(prims) if j != i] + out
        probe = np.column_stack([foot[:, 0], np.full(len(foot), bot - 0.02), foot[:, 1]])
        if others and _inside_any(others, probe).any(): continue          # something touches it from below
        fp3 = Primitive(size=p.size + 0.03, shape=p.shape, R=p.R, t=p.t, taper=p.taper)
        if any(((implicit(fp3, S) < 1.0) & (S[:, 1] < bot + 0.02)).any() for S in (_samples(q, 400) for q in others)): continue   # a leg reaches it
        fp = Primitive(size=p.size + 0.02, shape=p.shape, R=p.R, t=p.t, taper=p.taper)
        touching = [q for q in rods_ if q is not p and (implicit(fp, _samples(q, 400)) < 1.0).any()]
        fr = free_all.copy()
        if touching:                                                     # points beside a rod that reaches this part are its own
            fat = [Primitive(size=q.size + 0.025, shape=q.shape, R=q.R, t=q.t, taper=q.taper) for q in touching]
            fr &= ~_inside_any(fat, P)
        free = P[fr]
        if len(free) < PU_MIN_PTS: continue
        near = cKDTree(foot).query(free[:, [0, 2]], distance_upper_bound=0.02)[0] < np.inf
        G = free[near & (free[:, 1] < bot)]
        if len(G) < PU_MIN_PTS: continue
        for Q in _blobs_xz(G):
            if len(Q) < PU_MIN_PTS: continue
            c = np.median(Q[:, [0, 2]], 0)
            w = max(np.quantile(Q[:, 0], 0.9) - np.quantile(Q[:, 0], 0.1), np.quantile(Q[:, 2], 0.9) - np.quantile(Q[:, 2], 0.1))
            if w / 2 > PU_RMAX: continue
            r = float(max(w / 2, R_MIN))
            ys = np.linspace(bot, y0, 80); col = np.column_stack([np.full(80, c[0]), ys, np.full(80, c[1])])
            hit = _inside_any(others, col) if others else np.zeros(80, bool)
            lower = float(ys[np.argmax(hit)]) if hit.any() else y0           # the first part below, else the floor
            gap = bot - lower
            if gap < PU_MIN_GAP * H or np.ptp(Q[:, 1]) < PU_SPAN * gap: continue
            a, b = lower - (r if hit.any() else 0.0), bot + r
            out.append(Primitive(size=np.array([r, r, 0.5 * (b - a)]), shape=np.array(SHAPE), R=up, t=np.array([c[0], 0.5 * (a + b), c[1]]), note="m4 post rod"))
    return out


def _blobs_xz(G):
    """Groups of the points G linked within PU_LINK seen from above."""
    pr = cKDTree(G[:, [0, 2]]).query_pairs(PU_LINK, output_type="ndarray")
    M = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])) if len(pr) else ([], ([], [])), shape=(len(G), len(G)))
    nc, lab = connected_components(M, directed=False)
    return [G[lab == c] for c in range(nc)]


COLUMNS = True       # (m4) vertical posts found as stacks of small blobs in horizontal slices (thick square legs, any linearity)
CO_ISO = 0.03
CO_BAND, CO_LINK, CO_W, CO_MIN_PTS, CO_STEP, CO_MIN_LEN, CO_MAX_GAP = 0.025, 0.02, 0.06, 3, 0.03, 0.2, 2


def columns(P):
    """-> runs (as find_runs) for vertical posts: the seen points in horizontal slices of height CO_BAND fall into blobs
    (links < CO_LINK); blobs at most CO_W wide with >= CO_MIN_PTS points are linked to a blob in the next slices
    (up to CO_MAX_GAP slices skipped) whose centre seen from above is within CO_STEP; a chain spanning >= CO_MIN_LEN
    of the height whose centres lie on a straight line is a post.  A panel edge or a box corner gives a wide blob in a
    slice, so it does not chain."""
    y0 = P[:, 1].min(); H = np.ptp(P[:, 1])
    nb = int(np.ceil(H / CO_BAND)); band = np.minimum(((P[:, 1] - y0) / CO_BAND).astype(int), nb - 1)
    blobs = []                                                             # (slice, centre xz, idx)
    for b in range(nb):
        ii = np.where(band == b)[0]
        if len(ii) < CO_MIN_PTS: continue
        Q = P[ii][:, [0, 2]]
        pr = cKDTree(Q).query_pairs(CO_LINK, output_type="ndarray")
        G = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])) if len(pr) else ([], ([], [])), shape=(len(Q), len(Q)))
        nc, lab = connected_components(G, directed=False)
        T = cKDTree(Q)
        for c in range(nc):
            m = lab == c
            if m.sum() < CO_MIN_PTS or np.ptp(Q[m], 0).max() > CO_W: continue
            near = T.query_ball_point(Q[m].mean(0), np.ptp(Q[m], 0).max() / 2 + CO_ISO)
            if len(near) > m.sum(): continue                              # other points close by in the slice: a sparse panel, not a post
            blobs.append((b, Q[m].mean(0), ii[m]))
    if not blobs: return []
    blobs.sort(key=lambda t: t[0]); used = [False] * len(blobs); chains = []
    for i in range(len(blobs)):
        if used[i]: continue
        ch = [i]; used[i] = True; cur = i
        while True:
            nxt = [j for j in range(cur + 1, len(blobs)) if not used[j] and 0 < blobs[j][0] - blobs[cur][0] <= CO_MAX_GAP + 1
                   and np.linalg.norm(blobs[j][1] - blobs[cur][1]) <= CO_STEP]
            if not nxt: break
            j = min(nxt, key=lambda j: (blobs[j][0], np.linalg.norm(blobs[j][1] - blobs[cur][1]))); ch.append(j); used[j] = True; cur = j
        chains.append(ch)
    runs = []
    for ch in chains:
        idx = np.concatenate([blobs[k][2] for k in ch]); Q = P[idx]
        if np.ptp(Q[:, 1]) < CO_MIN_LEN * H or len(ch) < 4: continue
        mu = Q.mean(0); _, _, vt = np.linalg.svd(Q - mu, full_matrices=False); R = _frame(_axis(Q, mu, vt[0]))
        if R[1, 2] < np.cos(np.radians(TILT)): continue
        L = (Q - mu) @ R
        w = max(np.quantile(L[:, 0], 0.9) - np.quantile(L[:, 0], 0.1), np.quantile(L[:, 1], 0.9) - np.quantile(L[:, 1], 0.1))
        if w / 2 > R_MAX: continue
        lo, hi = np.quantile(L[:, 2], [0.01, 0.99])
        runs.append(dict(c=mu, R=R, lo=float(lo), hi=float(hi), r=float(max(w / 2, R_MIN)), idx=idx, vert=True))
    return _merge(P, runs, H)
