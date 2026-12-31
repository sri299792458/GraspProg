"""Thin rods the volume fit leaves out (n4): wire legs and frames, lamp stems, necks and cords, bench arms.

Why: the labeller (occupancy.py) cannot see volume in a wire or a thin bar (a few mm across, below its grid), so the
box fit and the refine have nothing to fit there, and complete.add_missing puts one principal-axis box around a whole
connected wire frame, which is useless.  The network draws such pieces as rods.

How (`add_rods`, after every other step):
1. Candidates: given points farther than FAR from every part's surface and outside every part, and line-like among
   all given points (their LIN_K nearest given points spread along one direction; this leaves out slat edges and
   sheet borders, whose neighbourhoods are flat).
2. Runs among the candidates by sequential RANSAC.  From a seed, the main axis of its neighbours gives a straight
   hypothesis, and a circle through its wider neighbourhood (plane by PCA, circle by least squares) a curved one.
   Inliers = candidates within TOL of the line / circle, cut at gaps > GAP along it, keeping the run through the seed.
   The run with the most points wins; >= MIN_PTS points, >= MIN_LEN long and >= SLIM x longer than wide.  Its points
   are taken out and the search repeats.  A run whose axis lies mostly on or in the parts already there is dropped.
3. A straight run becomes a round rod with flat ends (shape (0.2, 1)); a curved one the same rod bent along its arc
   (contract bend about the local z axis).  Radius from the points' distances to the axis.  Each end is stretched
   along its tangent into the nearest part (or earlier rod) within REACH, so rods join the body instead of floating.
4. Rods are added in order of their number of points while the object has fewer than 16 parts.
Contract maths only (contract.implicit / deform), so it works next to tapered and bent parts too.
"""
import numpy as np
from scipy.spatial import cKDTree
from primitive import Primitive, implicit, implicit_local, deform, undeform, max_bend

ON = True           # decompose.py calls add_rods last when this is on
FAR = 0.02          # a given point farther than this from every part surface (and outside all) is a candidate
TOL = 0.010         # inlier distance to a line / circle
GAP = 0.04          # a run is cut at a gap this long along it
MIN_PTS = 10
MIN_LEN = 0.08
SLIM = 4.0          # length / width
REACH = 0.08        # an end is stretched along its tangent into a part this close
JOIN = 0.012        # ... or into another rod passing this close
REROD = True        # bars cut out of the volume (legs in two pieces, stems as boxes) are re-fitted as rods too
THIN_W = 0.03       # ... a part whose middle half-length is at most this and whose longest is >= 3x it
LONGER = 1.25      # ... by a rod at least this much longer than the part (else the part stays and the rod goes)
BURIED = 0.3       # ... and whose axis, where it runs on past the part, lies at most this much in or along (0.03) the other parts
KEEP_VOL = 0.8      # ... and only if the rods (with the other parts) still fill this share of the part's volume
FIT_PAD = 0.01      # ... (a given point counts as held by a rod within this of its surface)
REPLACE = 0.7       # ... and is dropped when this share of the given points in it lie in the new rods
ALIGN = 0.8         # the run's points' own line directions must mostly run along the rod (not across: spindles)
CLUTTER = 0.6       # a run with more given points around it than on it (clutter) is not a free bar
FLOOR = 0.03        # ... within this of the lowest given point
FREE_LEN = 0.3      # rods joined to no part are kept only as a group at least this long in total that stands on the floor
R_MIN, R_MAX = 0.004, 0.03
LIN_R, LIN = 0.05, 0.7  # a point is line-like when the given points within LIN_R have (l1 - l2) / l1 >= LIN (PCA)
NEAR_SURF = 0.5     # a rod whose axis lies this much within 0.03 of a part surface (or inside) is not added
CURVE_NB = 0.08     # neighbourhood radius for a circle hypothesis
RC_MIN = 0.03       # smallest circle radius tried
STRAIGHT = 0.05     # a run whose arc bulges less than this x its length is made straight


def part_surface(p, n=40):
    """Points on one part's surface (deformed as the contract says), (n*n, 3)."""
    u = np.linspace(-np.pi, np.pi, n); v = np.linspace(-np.pi / 2, np.pi / 2, n); U, V = np.meshgrid(u, v); U, V = U.ravel(), V.ravel()
    sg = lambda x, m: np.sign(x) * np.abs(x) ** m
    a, (e1, e2) = p.size, p.shape
    x = a[0] * sg(np.cos(V), e1) * sg(np.cos(U), e2); y = a[1] * sg(np.cos(V), e1) * sg(np.sin(U), e2); z = a[2] * sg(np.sin(V), e1)
    X = np.stack([x, y, z], 1)
    if np.any(p.taper != 0) or np.any(np.abs(p.bend[0::2]) >= 1e-3): X = deform(p, X)
    return X @ p.R.T + p.t


def inside_any(prims, X):
    out = np.zeros(len(X), bool)
    for p in prims:
        with np.errstate(all="ignore"): out |= implicit(p, X) < 1
    return out


def line_like(P):
    """(l1 - l2) / l1 of the PCA of the given points within LIN_R of each point (a ball, so that a tube of radius up to
    ~R_MAX still reads as a line while a sheet or a slat edge reads as flat), and the main direction.  Vectorised:
    neighbour sums by a sparse adjacency product, then one batched eigh."""
    from scipy.sparse import coo_matrix, identity
    n = len(P); pr = cKDTree(P).query_pairs(LIN_R, output_type="ndarray")
    A = coo_matrix((np.ones(2 * len(pr)), (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])), shape=(n, n)).tocsr() + identity(n, format="csr")
    cnt = np.asarray(A.sum(1)).ravel(); mu = (A @ P) / cnt[:, None]
    S2 = (A @ (P[:, :, None] * P[:, None, :]).reshape(n, 9)).reshape(n, 3, 3) / cnt[:, None, None]
    C = S2 - mu[:, :, None] * mu[:, None, :]
    w, V = np.linalg.eigh(C); out = (w[:, 2] - w[:, 1]) / np.maximum(w[:, 2], 1e-12); out[cnt < 6] = 0.0
    return out, V[:, :, 2]


def clutter(p, P):
    """Given points in a band around the middle 60% of a rod (between r + 0.008 and 0.04 from its axis) per point
    within r + 0.008 of it.  ~0 for a free bar; large for a line traced on a sheet (a deck's edge), where the sheet
    goes on sideways."""
    xl = undeform(p, (P - p.t) @ p.R); mid = np.abs(xl[:, 2]) < 0.6 * p.size[2]; rho = np.hypot(xl[:, 0], xl[:, 1]); r = p.size[0]
    return float((mid & (rho >= r + 0.008) & (rho < 0.04)).sum()) / max(float((mid & (rho < r + 0.008)).sum()), 1.0)



# ---------- curves: a line (c, d) or a circle (c, n, R, e1, e2) ----------
def _line(Z):
    c = Z.mean(0); w, V = np.linalg.eigh((Z - c).T @ (Z - c)); return dict(kind="line", c=c, d=V[:, 2])


def _circle(Z):
    """Least-squares circle through Z (plane by PCA); None when degenerate."""
    c0 = Z.mean(0); w, V = np.linalg.eigh((Z - c0).T @ (Z - c0)); e1, e2, n = V[:, 2], V[:, 1], V[:, 0]
    u = (Z - c0) @ e1; v = (Z - c0) @ e2
    A = np.stack([2 * u, 2 * v, np.ones_like(u)], 1); b = u * u + v * v
    try: sol = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError: return None
    R2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    if R2 <= 0: return None
    return dict(kind="circle", c=c0 + sol[0] * e1 + sol[1] * e2, n=n, R=float(np.sqrt(R2)), e1=e1, e2=e2)


def _coords(cv, X):
    """(position along the curve (arc length), distance to the curve) of points X."""
    if cv["kind"] == "line":
        rel = X - cv["c"]; al = rel @ cv["d"]; return al, np.linalg.norm(rel - al[:, None] * cv["d"], axis=1)
    q = X - cv["c"]; h = q @ cv["n"]; u = q @ cv["e1"]; v = q @ cv["e2"]; rho = np.hypot(u, v)
    return cv["R"] * np.arctan2(v, u), np.hypot(h, rho - cv["R"])


def _run_at(inl, al, x0):
    """Indices (of inl) of the run of positions al that contains x0 (gaps <= GAP)."""
    o = np.argsort(al); a = al[o]; k = int(np.clip(np.searchsorted(a, x0), 0, len(a) - 1)); lo, hi = k, k
    while lo > 0 and a[lo] - a[lo - 1] <= GAP: lo -= 1
    while hi < len(a) - 1 and a[hi + 1] - a[hi] <= GAP: hi += 1
    return inl[o][lo:hi + 1]


def _collect(C, cv, x0):
    al, dist = _coords(cv, C); inl = np.flatnonzero(dist < cv.get("tol", TOL))
    if len(inl) == 0: return inl, al
    if cv["kind"] == "circle":                  # unwrap the angle around x0 so that the run does not jump at +-pi
        per = 2 * np.pi * cv["R"]; al = (al - x0 + per / 2) % per - per / 2 + x0
    return _run_at(inl, al[inl], x0), al


def _tol(cv, Z):
    """Inlier distance for a hypothesis: TOL, or more for a thick tube (its surface points lie ~r off the axis)."""
    return float(np.clip(1.5 * np.median(_coords(cv, Z)[1]) + 0.004, TOL, 1.5 * R_MAX))


def _best_run(C, rng, seeds, tries=150):
    """seeds: indices of C that may seed a hypothesis (line-like points); every point of C may be an inlier."""
    tree = cKDTree(C); best = None
    for s in rng.choice(seeds, min(tries, len(seeds)), replace=False):
        nb = tree.query_ball_point(C[s], LIN_R)
        if len(nb) < 5: continue
        hyps = [_line(C[nb])]
        wide = tree.query_ball_point(C[s], CURVE_NB)
        if len(wide) >= 8:
            cv = _circle(C[wide])
            if cv is not None and cv["R"] >= RC_MIN: hyps.append(cv)
        for cv in hyps:
            cv["tol"] = _tol(cv, C[nb])
            x0 = _coords(cv, C[s:s + 1])[0][0]
            idx, _ = _collect(C, cv, x0)
            if len(idx) >= MIN_PTS and (best is None or len(idx) > len(best[0])): best = (idx, cv)
    if best is None: return None
    idx, cv = best
    for _ in range(2):                          # refit on the run and collect again
        cv2 = _circle(C[idx]) if cv["kind"] == "circle" else _line(C[idx])
        if cv2 is None or (cv2["kind"] == "circle" and cv2["R"] < RC_MIN): break
        cv2["tol"] = _tol(cv2, C[idx])
        al, _ = _coords(cv2, C[idx])
        if cv2["kind"] == "circle":
            per = 2 * np.pi * cv2["R"]; m0 = al[0]; al = (al - m0 + per / 2) % per - per / 2 + m0
        idx2, _ = _collect(C, cv2, float(np.median(al)))
        if len(idx2) < len(idx) * 0.9: break
        idx, cv = idx2, cv2
    return idx, cv


def _bar_stretch(al, lin, step=0.02, share=0.15, bad=5):
    """Mask of the run's points on its longest bar-like stretch: positions binned by `step`; a bin is bar-like when
    >= `share` of its points are line-like; up to `bad` other bins in a row (a junction with a stretcher) are crossed.
    The stretch with the most line-like points wins."""
    b = np.floor((al - al.min()) / step).astype(int); nb = b.max() + 1
    tot = np.bincount(b, minlength=nb); ln = np.bincount(b, weights=lin.astype(float), minlength=nb)
    good = (tot > 0) & (ln >= share * np.maximum(tot, 1))
    best, cur, start, run_bad = (0, 0, -1), 0, None, 0
    for i in range(nb):
        if good[i]:
            if start is None: start, cur = i, 0
            cur += ln[i]; run_bad = 0; end = i
            if cur > best[0]: best = (cur, start, end)
        elif start is not None:
            run_bad += 1
            if run_bad > bad: start, run_bad = None, 0
    if best[2] < 0: return np.zeros(len(al), bool)
    return (b >= best[1]) & (b <= best[2])


def _first_hit(prims, start, d, reach, step=0.004):
    """Distance along direction d from `start` to the first point inside one of prims (<= reach), else None."""
    if not prims: return None
    s = np.arange(step, reach + step, step); X = start[None] + s[:, None] * d[None]
    h = inside_any(prims, X)
    return float(s[np.argmax(h)]) if h.any() else None


def _frame(z, x=None):
    z = z / np.linalg.norm(z)
    if x is None:
        h = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0]); x = np.cross(h, z)
    x = x - (x @ z) * z; x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z], 1)


class Rod:
    """A rod along a line (positions lo..hi along d from c) or a circular arc (arc lengths lo..hi on the circle)."""
    def __init__(self, cv, lo, hi, r, n):
        self.cv, self.lo, self.hi, self.r, self.n = cv, lo, hi, r, n

    def at(self, s):
        cv = self.cv; s = np.atleast_1d(np.asarray(s, float))
        if cv["kind"] == "line": return cv["c"] + s[:, None] * cv["d"], np.repeat(cv["d"][None], len(s), 0)
        th = s / cv["R"]; ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
        return cv["c"] + cv["R"] * (ct * cv["e1"] + st * cv["e2"]), -st * cv["e1"] + ct * cv["e2"]

    def axis(self, ext, step=0.004):
        """Points along the axis, extended at each end by `ext` along the end tangents; and the radius."""
        A, _ = self.at(np.arange(self.lo, self.hi + step, step))
        e0, t0 = self.at(self.lo); e1, t1 = self.at(self.hi); s = np.arange(step, ext + step, step)[:, None]
        return np.concatenate([e0 - s * t0, A, e1 + s * t1]), self.r

    def part(self, note):
        a3 = max(0.5 * (self.hi - self.lo), self.r); m, tau = self.at(0.5 * (self.lo + self.hi)); m, tau = m[0], tau[0]
        if self.cv["kind"] == "line": return Primitive(size=[self.r, self.r, a3], shape=[0.2, 1.0], R=_frame(tau), t=m, note=note)
        x = (self.cv["c"] - m) / self.cv["R"]; Rm = _frame(tau, x); kb = 1.0 / self.cv["R"]
        lim = max_bend(np.array([self.r, self.r, a3]), np.zeros(2))[0]
        return Primitive(size=[self.r, self.r, a3], shape=[0.2, 1.0], R=Rm, t=m, bend=[min(kb, 0.999 * lim), 0, 0, 0, 0, 0], note=note)


def is_thin(p):
    """A part of the volume fit that is itself a bar (a leg, a post, a stem cut out of the volume): two small
    half-lengths (within 2x of each other: a round or square bar, not a narrow wing), the third >= 3x longer."""
    o = np.sort(p.size); return o[1] <= THIN_W and o[1] <= 2 * o[0] and o[2] >= 3 * o[1]


def add_rods(points, prims, max_parts=16, seed=0):
    P = np.asarray(points, float); prims = list(prims)
    thin = [p for p in prims if REROD and is_thin(p)]; prims = [p for p in prims if not (REROD and is_thin(p))]
    if len(prims) + (1 if thin else 0) >= max_parts: return prims + thin
    S = np.concatenate([part_surface(p) for p in prims]) if prims else np.zeros((0, 3))
    stree = cKDTree(S) if len(S) else None
    d = stree.query(P)[0] if stree is not None else np.full(len(P), np.inf)
    lin, ldir = line_like(P); lin = lin >= LIN
    cand = np.flatnonzero((d > FAR) & ~inside_any(prims, P))
    if lin[cand].sum() < MIN_PTS: return prims + thin
    C = P[cand]; Dl = ldir[cand]; Lc = lin[cand]; alive = np.ones(len(C), bool); rng = np.random.default_rng(seed); rods = []
    for _ in range(24):
        ia = np.flatnonzero(alive); sd = np.flatnonzero(Lc[ia])
        if len(sd) < MIN_PTS: break
        got = _best_run(C[ia], rng, sd)
        if got is None: break
        idx, cv = got; Z = C[ia[idx]]
        al, dist = _coords(cv, Z)
        if cv["kind"] == "circle":
            per = 2 * np.pi * cv["R"]; m0 = float(al[0]); al = (al - m0 + per / 2) % per - per / 2 + m0
        alive[ia[idx]] = False
        lo, hi = float(al.min()), float(al.max()); L = hi - lo
        if cv["kind"] == "circle":
            span = L / cv["R"]; bulge = cv["R"] * (1 - np.cos(min(span, np.pi) / 2))
            if span > 0.95 * np.pi: continue                     # more than half a circle: not one rod
            if bulge < STRAIGHT * L:                              # nearly straight: a straight rod
                cv = _line(Z); al, dist = _coords(cv, Z); lo, hi = float(al.min()), float(al.max()); L = hi - lo
        r = float(np.clip(np.percentile(dist[Lc[ia[idx]]] if Lc[ia[idx]].sum() >= 5 else dist, 75), R_MIN, R_MAX))   # from the bar's own points
        if L < MIN_LEN or L < SLIM * 2 * r: continue
        rod = Rod(cv, lo, hi, r, len(idx))
        ok = Lc[ia[idx]]                        # the run's line-like points' own directions must run along it
        if ok.sum() < MIN_PTS or np.median(np.abs((rod.at(al[ok])[1] * Dl[ia[idx]][ok]).sum(1))) < ALIGN: continue
        if clutter(rod.part(""), P) > CLUTTER: continue
        if stree is not None:
            ax, _ = rod.at(np.linspace(lo, hi, 25))
            if ((stree.query(ax)[0] < 0.03) | inside_any(prims, ax)).mean() > NEAR_SURF: continue
        rods.append(rod)
    rods.sort(key=lambda x: -x.n); rods = rods[:max_parts]
    body = set(); links = [set() for _ in rods]
    for i, rod in enumerate(rods):              # stretch each end along its tangent into the nearest part or rod
        axes = [(j, q.axis(REACH)) for j, q in enumerate(rods) if j != i]
        fat = [Primitive(size=p.size + rod.r + JOIN, shape=p.shape, R=p.R, t=p.t, taper=p.taper, bend=p.bend) for p in prims]
        for sgn in (-1, 1):
            end, tau = rod.at(rod.hi if sgn > 0 else rod.lo); end, tau = end[0], sgn * tau[0]
            hits = []
            s = _first_hit(prims, end, tau, REACH)
            if s is None:                        # passing by a part's edge or corner (legs at a cabinet's corners)
                s = _first_hit(fat, end, tau, REACH); s = None if s is None else s + JOIN
            if s is not None: hits.append((s, -1))
            for j, (A, rr) in axes:              # another rod's axis (extended by REACH at its ends) crossing this ray
                rel = A - end; s = rel @ tau; perp = np.linalg.norm(rel - s[:, None] * tau, axis=1)
                ok = (s > -rod.r) & (s <= REACH) & (perp < rod.r + rr + JOIN)
                if ok.any(): hits.append((max(float(s[ok].min()), 0.0), j))
            if hits:
                s, j = min(hits)
                if j < 0: body.add(i)
                else: links[i].add(j); links[j].add(i)
                if sgn > 0: rod.hi += s + rod.r
                else: rod.lo -= s + rod.r
        if rod.cv["kind"] == "circle" and (rod.hi - rod.lo) / rod.cv["R"] > 0.98 * np.pi: rod.hi = rod.lo + 0.98 * np.pi * rod.cv["R"]
    # groups of rods joined to each other; a group that touches no part and is short in total is dropped (a stick
    # floating in the air looks wrong; a whole wire frame is kept even when it does not reach the seat)
    keep, seen = [], set(); floor = float(P[:, 1].min())
    for i in range(len(rods)):
        if i in seen: continue
        grp, todo = set(), [i]
        while todo:
            k = todo.pop()
            if k in grp: continue
            grp.add(k); todo += list(links[k])
        seen |= grp
        low = min(float(rods[k].axis(0.0)[0][:, 1].min()) for k in grp)      # y is up (the dataset's frame)
        free_ok = sum(rods[k].hi - rods[k].lo for k in grp) >= FREE_LEN and low < floor + FLOOR
        if grp & body or not prims or free_ok: keep += sorted(grp)
    rods = [rods[k] for k in sorted(keep)]
    if thin:                                    # bar parts of the fit whose points the kept rods explain are replaced
        parts_r = [q.part("") for q in rods]; drop_rod = set(); solid = list(prims); replaced = {}
        F = [Primitive(size=q.size + FIT_PAD, shape=[0.2, 1.0], R=q.R, t=q.t, bend=q.bend) for q in parts_r]
        for p in thin:
            g = Primitive(size=p.size + 0.01, shape=p.shape, R=p.R, t=p.t, taper=p.taper, bend=p.bend)
            with np.errstate(all="ignore"): own = P[implicit(g, P) < 1]
            share = [inside_any([f], own).mean() if len(own) >= 5 else 0.0 for f in F]
            if not F or max(share) < REPLACE: prims.append(p); continue
            k = int(np.argmax(share))
            ax, _ = rods[k].at(np.linspace(rods[k].lo, rods[k].hi, 41))
            out_p = implicit(Primitive(size=p.size + 0.005, shape=p.shape, R=p.R, t=p.t, taper=p.taper, bend=p.bend), ax) >= 1
            hug = (inside_any(solid, ax) | ((stree.query(ax)[0] < 0.03) if stree is not None else False)) & out_p
            buried = hug.sum() / max(out_p.sum(), 1)   # where the rod runs on past the part: along or through the body (a barrel's line through a stock) does not replace
            j = int(np.argmax(p.size)); pd = p.R[:, j]; o = np.sort(p.size)
            m_, tau_ = rods[k].at(np.clip((p.t - rods[k].cv["c"]) @ rods[k].cv["d"], rods[k].lo, rods[k].hi) if rods[k].cv["kind"] == "line" else 0.5 * (rods[k].lo + rods[k].hi))
            along = abs(float(tau_[0] @ pd)) >= 0.97 and np.linalg.norm(np.cross(p.t - m_[0], tau_[0])) <= max(o[1], rods[k].r) + 0.01
            U = np.random.default_rng(1).uniform(-1, 1, (600, 3)) * p.size; U = U[implicit_local(p, U) < 1] @ p.R.T + p.t
            kept_vol = inside_any([q for q in parts_r] + solid, U).mean() if len(U) else 1.0      # the part's volume the rods (and the rest) still fill
            if along and kept_vol >= KEEP_VOL and parts_r[k].size[2] >= LONGER * p.size.max() and buried <= BURIED:   # the rod joins pieces or reaches further: it replaces the part
                replaced.setdefault(k, []).append(p); continue
            prims.append(p)                             # else the part stays (its own cross-section fits the volume better)
            ax, _ = rods[k].at(np.linspace(rods[k].lo, rods[k].hi, 25))
            with np.errstate(all="ignore"):
                if (implicit(g, ax) < 1).mean() >= 0.6: drop_rod.add(k)
        for k, ps in replaced.items():
            if k in drop_rod: prims += ps            # the rod went after all: its parts come back
            else: rods[k].r = max([rods[k].r] + [float(np.sort(p.size)[1]) for p in ps])   # at least as thick as what it replaces
        rods = [q for k, q in enumerate(rods) if k not in drop_rod]
    rods = rods[:max(max_parts - len(prims), 0)]
    return prims + [rod.part(f"n4 rod ({rod.n} points, {rod.cv['kind']})") for rod in rods]
