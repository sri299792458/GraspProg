"""(m1) Mirror symmetry of the parts: complete the sides the camera did not see.

Most furniture is mirror-symmetric about a vertical plane (left-right).  The camera sees one side better than the
other, so the fitted parts often have one arm, two of four legs, half a base.  This step finds a vertical mirror plane
from the seen points and adds the mirror image of every part whose mirror image is not already covered by the parts
and does not cut through seen surface.

find_plane(P): the plane n.x = d, n = (cos th, 0, sin th), that maps most seen points onto seen points.  Only points
at least OFF from the plane count (a plane lying in a flat seen face maps that face onto itself).  Score = share of
those points whose mirror image has a seen point within TOL.
"""
import numpy as np
from scipy.spatial import cKDTree
from primitive import Primitive, implicit

TOL = 0.02          # a mirrored point matches when a seen point is this close
OFF = 0.04          # points closer than this to the plane do not count in the score
N_SUB = 800
N_COARSE, TOP = 300, 40   # (m6) find_plane: coarse grid on 300 points, best 40 rescored on N_SUB (0.68 -> 0.37 s; same plane on 397 of 400 dev)


def _score(P, tree, n, d, off=OFF, tol=TOL):
    s = P @ n - d
    m = np.abs(s) >= off
    if m.sum() < 50: return 0.0, int(m.sum())
    Q = P[m] - 2.0 * s[m, None] * n[None, :]
    dist, _ = tree.query(Q, distance_upper_bound=tol)
    return float(np.isfinite(dist).mean()), int(m.sum())


def find_plane(P, rng=None):
    """Best vertical mirror plane of the seen points: (n, d, score)."""
    rng = np.random.default_rng(0) if rng is None else rng
    tree = cKDTree(P)
    S = P[rng.choice(len(P), min(N_SUB, len(P)), replace=False)]
    import knn_nb
    from mirror_nb import coarse_scores
    extent = max(float(np.ptp(P, axis=0).max()), 2 * TOL)
    grid = knn_nb._build(np.ascontiguousarray(P), len(P) * (2 * TOL / extent)**2)
    C = S[:N_COARSE]; cands = []                    # (m6) coarse grid scored on N_COARSE of the points, the best TOP rescored on all of S
    for th in np.deg2rad(np.arange(0.0, 180.0, 3.0)):
        n = np.array([np.cos(th), 0.0, np.sin(th)])
        proj = S @ n; lo, hi = np.quantile(proj, [0.1, 0.9])
        offsets = np.arange(lo, hi + 1e-9, 0.015)
        scores = coarse_scores(C, C @ n, n, offsets, OFF, TOL, grid)
        cands.extend((s, th, d) for s, d in zip(scores, offsets))
    cands.sort(key=lambda c: -c[0])
    best = (-1.0, None, None)
    for _, th, d in cands[:TOP]:
        sc, _ = _score(S, tree, np.array([np.cos(th), 0.0, np.sin(th)]), d)
        if sc > best[0]: best = (sc, th, d)
    sc, th, d = best
    if th is None: return None, None, 0.0
    for step_t, step_d in ((np.deg2rad(1.5), 0.0075), (np.deg2rad(0.5), 0.0025)):     # local refinement
        for _ in range(3):
            cand = [(th + i * step_t, d + j * step_d) for i in (-1, 0, 1) for j in (-1, 0, 1)]
            res = [(_score(S, tree, np.array([np.cos(a), 0, np.sin(a)]), b)[0], a, b) for a, b in cand]
            s2, a2, b2 = max(res, key=lambda r: r[0])
            if s2 <= sc: break
            sc, th, d = s2, a2, b2
    n = np.array([np.cos(th), 0.0, np.sin(th)])
    sc, _ = _score(P, tree, n, d)
    return n, d, sc


def reflect(p, n, d):
    """The mirror image of a part (no bend) about n.x = d: a proper rotation with local x flipped."""
    M = np.eye(3) - 2.0 * np.outer(n, n)
    t = p.t - 2.0 * (p.t @ n - d) * n
    R = M @ p.R @ np.diag([-1.0, 1.0, 1.0])
    return Primitive(size=p.size.copy(), shape=p.shape.copy(), R=R, t=t, taper=p.taper.copy(), note=(p.note + " | m1 mirror")[:200])


def _inside_samples(p, m, rng):
    """m points uniform inside part p (rejection from its bounding box in the local frame, tapering included)."""
    a = p.size * np.array([1 + abs(p.taper[0]), 1 + abs(p.taper[1]), 1.0])
    L = rng.uniform(-1, 1, (m * 4, 3)) * a
    X = L @ p.R.T + p.t
    return X[implicit(p, X) < 1.0][:m]


def union_F(prims, X):
    return np.min([implicit(q, X) for q in prims], axis=0) if prims else np.full(len(X), np.inf)


def complete_by_mirror(P, prims, max_parts=16, min_score=0.35, covered=0.5, deep=0.75, deep_n=8, plane=None, log=None):
    """Add mirror images of parts that the parts do not already cover.  Returns the new list."""
    if len(prims) >= max_parts: return prims
    n, d, sc = find_plane(P) if plane is None else plane
    if log is not None: log.update(plane_score=sc, n=None if n is None else n.tolist(), d=d)
    if n is None or sc < min_score: return prims
    rng = np.random.default_rng(1)
    out = list(prims); added = 0
    order = sorted(range(len(prims)), key=lambda i: -float(np.prod(prims[i].size)))
    for i in order:
        p = prims[i]
        if len(out) >= max_parts: break
        if np.any(np.abs(p.bend[0::2]) >= 1e-3): continue
        q = reflect(p, n, d)
        Xq = _inside_samples(q, 400, rng)
        if len(Xq) < 20: continue
        if (union_F(out, Xq) < 1.0).mean() >= covered: continue      # its mirror image is (mostly) there already
        core = Primitive(size=q.size * deep, shape=q.shape, R=q.R, t=q.t, taper=q.taper)
        if (implicit(core, P) < 1.0).sum() >= deep_n: continue      # seen points deep inside the mirrored part: it cuts through seen surface
        out.append(q); added += 1
    if log is not None: log.update(added=added)
    return out


def augment(P, min_score=0.5, new_gap=0.015, log=None):
    """The seen points plus their mirror images about the plane, where those land on unseen surface (no seen point
    within new_gap).  Returns (points, plane) ; plane is None when the plane score is below min_score."""
    n, d, sc = find_plane(P)
    if log is not None: log.update(plane_score=sc)
    if n is None or sc < min_score: return P, None
    s = P @ n - d
    Q = P - 2.0 * s[:, None] * n[None, :]
    dist, _ = cKDTree(P).query(Q)
    Q = Q[dist > new_gap]
    if log is not None: log.update(added_points=len(Q))
    return np.concatenate([P, Q]), (n, d, sc)


def min_rect_angle(P):
    """Angle th (radians, about y) of the min-area rectangle of the points seen from above; n = (cos th, 0, sin th)."""
    from scipy.spatial import ConvexHull
    XZ = P[:, [0, 2]]
    try: H = XZ[ConvexHull(XZ).vertices]
    except Exception: return 0.0
    best = (np.inf, 0.0)
    for i in range(len(H)):
        e = H[(i + 1) % len(H)] - H[i]; L = np.hypot(*e)
        if L < 1e-9: continue
        th = np.arctan2(e[1], e[0]); u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]])
        a = np.ptp(H @ u) * np.ptp(H @ v)
        if a < best[0]: best = (a, th)
    return best[1]


def yaw_frame(P, min_score=0.5):
    """A turn about y that brings the object into its own axes: the mirror plane's normal onto x when the seen points
    have a good mirror plane, else the min-area rectangle's sides onto x and z.  Returns (Ry, plane) with Ry a (3, 3)
    rotation (frame points = P @ Ry.T) and plane = (n, d, score) in the new frame or None."""
    n, d, sc = find_plane(P)
    if n is not None and sc >= min_score:
        th = np.arctan2(n[2], n[0]); plane = (np.array([1.0, 0.0, 0.0]), d, sc)
    else:
        th = min_rect_angle(P); plane = None
    c, s = np.cos(th), np.sin(th)
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return Ry, plane


class Sym:
    """label OR label of the mirror image about x = d (the object's frame), except above the seen top (the camera saw
    the space above the highest seen point of a column empty); .grid like the labellers.  .conflict: share of the
    added inside that the seen tops forbid (a wrong plane puts much there)."""
    def __init__(self, label, d, P, margin=0.02, one_sided=True):
        import visibility
        self.label, self.d, self.top, self.margin = label, d, visibility.top_map(P), margin
        # one_sided: only the less-seen side takes the mirror image of the better-seen side (errors of the labels on
        # the poorly seen side are not copied onto the well-seen side)
        self.side = (1.0 if (P[:, 0] > d).sum() < (P[:, 0] < d).sum() else -1.0) if one_sided else 0.0
        Xs = np.random.default_rng(5).uniform(-0.55, 0.55, (40000, 3))
        a = label(Xs); b = label(self._m(Xs)) & ~a
        if self.side: b &= (Xs[:, 0] - d) * self.side > 0
        bad = b & self._above(Xs)
        self.conflict = float(bad.sum() / max(b.sum(), 1)); self.added = float(b.sum() / max(a.sum(), 1))
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (self(g).reshape(ins.shape), o, h)

    def _m(self, X):
        Y = np.array(X, float); Y[:, 0] = 2.0 * self.d - Y[:, 0]; return Y

    def _above(self, X):
        t = self.top(X); return np.isfinite(t) & (X[:, 1] > t + self.margin)

    def __call__(self, X):
        X = np.asarray(X, float)
        add = self.label(self._m(X)) & ~self._above(X)
        if self.side: add &= (X[:, 0] - self.d) * self.side > 0
        return self.label(X) | add


def _proj_rot(M):
    U, _, Vt = np.linalg.svd(M); R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    return R


def _align(p, q):
    """q's local axes re-signed (pairs of flips keep a rotation; z flip negates the taper) to match p's as well as
    possible.  Returns R, taper of q expressed that way."""
    best = None
    for f in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
        R = q.R * np.array(f)[None, :]; sc = np.trace(p.R.T @ R)
        if best is None or sc > best[0]: best = (sc, R, q.taper * (1 if f[2] > 0 else -1))
    return best[1], best[2]


def _average(p, q):
    """The part halfway between p and q (same kind of part): mean centre, size, shape, taper, rotation (projected)."""
    R2, k2 = _align(p, q)
    return Primitive(size=(p.size + q.size) / 2, shape=(p.shape + q.shape) / 2, R=_proj_rot(p.R + R2), t=(p.t + q.t) / 2,
                     taper=(p.taper + k2) / 2, note=p.note)


def _box_iou(p, q, rng, m=300):
    X = np.concatenate([_inside_samples(p, m, rng), _inside_samples(q, m, rng)])
    if len(X) < 20: return 0.0
    a = implicit(p, X) < 1; b = implicit(q, X) < 1
    return float((a & b).sum() / max((a | b).sum(), 1))


def support(p, P, lo=0.8, hi=1.25):
    """Seen points on the surface of part p (F within lo .. hi)."""
    F = implicit(p, P); return int(((F > lo) & (F < hi)).sum())


def _join(a, d, gap=0.35, cos_tol=0.85, ax=0, slab=0.5, join_e=0.5):
    """A part a beside the plane x = d with one local axis within 32 deg of x and its inner face near the plane (gap
    below `gap` x its half-length there): one part centred on the plane covering a and its mirror image (else None).
    A taper along that axis would make it lopsided, so it is then dropped."""
    sa = np.sort(a.size)
    if sa[0] > slab * sa[1]: return None                       # only slabs (backs, seats, tops): two lumps across the plane stay two
    c = np.abs(a.R[ax, :]); j = int(np.argmax(c))
    if c[j] < cos_tol: return None
    h = a.size[j]; off = abs(a.t[ax] - d)
    if off - h > gap * h: return None
    size = a.size.copy(); size[j] = off + h
    t = a.t.copy(); t[ax] = d
    R = a.R.copy(); R[:, j] = np.sign(R[ax, j]) * np.eye(3)[ax]; R = _proj_rot(R)
    taper = np.zeros(2) if j == 2 else a.taper
    return Primitive(size=size, shape=np.minimum(a.shape, join_e), R=R, t=t, taper=taper, note=a.note)   # a half's rounded outline doubled is a disc: the whole slab gets squarer corners


class Footprint:
    """Seen from above: is a point outside the convex hull of the seen points and farther than `grow` from them?"""
    def __init__(self, P, grow=0.02):
        from scipy.spatial import Delaunay
        self.xz = P[:, [0, 2]]; self.tri = Delaunay(self.xz); self.tree = cKDTree(self.xz); self.grow = grow

    def outside(self, X):
        Z = np.asarray(X)[:, [0, 2]]; o = self.tri.find_simplex(Z) < 0
        if o.any(): o[o] = self.tree.query(Z[o])[0] > self.grow
        return o


def _axis_pts(p, n=9):
    """Points along the long axis of part p (its centre line)."""
    k = int(np.argmax(p.size)); u = np.linspace(-1.0, 1.0, n)[:, None] * p.size[k]
    return p.t + u * p.R[:, k][None, :]


def _near_rod(q, parts, near):
    """Is there a rod among `parts` whose centre line runs within `near` (+ the two radii) of q's centre line, along it?"""
    A = _axis_pts(q); rq = np.sort(q.size)[1]; kq = q.R[:, int(np.argmax(q.size))]
    for p in parts:
        sp = np.sort(p.size)
        if sp[2] < 3.0 * sp[1]: continue
        kp = p.R[:, int(np.argmax(p.size))]
        if abs(kq @ kp) < 0.9: continue
        B = _axis_pts(p, 17)
        dist = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
        if np.median(dist) < near + rq + sp[1]: return True
    return False


def _extent(p, ax):
    """Half-extent of part p along world axis ax (its box, rotated)."""
    return float(np.abs(p.R[ax, :]) @ p.size)


def symmetrize(P, prims, d, max_parts=16, pair_iou=0.4, self_iou=0.3, add=True, covered=0.5, deep=0.75, deep_n=8, above=0.25, pair="keep", join=True, join_iou=0.15, ax=0, out_share=0.2, similar=0.4, off_plane=0.25, rod_free=True, rod_near=0.04, log=None):
    """Make the parts symmetric about x = d: a part whose mirror image overlaps another part becomes, with it, a mirror
    pair (both averaged); a part whose mirror image overlaps itself is made symmetric; any other part gets its mirror
    image added unless the parts already cover that or it cuts through seen surface."""
    n = np.eye(3)[ax]; rng = np.random.default_rng(2)
    fp = Footprint(P) if out_share is not None else None

    def strays(q):                                      # a mirror image lying mostly outside what the camera saw from above (star-base bars)
        if fp is None: return False
        X = _inside_samples(q, 200, rng); return len(X) >= 10 and fp.outside(X).mean() > out_share
    bent = [np.any(np.abs(p.bend[0::2]) >= 1e-3) for p in prims]
    ps = list(prims); done = set(); out = []; npair = nself = nadd = 0
    order = sorted(range(len(ps)), key=lambda i: -float(np.prod(ps[i].size)))
    lone = []
    for i in order:
        if i in done: continue
        p = ps[i]
        if bent[i]: out.append(p); done.add(i); continue
        q = reflect(p, n, d)
        si = _box_iou(p, q, rng)
        best_j, best = -1, 0.0
        for j in order:
            if j == i or j in done or bent[j]: continue
            op, oj = p.t[ax] - d, ps[j].t[ax] - d              # partners lie on opposite sides, each clearly off the plane
            if op * oj >= 0 or min(abs(op), abs(oj)) < off_plane * max(_extent(p, ax), _extent(ps[j], ax)): continue
            sp, sj = np.sort(p.size), np.sort(ps[j].size)
            if np.any(np.minimum(sp, sj) < similar * np.maximum(sp, sj)): continue      # partners must be about the same size (a thin sheet is not the mirror of a block)
            v = _box_iou(q, ps[j], rng)
            if v > best: best_j, best = j, v
        if join and best_j >= 0 and best >= join_iou and best > si:   # two halves meeting at the plane (a back, a seat): one part across it
            two = (p, ps[best_j]) if support(p, P) >= support(ps[best_j], P) else (ps[best_j], p)
            jn = _join(two[0], d, ax=ax)
            if jn is None: jn = _join(two[1], d, ax=ax)
            if jn is not None:
                out.append(jn); done |= {i, best_j}; npair += 1; continue
        if best_j >= 0 and best >= pair_iou and best > si:
            if pair == "keep":                          # the part with more seen points on its surface stays, the other becomes its mirror image
                a = p if support(p, P) >= support(ps[best_j], P) else ps[best_j]
            else:
                a = _average(q, ps[best_j])             # the mirror of p and its partner, averaged
            jn = _join(a, d, ax=ax) if join else None          # two halves that (nearly) meet at the plane: one part
            if jn is None and strays(reflect(a, n, d)): out += [p, ps[best_j]]; done |= {i, best_j}; continue
            out += [jn] if jn is not None else [a, reflect(a, n, d)]; done |= {i, best_j}; npair += 1
        elif si >= self_iou:
            out.append(_average(p, q)); done.add(i); nself += 1
        else:
            out.append(p); done.add(i); lone.append(len(out) - 1)
    if add:
        import visibility
        top = visibility.top_map(P)
        for k in lone:
            if len(out) >= max_parts: break
            q = reflect(out[k], n, d)
            Xq = _inside_samples(q, 400, rng)
            if len(Xq) < 20: continue
            if (union_F(out, Xq) < 1.0).mean() >= covered: continue
            sq = np.sort(q.size)
            if rod_free and sq[2] >= 3.0 * sq[1]:           # a rod (leg, post): seen points inside its mirror image are the leg the fit missed, not a reason to refuse
                if _near_rod(q, out, rod_near): continue     # ... but a rod already standing there (a little off the mirror place) is that leg
            else:
                core = Primitive(size=q.size * deep, shape=q.shape, R=q.R, t=q.t, taper=q.taper)
                if (implicit(core, P) < 1.0).sum() >= deep_n: continue
            tq = top(Xq)
            if (np.isfinite(tq) & (Xq[:, 1] > tq + 0.02)).mean() > above: continue   # the camera saw that space empty from above
            if strays(q): continue
            out.append(q); nadd += 1
    if log is not None: log.update(pairs=npair, selfsym=nself, added=nadd)
    return out


def axis_plane(P, ax=2):
    """The best mirror plane of the points with normal along axis `ax` (in the object's frame): (d, score, asym),
    asym = |a - b| / (a + b) of the 1%/99% extents on either side."""
    tree = cKDTree(P); rng = np.random.default_rng(0)
    S = P[rng.choice(len(P), min(N_SUB, len(P)), replace=False)]; n = np.eye(3)[ax]
    lo, hi = np.quantile(S[:, ax], [0.1, 0.9])
    sc, d = max((_score(S, tree, n, d)[0], d) for d in np.arange(lo, hi + 1e-9, 0.01))
    for step in (0.005, 0.0025):
        sc, d = max((_score(S, tree, n, d + k * step)[0], d + k * step) for k in (-1, 0, 1))
    sc = _score(P, tree, n, d)[0]
    l1, h1 = np.quantile(P[:, ax], [0.01, 0.99]); a, b = h1 - d, d - l1
    return d, sc, (abs(a - b) / (a + b) if a > 0 and b > 0 else 1.0)
