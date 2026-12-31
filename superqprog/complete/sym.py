"""Mirror-symmetric parts (n2; from the reference program's mirror.py, m1/m6 there).

Most objects are mirror-symmetric, and a decomposition whose two wings, legs or arms differ in shape, or that has one
of them only, looks wrong.  For each plane with normal along a world axis that maps the given points onto themselves
(score = share of the points away from the plane whose mirror image has a given point within TOL; >= MIN_SCORE):

- two parts that are each other's mirror image (on opposite sides, similar sizes, box IoU of one's mirror image with
  the other >= PAIR_IOU) become an exact mirror pair: the mean of the one and the other's mirror image, and its image;
- a part whose mirror image overlaps itself (IoU >= SELF_IOU) is made symmetric (mean of it and its image);
- a part with neither gets its mirror image added when that is not already covered by the parts (< COVERED of it)
  and the labels call >= LABEL_IN of it inside.

The result is kept only when its IoU against the labels (on the given samples) is not lower than before by more than
MAX_DROP.
"""
import numpy as np
from scipy.spatial import cKDTree
from primitive import Primitive, implicit

TOL, OFF = 0.02, 0.04
MIN_SCORE = 0.85
PAIR_IOU, SELF_IOU, SIMILAR, OFF_PLANE = 0.5, 0.7, 0.5, 0.25
COVERED, LABEL_IN = 0.5, 0.7
MAX_DROP = 0.01


def _score(P, tree, n, d, off=OFF, tol=TOL):
    s = P @ n - d
    m = np.abs(s) >= off
    if m.sum() < 50: return 0.0
    Q = P[m] - 2.0 * s[m, None] * n[None, :]
    dist, _ = tree.query(Q, distance_upper_bound=tol)
    return float(np.isfinite(dist).mean())


def axis_plane(P, ax, tree=None):
    """Best mirror plane with normal along world axis ax: (d, score)."""
    tree = cKDTree(P) if tree is None else tree
    S = P[np.random.default_rng(0).choice(len(P), min(800, len(P)), replace=False)]; n = np.eye(3)[ax]
    lo, hi = np.quantile(S[:, ax], [0.25, 0.75])
    c = 0.5 * (P[:, ax].min() + P[:, ax].max())
    cands = np.unique(np.concatenate([np.arange(lo, hi + 1e-9, 0.01), [c]]))
    sc, d = max((_score(S, tree, n, d), d) for d in cands)
    for step in (0.005, 0.0025, 0.001):
        sc, d = max((_score(S, tree, n, d + k * step), d + k * step) for k in (-1, 0, 1))
    for _ in range(6):                                  # n2: ICP-like: move the plane by half the median offset of matched mirror points
        sg = P @ n - d; m = np.abs(sg) >= OFF
        Q = P[m] - 2.0 * sg[m, None] * n[None, :]
        dist, j = tree.query(Q, distance_upper_bound=TOL)
        ok = np.isfinite(dist)
        if ok.sum() < 50: break
        d = d + 0.5 * float(np.median((P[j[ok]] - Q[ok]) @ n)) * np.sign(1.0)
    return d, _score(P, tree, n, d)


def reflect(p, n, d):
    """The mirror image of a part (no bend) about n.x = d: a proper rotation with local x flipped (taper unchanged)."""
    M = np.eye(3) - 2.0 * np.outer(n, n)
    t = p.t - 2.0 * (p.t @ n - d) * n
    return Primitive(size=p.size.copy(), shape=p.shape.copy(), R=M @ p.R @ np.diag([-1.0, 1.0, 1.0]), t=t, taper=p.taper.copy(), note=p.note)


def _inside_samples(p, m, rng):
    a = p.size * np.array([1 + abs(p.taper[0]), 1 + abs(p.taper[1]), 1.0])
    L = rng.uniform(-1, 1, (m * 4, 3)) * a
    X = L @ p.R.T + p.t
    return X[implicit(p, X) < 1.0][:m]


def _proj_rot(M):
    U, _, Vt = np.linalg.svd(M); R = U @ Vt
    if np.linalg.det(R) < 0: U[:, -1] *= -1; R = U @ Vt
    return R


import itertools
_SPERM = [np.diag(sg) @ np.eye(3)[list(pm)] for pm in itertools.permutations(range(3)) for sg in itertools.product((1, -1), repeat=3)
          if np.linalg.det(np.diag(sg) @ np.eye(3)[list(pm)]) > 0]          # the 24 rotations that permute and re-sign axes


def _align(p, q):
    """q expressed with its local axes permuted and re-signed (a rotation) to match p's as well as possible.
    Returns R, size, shape, taper of q that way.  The taper acts along local z: it is kept (negated if z flips) when
    q's z stays the z axis, else dropped; the exponents are swapped to the new z axis when it changes (e1 belongs to
    z, e2 to the x-y section) only if they are equal, else q's shape is replaced by p's."""
    best = None
    for S in _SPERM:
        sc = np.trace(p.R.T @ q.R @ S)
        if best is None or sc > best[0]: best = (sc, S)
    S = best[1]; A = np.abs(S)                         # new axis j = old axis i where A[i, j] = 1
    size = A.T @ q.size
    zold = int(np.argmax(A[:, 2]))
    if zold == 2: taper = q.taper * np.sign(S[2, 2]); shape = q.shape
    else: taper = np.zeros(2); shape = q.shape if abs(q.shape[0] - q.shape[1]) < 1e-6 else p.shape
    if zold == 2 and int(np.argmax(A[:, 0])) == 1: taper = taper[::-1]          # x and y swapped: their tapers too
    return q.R @ S, size, shape, taper


def _average(p, q, note):
    R2, a2, e2, k2 = _align(p, q)
    return Primitive(size=(p.size + a2) / 2, shape=(p.shape + e2) / 2, R=_proj_rot(p.R + R2), t=(p.t + q.t) / 2,
                     taper=(p.taper + k2) / 2, note=note)


def _box_iou(p, q, rng, m=300):
    X = np.concatenate([_inside_samples(p, m, rng), _inside_samples(q, m, rng)])
    if len(X) < 20: return 0.0
    a = implicit(p, X) < 1; b = implicit(q, X) < 1
    return float((a & b).sum() / max((a | b).sum(), 1))


def _extent(p, ax):
    return float(np.abs(p.R[ax, :]) @ (p.size * np.array([1 + abs(p.taper[0]), 1 + abs(p.taper[1]), 1.0])))


def symmetrize(prims, ax, d, label, max_parts=16, seed=2):
    n = np.eye(3)[ax]; rng = np.random.default_rng(seed)
    bent = [bool(np.any(np.abs(p.bend[0::2]) >= 1e-3)) for p in prims]
    ps = list(prims); done = set(); out = []; lone = []
    order = sorted(range(len(ps)), key=lambda i: -float(np.prod(ps[i].size)))
    for i in order:
        if i in done: continue
        p = ps[i]
        if bent[i]: out.append(p); done.add(i); continue
        q = reflect(p, n, d); si = _box_iou(p, q, rng)
        best_j, best = -1, 0.0
        for j in order:
            if j == i or j in done or bent[j]: continue
            op, oj = p.t[ax] - d, ps[j].t[ax] - d
            if op * oj >= 0 or min(abs(op), abs(oj)) < OFF_PLANE * max(_extent(p, ax), _extent(ps[j], ax)): continue
            sp, sj = np.sort(p.size), np.sort(ps[j].size)
            if np.any(np.minimum(sp, sj) < SIMILAR * np.maximum(sp, sj)): continue
            v = _box_iou(q, ps[j], rng)
            if v > best: best_j, best = j, v
        if best_j >= 0 and best >= PAIR_IOU and best > si:
            a = _average(q, ps[best_j], (ps[best_j].note + " +n2 mirror pair")[:200])
            out += [a, reflect(a, n, d)]; done |= {i, best_j}
        elif si >= SELF_IOU:
            out.append(_average(p, q, (p.note + " +n2 symmetric")[:200])); done.add(i)
        else:
            out.append(p); done.add(i); lone.append(len(out) - 1)
    for k in lone:
        if len(out) >= max_parts: break
        q = reflect(out[k], n, d)
        Xq = _inside_samples(q, 400, rng)
        if len(Xq) < 20: continue
        cov = np.min([implicit(o, Xq) for o in out], axis=0) < 1.0
        if cov.mean() >= COVERED: continue
        if label(Xq).mean() < LABEL_IN: continue
        q.note = (q.note + " +n2 mirror added")[:200]; out.append(q)
    return out


def _iou(prims, X, y):
    u = np.zeros(len(X), bool)
    for p in prims: u |= implicit(p, X) < 1.0
    return float((u & y).sum() / max((u | y).sum(), 1))


def apply(P, prims, label, X, y, refine=None, log=None):
    """All axis planes with score >= MIN_SCORE, best first; each step (followed by `refine`, parts -> parts, when given)
    kept when the labels' IoU on (X, y) does not drop by more than MAX_DROP."""
    P = np.asarray(P, float); tree = cKDTree(P)
    planes = sorted(((axis_plane(P, ax, tree), ax) for ax in range(3)), key=lambda r: -r[0][1])
    cur = list(prims); base = _iou(cur, X, y)
    for (d, sc), ax in planes:
        if log is not None: log.append((ax, round(d, 4), round(sc, 3)))
        if sc < MIN_SCORE: continue
        new = symmetrize(cur, ax, d, label)
        if not any(" +n2 " in p.note and p.note not in [c.note for c in cur] for p in new) and len(new) == len(cur): continue
        if refine is not None: new = refine(new)
        v = _iou(new, X, y)
        if v >= base - MAX_DROP: cur, base = new, v
    return cur
