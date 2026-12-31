"""Merge touching parts that together form one compact body into a single part (n6).

Why: the greedy boxes + refine often cover one compact body (a lamp's round base, a boat's hull, a cabinet's block)
with several lumps or overlapping strips; the network draws one part there.  The prune (budget.py) only removes
parts, it never replaces two parts by one.

How: for touching parts i, j (some sample within GROW of both), one part is fitted to the inside samples the two
cover: PCA frame of those samples, started as a box and as a cylinder along each principal axis; the start with the
best IoU (with the other parts kept) is refined alone (sqfit.refine_fast with only this part, on the samples the other
parts do not cover, surface term on the given points nearest i or j).  It replaces i and j when the objective
budget.prune uses, J = IoU - beta * Chamfer - lam * (number of parts), does not fall (the merge saves lam), the
Chamfer distance between the group's given points and the part(s) standing for them rises by <= ch_max, and the new
part holds >= `cover` of each old part (else it drops a piece, e.g. a sofa's arm, which the prune decides).
Greedy: the TOP pairs by unrefined IoU are refined, the best is taken, repeated while some pair passes.
Per-part inside masks and surface statistics are cached, so J of a candidate costs one new part.
"""
import numpy as np
import sqfit
import budget

GROW = 0.01        # parts touch when some sample lies within GROW (signed radial) of both
ITERS = 30         # single-part refine of a merged candidate
TOP = 2            # pairs refined per round
K_INIT = 0.6        # largest starting taper
E_MAX = 1.0         # exponents of a merged part are kept at or below this
FILL = 0.8          # a merged part must lie on labelled inside or on the old parts for this share of its weight
MIN_SEL = 20       # a pair needs this many inside samples


def _one(Q, k): return {kk: v[k:k + 1] for kk, v in Q.items()}


def _sr(X, C):
    """signed radial distance (K, n), with the taper when the parts have one."""
    if "k" in C: return sqfit.signed_radial(X, C["t"], C["R"], C["a"], C["e"], C["k"])
    return sqfit.signed_radial(X, C["t"], C["R"], C["a"], C["e"])


class _State:
    """Parts with cached per-part inside masks (on Xs) and surface stats (vs the given points)."""

    def __init__(self, Xs, ys, ws, P, lam, beta):
        self.Xs, self.y, self.ws, self.P, self.lam, self.beta = Xs, ys > 0.5, ws, P, lam, beta
        self.T = float((ws * self.y).sum())

    def part_cache(self, C):
        m = _sr(self.Xs, C)[0] <= -1e-4
        st = budget._surface_stats(C, self.P, n=800) if self.beta > 0 else None
        return m, st

    def iou(self, masks):
        u = np.any(masks, 0); I = float((self.ws * (u & self.y)).sum()); Wu = float((self.ws * u).sum())
        return I / max(self.T + Wu - I, 1e-12)

    def J(self, masks, stats):
        v = self.iou(masks) - self.lam * len(masks)
        if self.beta > 0:
            acc = np.array([s[0][0] for s in stats]); area = np.array([s[1][0] for s in stats]); D = np.array([s[2][0] for s in stats])
            v -= self.beta * 0.5 * ((area * acc).sum() / area.sum() + D.min(0).mean())
        return v


def _upright(V):
    """The frame V turned about the vertical so that one axis is exactly vertical (y up)."""
    j = int(np.argmax(np.abs(V[1, :])))
    h = V[:, (j + 1) % 3].copy(); h[1] = 0
    if np.linalg.norm(h) < 1e-6: h = V[:, (j + 2) % 3].copy(); h[1] = 0
    h /= np.linalg.norm(h); up = np.array([0.0, 1.0, 0.0])
    return np.stack([h, up, np.cross(h, up)], 1)


def _in_frame(Z, V, q=(1, 99)):
    L = Z @ V; lo, hi = np.percentile(L, q, axis=0)
    return V @ ((lo + hi) / 2), np.maximum((hi - lo) / 2, 0.01)


def _width95(samples):
    """Linear 95th percentile of each transverse coordinate, as in np.percentile."""
    x = np.abs(samples[:, :2]).T.copy()
    index = (x.shape[1] - 1) * 0.95
    lo = int(index)
    hi = min(lo + 1, x.shape[1] - 1)
    x.partition((lo, hi), axis=1)
    a, b = x[:, lo], x[:, hi]
    w = index - lo
    # NumPy interpolates from the closer endpoint to minimize roundoff.
    return a + (b - a) * w if w < 0.5 else b - (b - a) * (1.0 - w)


def _inits(Z, taper=False, frames=()):
    """Starts for one part over the samples Z: in the upright principal frame (one axis vertical) a box (local z the
    vertical) and a cylinder along each axis; in each extra frame (the group's largest part) a box."""
    out = []
    # Only the principal axes are needed. The extents are recomputed after the turn.
    if len(Z) < 4:
        axes = np.eye(3)
    else:
        axes = np.linalg.eigh(np.cov((Z - Z.mean(0)).T))[1][:, ::-1]
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
    V = _upright(axes)
    c, a = _in_frame(Z, V)
    for z in range(3):                                   # local z = axis z of the frame
        perm = [(z + 1) % 3, (z + 2) % 3, z]
        Vz = V[:, perm].copy()
        if np.linalg.det(Vz) < 0: Vz[:, 0] *= -1
        if z == 1: out.append((c, Vz, a[perm], np.array([0.1, 0.1])))
        out.append((c, Vz, a[perm] * [1.1, 1.1, 1.0], np.array([0.1, 1.0])))
    for R in frames:
        c, a = _in_frame(Z, R); out.append((c, R.copy(), a, np.array([0.1, 0.1])))
    res = []
    for c, V, a, e in out:
        C = dict(t=c[None], R=V[None], a=np.maximum(a, 1e-3)[None], e=e[None])
        if taper:                                         # start the taper from the samples' width in the top and bottom thirds
            L = (Z - c) @ V; k = np.zeros(2); a = C["a"][0].copy()
            top, bot = L[:, 2] > a[2] / 3, L[:, 2] < -a[2] / 3
            if top.sum() >= 10 and bot.sum() >= 10:
                for d, (rt, rb) in enumerate(zip(_width95(L[top]), _width95(L[bot]))):
                    if rt + rb > 1e-6: k[d] = np.clip((rt - rb) / (rt + rb), -K_INIT, K_INIT); a[d] = max(a[d], 1e-3)
            C["k"] = k[None]; C["a"] = a[None]
        res.append(C)
    return res


def _mask(X, C):
    """inside mask of one part (dict of (1, .) arrays) on X, the box test first."""
    xl = (X - C["t"][0]) @ C["R"][0]
    a = C["a"][0] if "k" not in C else C["a"][0] * np.array([1 + abs(C["k"][0][0]), 1 + abs(C["k"][0][1]), 1.0])
    m = (np.abs(xl) < a).all(1); out = np.zeros(len(X), bool)
    if m.any(): out[m] = _sr(X[m], C)[0] <= -1e-4
    return out


BEAM = 4           # groups kept per size in the search for groups to merge
MAX_GROUP = 5
QSTRIDE = 2        # the quick (unrefined) score uses every QSTRIDE-th sample


def _local_chamfer(stats, idx):
    """Chamfer of a set of parts against the given points `idx` (bool mask) they stand for: area-weighted accuracy of
    the parts' surfaces (vs all given points) and completeness of those points (vs the parts' surfaces), averaged."""
    acc = np.array([s[0][0] for s in stats]); area = np.array([s[1][0] for s in stats]); D = np.array([s[2][0] for s in stats])
    return 0.5 * ((area * acc).sum() / max(area.sum(), 1e-12) + (D.min(0)[idx].mean() if idx.any() else 0.0))


def merge_parts(Q, Xs, ys, ws, wfit, P, lam, beta, max_rounds=8, log=None, taper=None, ch_max=0.006, cover=0.6):
    """Q: dict t, R, a, e (and k, the taper) of the parts.  Xs, ys, ws: the refine sample, labels and IoU weights; wfit:
    the weights the refine uses (skin taken out).  P: the given points.  taper: refine_fast's taper arguments.
    -> merged Q (same keys)."""
    Q = {k: np.array(v, float).copy() for k, v in Q.items()}
    St = _State(Xs, ys, ws, P, lam, beta); y = St.y
    parts = [_one(Q, k) for k in range(len(Q["t"]))]; ids = list(range(len(parts))); nid = len(parts)
    cache = [St.part_cache(C) for C in parts]
    cur = St.J([c[0] for c in cache], [c[1] for c in cache])
    qi = np.arange(0, len(Xs), QSTRIDE); Xq, yq, wq = Xs[qi], y[qi], ws[qi]; Tq = float((wq * yq).sum())
    tried, rejected = {}, set()                                # keyed by frozensets of part ids
    for rnd in range(max_rounds):
        K = len(parts)
        if K < 2: break
        A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        Gm = _sr(Xs, A) <= GROW
        M = np.array([c[0] for c in cache]); Mq = M[:, qi]; cnt = Mq.sum(0); c0 = cnt > 0
        touch = np.array([[i != j and bool((Gm[i] & Gm[j]).any()) for j in range(K)] for i in range(K)])
        near = np.argmin(_sr(P, A), 0)
        I0 = float((wq * (c0 & yq)).sum()); W0 = float((wq * c0).sum())

        def quick(g):
            key = frozenset(ids[i] for i in g)
            if key in tried: return tried[key]
            gm = Mq[list(g)]; sel = M[list(g)].any(0) & y
            if sel.sum() < MIN_SEL: tried[key] = (-np.inf, None); return tried[key]
            rest = cnt - gm.sum(0) > 0                       # covered by a part outside the group
            best = (-np.inf, None)
            big = max(g, key=lambda r: float(ws[M[r]].sum()))
            for C in _inits(Xs[sel], "k" in Q, frames=[parts[big]["R"][0]]):
                mq = _mask(Xq, C)
                if min(float(wq[mq & gm[r]].sum()) / max(float(wq[gm[r]].sum()), 1e-12) for r in range(len(g))) < 0.5 * cover: continue
                u = rest | mq
                I = I0 + float((wq * (u & yq & ~c0)).sum()) - float((wq * (c0 & ~u & yq)).sum())
                W = W0 + float((wq * (u & ~c0)).sum()) - float((wq * (c0 & ~u)).sum())
                v = I / max(Tq + W - I, 1e-12) + lam * (len(g) - 1)
                if v > best[0]: best = (v, C)
            tried[key] = best; return best

        level = [(i, j) for i in range(K) for j in range(i + 1, K) if touch[i, j]]
        scored = {}
        for size in range(2, MAX_GROUP + 1):
            if not level: break
            vals = sorted(((quick(g)[0], g) for g in level), key=lambda x: -x[0])
            for v, g in vals:
                if np.isfinite(v) and frozenset(ids[i] for i in g) not in rejected: scored[g] = v
            nxt = set()
            for v, g in vals[:BEAM]:
                if not np.isfinite(v): continue
                for k in range(K):
                    if k not in g and touch[k, list(g)].any(): nxt.add(tuple(sorted(g + (k,))))
            level = list(nxt)
        if not scored: break
        order = sorted(scored, key=lambda g: -scored[g])[:TOP]
        win = None
        for g in order:
            C = tried[frozenset(ids[i] for i in g)][1]
            others = [k for k in range(K) if k not in g]
            free = ~M[others].any(0) if others else np.ones(len(Xs), bool)
            Sp = P[np.isin(near, g)]
            C = sqfit.refine_fast(Xs[free], ys[free], wfit[free], C, iters=ITERS, tau0=0.006, tau1=0.002,
                                  surf=Sp if len(Sp) else None, surf_w=8.0 if len(Sp) else 0.0, **(taper or {}))
            C["e"] = np.minimum(C["e"], E_MAX)                  # e > 1 pinches the part (star-shaped sections, cusps)
            mc = St.part_cache(C)
            gu = M[list(g)].any(0); wm = float(ws[mc[0]].sum())
            fill = float(ws[mc[0] & (y | gu)].sum()) / max(wm, 1e-12)   # share of the new part on labelled inside or the old parts
            v = St.J([cache[k][0] for k in others] + [mc[0]], [cache[k][1] for k in others] + [mc[1]])
            cov = min(float(ws[mc[0] & M[k]].sum()) / max(float(ws[M[k]].sum()), 1e-12) for k in g)
            idx = np.isin(near, g); dch = _local_chamfer([mc[1]], idx) - _local_chamfer([cache[k][1] for k in g], idx)
            if log is not None: log.append((rnd, g, round(float(v - cur), 4), round(float(dch), 4), round(cov, 2), round(fill, 2)))
            if v - cur > 0 and dch <= ch_max and cov >= cover and fill >= FILL and (win is None or v > win[0]): win = (v, others, C, mc, g)
            else: rejected.add(frozenset(ids[i] for i in g))
        if win is None: break
        v, others, C, mc, g = win
        parts = [parts[k] for k in others] + [C]; cache = [cache[k] for k in others] + [mc]; cur = v
        ids = [ids[k] for k in others] + [nid]; nid += 1
        if log is not None: log.append(("merged", rnd, g, v))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
