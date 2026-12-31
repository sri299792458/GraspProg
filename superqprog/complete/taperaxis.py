"""(n5) Choose, per part, the local axis its taper acts along.

The contract tapers a part along its local z only.  The first refine puts each box's local z on the axis nearest the
vertical (decompose.taper_axis), which suits lamp shades, car cabins and legs, but a horizontal body (a fuselage, a
hull, a rifle stock, a wing narrowing along its span) can then not taper along its length.  Here each part in turn,
with every other part held fixed, is re-fitted shortly with each of its three axes as the taper axis (the current one
being scored as it stands), on the samples and surface points around it; the axis whose short fit scores best on the
refine's own objective (soft IoU - overlap - surface term, on that neighbourhood) wins.
"""
import numpy as np
import sqfit

PERM = {0: [1, 2, 0], 1: [2, 0, 1]}     # cyclic re-labelling that brings local axis j to z (R stays a rotation)
TAU = 0.0025                            # temperature of the short fits (the held parts' soft inside values are computed once at it)


def _sub(P, idx):
    return {k: np.asarray(v)[idx] for k, v in P.items()}


def objective(X, y, w, P, S, tau=0.002, surf_w=8.0, delta=0.005, ov_w=0.2, wv=None):
    """The refine's objective at temperature tau, evaluated (no gradient) on samples X and surface points S."""
    s = sqfit.signed_radial(X, P["t"], P["R"], P["a"], P["e"], P.get("k"))
    o = sqfit._sig(-s / tau); oU = 1 - np.prod(1 - o, 0)
    I = (w * y * oU).sum(); U = max((w * (oU + y - y * oU)).sum(), 1e-12)
    wv = w if wv is None else wv
    ov = (wv * (o.sum(0) - oU)).sum() / max((wv * oU).sum(), 1e-12)
    val = I / U - ov_w * ov
    if S is not None and len(S):
        ss = sqfit.signed_radial(S, P["t"], P["R"], P["a"], P["e"], P.get("k")).min(0)
        b = np.abs(ss); val -= surf_w * np.where(b < delta, b * b / (2 * delta), b - delta / 2).mean() * len(S) / max(len(S), 1)
    return val


def objective_bg(X, y, w, p, S, bg, tau=TAU, surf_w=8.0, delta=0.005, ov_w=0.2, wv=None):
    """`objective` for one moving part p (dict of (1, ...) arrays) over the held parts' background bg (sqfit.background)."""
    s = sqfit.signed_radial(X, p["t"], p["R"], p["a"], p["e"], p.get("k"))[0]
    o = sqfit._sig(-s / tau); oU = 1 - np.exp(bg["lo"] + np.log(np.maximum(1 - o, 1e-7)))
    I = (w * y * oU).sum(); U = max((w * (oU + y - y * oU)).sum(), 1e-12)
    wv = w if wv is None else wv; SU = max((wv * oU).sum(), 1e-12)
    val = I / U - ov_w * (bg["s1"] + (wv * o).sum() - SU) / SU
    if len(S):
        ss = np.minimum(sqfit.signed_radial(S, p["t"], p["R"], p["a"], p["e"], p.get("k"))[0], bg["smin"])
        b = np.abs(ss); val -= surf_w * np.where(b < delta, b * b / (2 * delta), b - delta / 2).mean()
    return val


def _region(Z, p, grow=1.3, pad=0.03):
    a = p["a"] * np.array([1 + abs(p["k"][0]), 1 + abs(p["k"][1]), 1.0])
    xl = (Z - p["t"]) @ p["R"]
    return np.nonzero((np.abs(xl) < a * grow + pad).all(1))[0]


def choose(Xs, ys, ws, wv, P, surf, refine_kw, iters=30, margin=0.002, min_pts=50, min_share=0.01):
    """P: dict t, R, a, e, k (K parts).  Returns (new P, list of the parts whose taper axis changed).
    Tried for each part with at least `min_share` of the parts' summed box volume: every local axis at least as long as
    the current taper axis (a taper along a thin axis, e.g. across a leg, does not show).  The current part is scored as
    it stands (it is already fitted); a candidate must beat it by `margin`.  Only the parts whose boxes reach the
    part's neighbourhood take part in the short fit (held fixed)."""
    P = {k: np.array(v, float).copy() for k, v in P.items()}
    K = len(P["t"]); changed = []
    kw = dict(refine_kw); kw.update(iters=iters, tau0=TAU, tau1=TAU, taper=True)
    vol = np.prod(P["a"], 1); vol = vol / max(vol.sum(), 1e-12)
    ext = P["a"] * np.c_[1 + np.abs(P["k"]), np.ones(K)]                    # half-lengths with the taper's widening
    for i in range(K):
        cand = [j for j in (0, 1) if P["a"][i][j] >= P["a"][i][2]]
        if not cand or vol[i] < min_share: continue
        pi = _sub(P, i)
        idx = _region(Xs, pi)
        if len(idx) < min_pts: continue
        sidx = _region(surf, pi)
        X, y, w, v = Xs[idx], ys[idx], ws[idx], wv[idx]; S = surf[sidx]
        lo, hi = X.min(0), X.max(0)                                           # parts whose bounding sphere reaches the region
        r = np.linalg.norm(ext, axis=1)
        near = [k for k in range(K) if k == i or (np.all(P["t"][k] + r[k] > lo) and np.all(P["t"][k] - r[k] < hi))]
        Pn = _sub(P, near); ii = near.index(i)
        others = [k for k in range(len(near)) if k != ii]
        bg = sqfit.background(X, S, _sub(Pn, others), TAU, v)   # the held parts, computed once
        sc = dict(surf_w=kw.get("surf_w", 8.0), ov_w=kw.get("ov_w", 0.2), wv=v)
        cur = objective_bg(X, y, w, _sub(Pn, [ii]), S, bg, **sc)
        best = (cur + margin, None, None)
        for j in cand:
            Q = {k: v_.copy() for k, v_ in Pn.items()}
            p = PERM[j]; Q["R"][ii] = Q["R"][ii][:, p]; Q["a"][ii] = Q["a"][ii][p]
            em = float(np.mean(Q["e"][ii])); Q["e"][ii] = [em, em]; Q["k"][ii] = 0.0
            Q1 = sqfit.refine_fast(X, y, w, _sub(Q, [ii]), surf=S, w_ov=v, bg=bg, **kw)
            for k in Q: Q[k][ii] = Q1[k][0]
            val = objective_bg(X, y, w, Q1, S, bg, **sc)
            if val > best[0]: best = (val, j, Q)
        if best[1] is None: continue                 # the current axis stays: the part is left as it was
        changed.append(i)
        for k in P: P[k][i] = best[2][k][ii]
    return P, changed
