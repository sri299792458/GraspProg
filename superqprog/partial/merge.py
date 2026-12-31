"""(m6) Merge touching parts into one box when one box does about as well.

The greedy and the refine often cover one simple piece of an object (a cabinet's body, a chair's back, a headboard)
with two to five parts at odd angles: each fits a corner of the labels, and together they look like a jumble where a
person sees one box.  budget.prune can only drop a part; it cannot replace two by one.  This step tries, for every
pair of parts that touch, one box over both (frames: either part's axes, or the principal axes of their joint
samples; faces placed on the labelled samples like the greedy's boxes, given all the other parts), and takes the
merge whose objective J is best, while J does not fall, J being budget.prune's: IoU on the fit sample - beta x the
expected Chamfer distance against the seen points - lam x the number of parts.  So a merge pays for itself when the
part it saves (lam) is worth more than what the single box loses.  Repeated until no merge is taken.
"""
import numpy as np
from scipy.spatial import cKDTree
import sqfit, budget, parts

BOX_E = 0.1
STATS = []      # (J of the parts, J of the plain one-part box) per call, for study
OUTS, OUT_D, OUT_MAX = [], 0.03, 0.12   # one_part: share of seen points farther than OUT_D outside the single part
PLAIN_E = ((0.5, 0.5), (1.0, 0.2), (0.2, 0.2))   # one_part: exponents of the plain parts that decide whether to refine (round, cushion, box)
SKIP = 0.35     # one_part: no refine when the plain box is this far behind
DEBUG = False


def _box_in_frame(Xs, ws, y, others, Z, R, r, pad=0.03, mu=0.25):
    """Best box in frame R around the samples Z: faces placed on the samples by coordinate ascent (parts._faces),
    Dinkelbach ratio r.  Value of a sample: + w if inside and not covered by the other parts, - r w if outside and not
    covered, - mu w if already covered."""
    Lz = Z @ R; lo0, hi0 = Lz.min(0), Lz.max(0)
    L = Xs @ R; sel = ((L > lo0 - pad) & (L < hi0 + pad)).all(1)
    Ls, w, yy, oo = L[sel], ws[sel], y[sel], others[sel]
    lo, hi = lo0.copy(), hi0.copy()
    for _ in range(3):
        val = np.where(yy & ~oo, w, 0.0) - r * np.where(~yy & ~oo, w, 0.0) - mu * np.where(oo, w, 0.0)
        lo, hi = parts._faces(Ls, val, lo, hi)
    if np.any(hi - lo <= 2e-3): return None
    return dict(t=R @ ((hi + lo) / 2), R=R.copy(), a=(hi - lo) / 2, e=np.array([BOX_E, BOX_E]), k=np.zeros(2))


def _pca(Z):
    C = np.cov((Z - Z.mean(0)).T); ev, V = np.linalg.eigh(C); V = V[:, ::-1].copy()
    if np.linalg.det(V) < 0: V[:, 2] *= -1
    return V


def _upright(R):
    """The frame R turned about y so that one axis is vertical (the axis of R nearest the vertical made exactly so)."""
    j = int(np.argmax(np.abs(R[1, :])))
    h = R[:, (j + 1) % 3].copy(); h[1] = 0
    if np.linalg.norm(h) < 1e-6: h = R[:, (j + 2) % 3].copy(); h[1] = 0
    h /= np.linalg.norm(h); up = np.array([0.0, 1.0, 0.0]); V = np.stack([h, up, np.cross(h, up)], 1)
    return V


def merge(Xs, ys, ws, S, lam, beta, pts, gap=0.02, max_rounds=8, mu=0.25, fill=0.7, cover=0.5, top=4):
    """-> (S after the merges, number of merges).  S: dict t, R, a, e, k (as budget.prune).
    A merged box must be mostly inside (>= `fill` of its sample weight labelled inside or in one of the two parts) and
    hold most of each of the two parts (>= `cover` of each one's weight; else it is a removal, which the prune decides): a box over a leg and a back, which spans empty space, is not a merge."""
    S = {k: np.array(v, float).copy() for k, v in S.items()}
    if "k" not in S: S["k"] = np.zeros((len(S["t"]), 2))
    y = ys > 0.5; T = float((ws * y).sum()); n_merged = 0
    if len(S["t"]) < 2: return S, 0
    M = sqfit.signed_radial(Xs, S["t"], S["R"], S["a"], S["e"], S["k"]) <= -1e-4
    if beta > 0: acc, area, D = budget._surface_stats(S, pts)
    Mp = sqfit.signed_radial(pts, S["t"], S["R"], S["a"], S["e"], S["k"]) <= 0.01      # seen points on or in each part
    ids = list(range(len(S["t"]))); nid = len(ids); cache = {}                           # boxes of a pair are kept while both parts stay

    def J(Mk, acc_, area_, D_, chamfer=True):
        c = Mk.sum(0); u = c >= 1; I = float((ws * (u & y)).sum()); Wu = float((ws * u).sum())
        v = I / max(T + Wu - I, 1e-12) - lam * len(Mk)
        if chamfer and beta > 0: v -= beta * 0.5 * ((area_ * acc_).sum() / area_.sum() + D_.min(0).mean())
        return v

    for _ in range(max_rounds):
        K = len(S["t"])
        if K < 2: break
        cur = J(M, acc, area, D) if beta > 0 else J(M, None, None, None)
        trees = [cKDTree(Xs[M[i]][:3000]) if M[i].sum() >= 5 else None for i in range(K)]
        best = (cur + 1e-9, None); cands = []
        chamfer_now = (J(M, None, None, None, chamfer=False) - cur) if beta > 0 else 0.0   # the current Chamfer penalty (>= 0)
        for i in range(K):
            for j in range(i + 1, K):
                if trees[i] is None or trees[j] is None: continue
                d, _ = trees[j].query(Xs[M[i]][:3000], distance_upper_bound=gap)
                if not np.isfinite(d).any(): continue
                both = M[i] | M[j]
                keep = [k for k in range(K) if k not in (i, j)]
                key = (ids[i], ids[j])
                if key not in cache:
                    Z = Xs[both]; others = M[keep].any(0) if keep else np.zeros(len(Xs), bool)
                    c = M[keep].sum(0) if keep else np.zeros(len(Xs))
                    u = (c >= 1) | both; I = float((ws * (u & y)).sum()); r = I / max(T + float((ws * u).sum()) - I, 1e-12)
                    frames = [S["R"][i], S["R"][j], _upright(_pca(Z))]
                    Pij = pts[Mp[i] | Mp[j]]
                    if len(Pij) >= 20: frames += [_pca(Pij), _upright(_pca(Pij))]
                    cache[key] = []
                    for R in frames:
                        p = _box_in_frame(Xs, ws, y, others, Z, R, r, mu=mu)
                        if p is None: continue
                        m = sqfit.signed_radial(Xs, p["t"][None], p["R"][None], p["a"][None], p["e"][None])[0] <= -1e-4
                        wm = float(ws[m].sum())
                        if (wm <= 0 or float(ws[m & (both | y)].sum()) < fill * wm): continue
                        if min(float(ws[m & M[q]].sum()) / max(float(ws[M[q]].sum()), 1e-12) for q in (i, j)) < cover: continue
                        cache[key].append((p, m))
                for p, m in cache[key]:
                    Mn = np.concatenate([M[keep], m[None]])
                    cands.append((J(Mn, None, None, None, chamfer=False), i, j, p, m, keep))
        cands.sort(key=lambda c_: -c_[0]); seen = set()
        cands = [c_ for c_ in cands if (c_[1], c_[2]) not in seen and not seen.add((c_[1], c_[2]))]   # the best frame of each pair
        for vi, i, j, p, m, keep in cands[:top]:                  # the Chamfer term (costly) only for the best few by IoU
            if vi - chamfer_now < best[0] - 0.05: break
            Mn = np.concatenate([M[keep], m[None]])
            if beta > 0:
                Sp = {k_: np.asarray(v_)[None] for k_, v_ in p.items()}
                a1, ar1, D1 = budget._surface_stats(Sp, pts)
                v = J(Mn, np.concatenate([acc[keep], a1]), np.concatenate([area[keep], ar1]), np.concatenate([D[keep], D1]))
            else: v = vi
            if DEBUG: print('   cand', i, j, round(v - cur, 4))
            if v > best[0]: best = (v, (i, j, p, m, (a1, ar1, D1) if beta > 0 else None))
        if best[1] is None: break
        i, j, p, m, st = best[1]; keep = [k for k in range(len(S["t"])) if k not in (i, j)]
        S = {k_: np.concatenate([np.asarray(S[k_])[keep], np.asarray(p[k_])[None]]) for k_ in ("t", "R", "a", "e", "k")}
        M = np.concatenate([M[keep], m[None]])
        Mp = np.concatenate([Mp[keep], Mp[i:i + 1] | Mp[j:j + 1]])
        ids = [ids[k] for k in keep] + [nid]; nid += 1
        if beta > 0: acc, area, D = np.concatenate([acc[keep], st[0]]), np.concatenate([area[keep], st[1]]), np.concatenate([D[keep], st[2]])
        n_merged += 1
        if DEBUG: print('merge', i, j, 'J', round(cur, 4), '->', round(best[0], 4), 'a', np.round(p['a'], 3))
    return S, n_merged


def one_part(Xs, ys, ws, S, lam, beta, pts, refine, starts=((0.2, 0.2), (1.0, 0.2), (1.6, 0.2))):
    """(m6) Can ONE part describe the object about as well as all of S?  Candidates: a box over the labelled inside
    samples in their principal frame (local z = the thinnest axis, so e1 shapes the profile across it: e1 near 2 is a
    cushion, thick in the middle and thin at the rim), one per start exponents, each refined alone by `refine(S1)`.
    -> (S1 or None, J of S1, J of S) with J the prune's objective."""
    y = ys > 0.5
    if y.sum() < 50 or len(S["t"]) < 2: return None, 0.0, 0.0
    T = float((ws * y).sum())

    def J(Sx, chamfer=True):
        M = sqfit.signed_radial(Xs, Sx["t"], Sx["R"], Sx["a"], Sx["e"], Sx.get("k")) <= -1e-4
        u = M.any(0); I = float((ws * (u & y)).sum()); Wu = float((ws * u).sum())
        v = I / max(T + Wu - I, 1e-12) - lam * len(Sx["t"])
        if chamfer and beta > 0:
            acc, area, D = budget._surface_stats(Sx, pts)
            v -= beta * 0.5 * ((area * acc).sum() / area.sum() + D.min(0).mean())
        return v

    J0 = J(S); boxes = []
    for Z, wz in ((Xs[y], ws[y]), (pts, np.ones(len(pts)))):   # the labelled inside, or the seen points themselves (labels with a stray lobe)
        c = (Z * wz[:, None]).sum(0) / wz.sum()
        C = np.cov((Z - c).T, aweights=wz); ev, V = np.linalg.eigh(C)          # ascending: V[:, 0] the thinnest axis
        V = np.stack([V[:, 2], V[:, 1], V[:, 0]], 1)
        if np.linalg.det(V) < 0: V[:, 1] *= -1
        for R in (V, _upright(V)):
            L = (Z - c) @ R; lo, hi = np.quantile(L, 0.01, axis=0), np.quantile(L, 0.99, axis=0)
            a = np.maximum((hi - lo) / 2, 1e-3)
            if R is not V:                                     # upright frame: put the thinnest axis on local z
                o = np.argsort(-a); R = R[:, o]; a = a[o]; lo = lo[o]; hi = hi[o]
                if np.linalg.det(R) < 0: R[:, 1] *= -1
            t = c + R @ ((hi + lo) / 2)
            for pe in PLAIN_E:
                Sb = dict(t=t[None], R=R[None], a=a[None], e=np.array([pe]), k=np.zeros((1, 2)))
                boxes.append((J(Sb, chamfer=False), Sb))
    jb, Sb = max(boxes, key=lambda b: b[0])                # the best frame and shape of the plain (unrefined) part, by IoU
    jb = J(Sb)                                             # and its full J (with the Chamfer term)
    STATS.append((J0, jb))
    if jb < J0 - SKIP: return None, jb, J0                 # far behind: one part will not catch up in the refine
    best = (None, -np.inf)
    for e in starts:
        S1 = refine(dict(Sb, e=np.array([e])))
        v = J(S1)
        if v > best[1]: best = (S1, v)
    if best[0] is not None:
        d = sqfit.signed_radial(pts, best[0]["t"], best[0]["R"], best[0]["a"], best[0]["e"], best[0].get("k"))[0]
        OUTS.append(float((d > OUT_D).mean()))
        if OUT_MAX is not None and OUTS[-1] > OUT_MAX: return None, best[1], J0   # seen surfaces well outside the single part: it misses a piece
    return best[0], best[1], J0


def objective(Xs, ys, ws, S, lam, beta, pts):
    """The prune's J of the parts S: IoU on the fit sample - beta x expected Chamfer vs pts - lam x parts."""
    y = ys > 0.5; T = float((ws * y).sum())
    M = sqfit.signed_radial(Xs, S["t"], S["R"], S["a"], S["e"], S.get("k")) <= -1e-4
    u = M.any(0); I = float((ws * (u & y)).sum()); Wu = float((ws * u).sum())
    v = I / max(T + Wu - I, 1e-12) - lam * len(S["t"])
    if beta > 0:
        acc, area, D = budget._surface_stats(S, pts)
        v -= beta * 0.5 * ((area * acc).sum() / area.sum() + D.min(0).mean())
    return v, M


def refit_prune(Xs, ys, ws, S, lam, beta, pts, refine, tries=3):
    """(m6) Drop a part and let the others, refined briefly (`refine(S)`), grow into its place; keep the result when
    its J beats the current J.  The part tried is the one whose plain removal costs least.  -> (S, parts removed)."""
    S = {k: np.array(v, float) for k, v in S.items()}; removed = 0
    if len(S["t"]) < 2: return S, 0
    cur, M = objective(Xs, ys, ws, S, lam, beta, pts)
    y = ys > 0.5; T = float((ws * y).sum())
    for _ in range(tries):
        K = len(S["t"])
        if K < 2: break
        c = M.sum(0); best = (-np.inf, -1)
        for i in range(K):
            u = (c - M[i]) >= 1; I = float((ws * (u & y)).sum()); v = I / max(T + float((ws * u).sum()) - I, 1e-12)
            if v > best[0]: best = (v, i)
        i = best[1]; keep = [k for k in range(K) if k != i]
        S2 = refine({k: np.asarray(v)[keep] for k, v in S.items()})
        v2, M2 = objective(Xs, ys, ws, S2, lam, beta, pts)
        if DEBUG: print('refit drop', i, 'J', round(cur, 4), '->', round(v2, 4))
        if v2 <= cur: break
        S, M, cur = S2, M2, v2; removed += 1
    return S, removed


def cap_slab_taper(prims, thin=0.35, k_cap=0.3, e1_cap=None):
    """(m6) A thin part (smallest half-length < `thin` x the middle one) tapered strongly along one of its two wide axes
    is a roof or a wedge (an arched headboard drawn as a tent).  That taper is capped at `k_cap`; the taper of the thin
    axis (a slab thicker at its foot) is left alone.  Taper acts on local x (k[0]) and y (k[1]) along local z."""
    out = []
    for p in prims:
        a = np.asarray(p.size, float); o = np.argsort(a); k = np.array(p.taper, float)
        if a[o[0]] < thin * a[o[1]] and o[0] != 2:          # z (the taper's axis) lies in the slab's plane: a headboard, not a bevelled board
            for ax in (0, 1):
                if ax != o[0] and abs(k[ax]) > k_cap: k[ax] = np.sign(k[ax]) * k_cap
        e = np.array(p.shape, float)
        if e1_cap is not None and a[o[0]] < thin * a[o[1]] and o[0] != 2 and e[0] > e1_cap: e[0] = e1_cap   # an upright panel's outline: a rounded rectangle, not an oval disc
        if np.any(k != p.taper) or np.any(e != p.shape):
            p = type(p)(size=p.size, shape=e, R=p.R, t=p.t, taper=k, bend=p.bend, note=(p.note + "; m6 taper capped")[:200])
        out.append(p)
    return out


def round_parts(prims, P, min_pts=80, tol_rel=0.08, tol_min=0.006, inl_min=0.6, rel90=0.12, arc_min=0.5, r_min=0.03,
                r_max=0.45, grow=1.5, seed=0, tries=200):
    """(m6) A round body seen from one side (vase, lamp base, round pouf) comes out as a slab or a lumpy box, flat on the
    unseen side.  For each upright part (local z vertical, not bent) the seen points on it (F < 1.4, the middle 80% of
    its height) are fitted with a vertical cone (circle in the horizontal plane, radius linear in height; RANSAC, then
    Gauss-Newton as rings.py).  When >= `inl_min` of them lie on it, the 90% residual is < `rel90` x r and the seen arc
    is >= `arc_min` x pi, the part becomes round on that circle: e2 = 1, half-widths = the radius at its centre height,
    taper from the cone's slope, centre on the axis; its height and e1 are kept."""
    from primitive import implicit
    import rings
    rng = np.random.default_rng(seed); out = []
    for p in prims:
        q = p
        try:
            R = np.asarray(p.R, float); a = np.asarray(p.size, float)
            j = int(np.argmax(np.abs(R[1, :]))); hz = [i for i in range(3) if i != j]
            if np.any(np.abs(np.asarray(p.bend)[0::2]) >= 1e-3) or abs(R[1, j]) < 0.97 or min(a[hz]) < r_min * 0.5 \
                    or (j != 2 and np.abs(p.taper).max() > 0.2):
                out.append(p); continue
            L = (P - p.t) @ R
            m = (implicit(p, P) < 1.4) & (np.abs(L[:, j]) < 0.8 * a[j])
            if m.sum() < min_pts: out.append(p); continue
            Z = P[m]; Q = Z[:, [0, 2]]; y = Z[:, 1]
            best = (0, None)
            for _ in range(tries):
                f = rings._circle3(Q[rng.choice(len(Q), 3, replace=False)])
                if f is None or not (r_min <= f[1] <= r_max): continue
                tol = max(tol_min, tol_rel * f[1]); n = int((np.abs(np.linalg.norm(Q - f[0], axis=1) - f[1]) < tol).sum())
                if n > best[0]: best = (n, f)
            if best[1] is None: out.append(p); continue
            c, r = best[1]; tol = max(tol_min, tol_rel * r)
            inl = np.abs(np.linalg.norm(Q - c, axis=1) - r) < tol
            c, r0, s, ym = rings._cone_fit(Q[inl], y[inl], c, r, 0.0)
            res = np.abs(np.linalg.norm(Q - c, axis=1) - (r0 + s * (y - ym)))
            tol = max(tol_min, tol_rel * r0); inl = res < tol
            ang = np.sort(np.arctan2(Q[inl, 1] - c[1], Q[inl, 0] - c[0]))
            gap = np.max(np.diff(np.r_[ang, ang[0] + 2 * np.pi])) if len(ang) > 2 else 2 * np.pi
            arc = (2 * np.pi - gap) / np.pi
            rc = r0 + s * (p.t[1] - ym)
            ok = (inl.mean() >= inl_min and np.quantile(res, 0.9) < rel90 * r0 and arc >= arc_min and r_min <= rc <= r_max
                  and rc <= grow * max(a[hz]))
            if DEBUG: print('round', np.round(a, 3), 'inl %.2f r90/r %.3f arc %.2f r %.3f' % (inl.mean(), np.quantile(res, 0.9) / max(r0, 1e-9), arc, rc), ok)
            if ok:
                sg = np.sign(R[1, j]); ez = np.array([0.0, sg, 0.0]); ex = np.array([1.0, 0.0, 0.0]); ey = np.cross(ez, ex)
                Rn = np.stack([ex, ey, ez], 1)
                k = float(np.clip(s * a[j] * sg / max(rc, 1e-6), -0.6, 0.6))
                q = type(p)(size=np.array([rc, rc, a[j]]), shape=np.array([p.shape[0] if j == 2 else 0.2, 1.0]), R=Rn, t=np.array([c[0], p.t[1], c[1]]),
                            taper=np.array([k, k]), note=(p.note + "; m6 round")[:200])
        except Exception:
            q = p
        out.append(q)
    return out


def redundant(prims, P, label, fixed=0, near=1.3, covered=0.8, inside=0.3, covered2=0.5, inside2=0.15, n=3000, rod=3.0, seed=0):
    """(m6) Parts made redundant by later steps (a disc left on the floor where a stretcher rod now runs, a slab under
    a rod pair): a part (not a rod, not one of the last `fixed` ring parts) whose seen points (F < `near`) lie >=
    `covered` on or in other parts, and whose own volume beyond the other parts is < `inside` labelled inside (or
    `covered2` and `inside2`: nearly empty), is dropped.  One at a time, the most redundant first.  -> list of parts."""
    from primitive import implicit
    prims = list(prims); rng = np.random.default_rng(seed); m = len(prims) - fixed
    while m > 1:
        F = np.array([implicit(p, P) for p in prims])
        best = None
        for i in range(m):
            p = prims[i]; s = np.sort(p.size)
            if s[2] >= rod * s[1]: continue
            own = F[i] < near
            if own.sum() < 5: continue
            others = np.delete(F, i, axis=0).min(0) < near if len(prims) > 1 else np.zeros(len(P), bool)
            cov = float((own & others).sum() / own.sum())
            if DEBUG: print("  red cov", i, np.round(p.size, 3), round(cov, 2), int(own.sum()))
            if cov < min(covered, covered2): continue
            ext = p.size * np.array([1 + abs(p.taper[0]), 1 + abs(p.taper[1]), 1.0])
            X = (rng.uniform(-1, 1, (n, 3)) * ext) @ p.R.T + p.t
            X = X[implicit(p, X) < 1]
            if len(X) < 20: continue
            o = np.zeros(len(X), bool)
            for j, q in enumerate(prims):
                if j != i: o |= implicit(q, X) < 1
            X = X[~o]
            share = float(np.mean(label(X))) if len(X) else 0.0
            if DEBUG: print('redundant?', i, np.round(p.size, 3), 'cov %.2f inside %.2f' % (cov, share))
            ok = (cov >= covered and share < inside) or (cov >= covered2 and share < inside2)
            if ok and (best is None or share < best[0]): best = (share, i)
        if best is None: break
        prims.pop(best[1]); m -= 1
    return prims


def stack_posts(prims, P, fixed=0, wmax=0.06, up=0.98, gap=0.02, near=1.3, hold=0.8, rmin=0.006, grow=1.3):
    """(m6) A narrow upright member (lamp stem, pedestal) often ends up as 2-3 thin pieces side by side or stacked with
    offsets.  Narrow upright parts (an axis within acos(`up`) of the vertical, both other half-widths < `wmax`, at
    least as tall as wide; not the last `fixed` parts) that overlap in plan (centres closer than the sum of their widths +
    `gap`) and touch in height (gap < `gap`) are grouped; a group of >= 2 becomes one upright round post through the
    seen points they held (F < `near`; legs.py rods excluded; within ~11 deg of plumb; the post may be at most `grow` x the widest piece): axis at the median of those points seen from above, radius their 90% quantile
    distance from it, height the pieces' joint extent; taken only if the post holds >= `hold` of those points."""
    from primitive import implicit, Primitive
    n = len(prims) - fixed
    info = []
    for i in range(n):
        p = prims[i]; R = np.asarray(p.R); a = np.asarray(p.size, float)
        j = int(np.argmax(np.abs(R[1, :]))); hz = [k for k in range(3) if k != j]
        if abs(R[1, j]) < up or np.any(np.abs(np.asarray(p.bend)[0::2]) >= 1e-3) or p.note.startswith('m4'): continue   # plumb pieces only; legs.py rods are legs
        k = np.abs(np.asarray(p.taper, float)).max() if j == 2 else 0.0
        w = float(max(a[hz])) * (1 + k)
        if w >= wmax or a[j] < w: continue
        info.append((i, w, float(p.t[1] - a[j]), float(p.t[1] + a[j]), np.asarray(p.t, float)[[0, 2]]))
    if DEBUG: print('stack cand', [(i, round(w, 3), round(y0, 2), round(y1, 2), np.round(c, 2)) for i, w, y0, y1, c in info])
    if len(info) < 2: return prims, 0
    par = list(range(len(info)))
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for u in range(len(info)):
        for v in range(u + 1, len(info)):
            a_, b_ = info[u], info[v]
            if np.linalg.norm(a_[4] - b_[4]) < a_[1] + b_[1] + gap and min(a_[3], b_[3]) - max(a_[2], b_[2]) > -gap:
                par[find(u)] = find(v)
    groups = {}
    for u in range(len(info)): groups.setdefault(find(u), []).append(u)
    drop, add = set(), []
    for g in groups.values():
        if len(g) < 2: continue
        idx = [info[u][0] for u in g]
        own = np.zeros(len(P), bool)
        for i in idx: own |= implicit(prims[i], P) < near
        if own.sum() < 10: continue
        Z = P[own]; c = np.median(Z[:, [0, 2]], axis=0)
        r = float(np.quantile(np.linalg.norm(Z[:, [0, 2]] - c, axis=1), 0.9))
        if r > grow * max(info[u][1] for u in g): continue          # the pieces stand apart (splayed or paired legs): not one post
        r = max(r, rmin)
        y0 = min(info[u][2] for u in g); y1 = max(info[u][3] for u in g)
        R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])   # local z = world y (proper rotation)
        q = Primitive(size=np.array([r, r, (y1 - y0) / 2]), shape=np.array([0.2, 1.0]), R=R, t=np.array([c[0], (y0 + y1) / 2, c[1]]), note="m6 stacked post")
        if DEBUG: print('stack try', idx, int(own.sum()), 'r %.3f hold %.2f' % (r, float((implicit(q, Z) < near).mean())))
        if float((implicit(q, Z) < near).mean()) < hold: continue
        if DEBUG: print("stack post", idx, 'r %.3f h %.3f' % (r, (y1 - y0) / 2))
        drop |= set(idx); add.append(q)
    if not add: return prims, 0
    keep = [p for i, p in enumerate(prims[:n]) if i not in drop]
    return keep + add + list(prims[n:]), len(add)
