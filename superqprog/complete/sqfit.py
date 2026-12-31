"""Fit a union of superquadrics to an inside/outside sample of a volume.

The target is a set of sample points X (n, 3) with labels y (n,) in {0, 1} (1 = inside the object) and optional weights
w (n,).  The parts are refined together to maximise a soft version of the IoU between their union and the inside
points.  The analytic gradients use compiled loops for tapered fits.

A part is stored as arrays: t (3,) centre, R (3, 3) local -> object rotation, a (3,) half-lengths, e (2,) exponents.
"""
import numpy as np

USE_CUDA = False
E_MIN, E_MAX = 0.1, 1.9
A_MIN = 1e-3


def _rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def signed_radial(X, t, R, a, e, k=None):
    """Signed radial distance of points X (n, 3) to the K parts: (K, n); negative inside.  Same quantity as the
    scorer's r0 * (1 - F^(-e1/2)).  k: optional tapers (K, 2) (then the distance of the un-tapered point)."""
    if k is None or not np.any(k): return _forward(X, t, R, a, e)[0]
    n = len(X); one = lambda v, i: np.broadcast_to(v[i], (n,) + v[i].shape)
    return np.stack([_pairs_forward(X, one(t, i), one(R, i), one(a, i), one(e, i), one(k, i))[0] for i in range(len(t))])


def _forward(X, t, R, a, e):
    """s (K, n) signed radial distance and a cache for _backward."""
    xl = np.einsum("nj,kji->kin", X, R) - np.einsum("kj,kji->ki", t, R)[:, :, None]      # (K,3,n) local coords
    lnu = np.log(np.maximum(np.abs(xl), 1e-9)) - np.log(a)[:, :, None]                   # (K,3,n)
    e1 = e[:, 0][:, None]; e2 = e[:, 1][:, None]
    ux = np.exp(lnu[:, 0] * (2 / e2)); uy = np.exp(lnu[:, 1] * (2 / e2)); A = np.maximum(ux + uy, 1e-30)
    lnA = np.log(A); Ae = np.exp(lnA * (e2 / e1)); wz = np.exp(lnu[:, 2] * (2 / e1))
    F = np.maximum(Ae + wz, 1e-30); lnF = np.log(F); f = np.exp(lnF * (-e1 / 2))
    r0 = np.maximum(np.sqrt((xl * xl).sum(1)), 1e-12)
    s = r0 * (1 - f)
    return s, (xl, lnu, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2)


def _backward(g, cache, R, a):
    """Given g = d obj / d s (K, n), the gradient wrt t, rotation increment w, log a, e."""
    xl, lnu, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2 = cache
    gs = g * r0                                    # s = r0 (1 - f)
    gF = gs * (e1 / 2) * f / F                     # ds/dF = r0 (e1/2) F^(-e1/2-1)
    # dF/dlnu_x = (2/e1) Ae/A * ux ; dF/dlnu_y similarly ; dF/dlnu_z = (2/e1) wz
    c = gF * (2 / e1); cA = c * Ae / A
    gl = np.stack([cA * ux, cA * uy, c * wz], 1)   # d obj / d ln u   (K,3,n)
    sgx = np.where(xl >= 0, 1.0, -1.0); ax = np.maximum(np.abs(xl), 1e-9)
    gx = gl * sgx / ax + (g * (1 - f) / r0)[:, None, :] * xl          # d obj / d xl  (K,3,n)
    Gxl = gx.sum(2)                                                    # (K,3)
    Gt = -np.einsum("kij,kj->ki", R, Gxl)
    Gw = np.cross(gx, xl, axis=1).sum(2)
    Gla = -gl.sum(2)
    # exponents
    dAe_de1 = Ae * lnA * (-e2 / e1 ** 2)
    dwz_de1 = wz * lnu[:, 2] * (-2 / e1 ** 2)
    dA_de2 = (ux * lnu[:, 0] + uy * lnu[:, 1]) * (-2 / e2 ** 2)
    dAe_de2 = Ae * (lnA / e1 + (e2 / e1) * dA_de2 / A)
    # f = F^(-e1/2): df/de1 = f (-lnF/2) + df/dF dF/de1 ; s = r0(1-f) -> ds/de = -r0 df/de
    Ge1 = (gs * (f * 0.5 * lnF) + gF * (dAe_de1 + dwz_de1)).sum(1)
    Ge2 = (gF * dAe_de2).sum(1)
    return dict(t=Gt, w=Gw, la=Gla, e=np.stack([Ge1, Ge2], 1))


def _sig(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def surface_term(S, P, delta=0.005, margin=0.03, absolute=False):
    """Mean Huber penalty of the union's signed radial distance at the object's surface points S (m, 3): the true
    surface passes through them, so the boundary of the union should too.  Returns (value, grads dict wrt the same
    variables as soft_iou_grad).  Each point is charged to the part nearest it (smallest signed distance); points
    outside every part's grown box are skipped.
    absolute=True: instead the distance to the nearest part SURFACE, min_k |s_k| (the scorer's Chamfer completeness
    measures each given point against every part's whole surface)."""
    K, m = len(P["t"]), len(S)
    best = np.full(m, np.inf); arg = np.full(m, -1); subs = []
    for k in range(K):
        xl = (S - P["t"][k]) @ P["R"][k]
        idx = np.nonzero((np.abs(xl) < P["a"][k] * 1.05 + margin).all(1))[0]
        sl = slice(k, k + 1)
        sk, cache = _forward(S[idx], P["t"][sl], P["R"][sl], P["a"][sl], P["e"][sl]); sk = sk[0]
        key_ = np.abs(sk) if absolute else sk
        cur = np.abs(best[idx]) if absolute else best[idx]
        better = key_ < cur; best[idx[better]] = sk[better]; arg[idx[better]] = k
        subs.append((idx, sk, cache))
    ok = arg >= 0; b = best[ok]
    rho = np.where(np.abs(b) < delta, b * b / (2 * delta), np.abs(b) - delta / 2)
    val = rho.sum() / max(m, 1)
    G = dict(t=np.zeros((K, 3)), w=np.zeros((K, 3)), la=np.zeros((K, 3)), e=np.zeros((K, 2)))
    for k, (idx, sk, cache) in enumerate(subs):
        mine = arg[idx] == k
        if not mine.any(): continue
        g = np.where(mine, np.clip(sk / delta, -1, 1), 0.0) / max(m, 1)
        Gk = _backward(g[None, :], cache, P["R"][slice(k, k + 1)], P["a"][slice(k, k + 1)])
        for key in G: G[key][k] = Gk[key][0]
    return val, G


def soft_iou_grad(X, y, w, P, tau, margin=None, ov_w=0.0, w_ov=None):
    """Soft IoU of the union of parts P (dict t, R, a, e) with labels y.  Returns (iou, grads dict).
    Each part is evaluated only on the points within its box grown by `margin` (default 6 tau); elsewhere its soft
    inside value is taken as 0.
    ov_w > 0: the gradient is that of iou - ov_w * soft overlap, soft overlap = sum w_ov (sum_k o_k - o_union) /
    sum w_ov o_union (the scorer's overlap: share of the union lying in two or more parts); w_ov defaults to w."""
    K, n = len(P["t"]), len(X)
    margin = 6 * tau if margin is None else margin
    lo = np.zeros(n); subs = []
    for k in range(K):
        xl = (X - P["t"][k]) @ P["R"][k]
        idx = np.nonzero((np.abs(xl) < P["a"][k] * 1.05 + margin).all(1))[0]
        sl = slice(k, k + 1)
        s, cache = _forward(X[idx], P["t"][sl], P["R"][sl], P["a"][sl], P["e"][sl])
        o = _sig(-s[0] / tau); om = np.maximum(1 - o, 1e-7)
        lo[idx] += np.log(om); subs.append((idx, o, om, cache))
    out = np.exp(lo); oU = 1 - out
    I = (w * y * oU).sum(); U = (w * (oU + y - y * oU)).sum()
    iou = I / max(U, 1e-12)
    dJ_doU = w * (y * U - I * (1 - y)) / max(U, 1e-12) ** 2   # d iou / d oU
    if ov_w > 0:
        wv = w if w_ov is None else w_ov
        S1 = sum((wv[idx] * o).sum() for idx, o, om, cache in subs); SU = max((wv * oU).sum(), 1e-12)
        dJ_doU = dJ_doU + ov_w * wv * S1 / SU ** 2              # - ov_w * d(S1/SU)/d oU
    G = dict(t=np.zeros((K, 3)), w=np.zeros((K, 3)), la=np.zeros((K, 3)), e=np.zeros((K, 2)))
    for k, (idx, o, om, cache) in enumerate(subs):
        if len(idx) == 0: continue
        dJ_do = dJ_doU[idx] * (out[idx] / om)
        if ov_w > 0: dJ_do = dJ_do - ov_w * wv[idx] / SU         # - ov_w * d(S1/SU)/d o_k (direct part)
        g = dJ_do * (-o * (1 - o) / tau)
        sl = slice(k, k + 1)
        Gk = _backward(g[None, :], cache, P["R"][sl], P["a"][sl])
        for key in G: G[key][k] = Gk[key][0]
    return iou, G


def _param_grid(n):
    """Cell centres and corners of an n x n grid over (eta in [-pi/2, pi/2], omega in [-pi, pi])."""
    ec = np.linspace(-np.pi / 2, np.pi / 2, n + 1); oc = np.linspace(-np.pi, np.pi, n + 1)
    return ec, oc


def _sq_points(eta, om, a, e):
    """Points of the superquadric surface (local frame) at angles eta, omega (broadcast), with d/de1, d/de2."""
    ce, se, co, so = np.cos(eta), np.sin(eta), np.cos(om), np.sin(om)
    sp = lambda v, p: np.sign(v) * np.abs(v) ** p
    lg = lambda v: np.log(np.maximum(np.abs(v), 1e-12))
    x = a[0] * sp(ce, e[0]) * sp(co, e[1]); y_ = a[1] * sp(ce, e[0]) * sp(so, e[1]); z = a[2] * sp(se, e[0]) * np.ones_like(om)
    Y = np.stack([x, y_, z], -1)
    dY1 = np.stack([x * lg(ce), y_ * lg(ce), z * lg(se)], -1)
    dY2 = np.stack([x * lg(co), y_ * lg(so), np.zeros_like(z)], -1)
    return Y, dY1, dY2


def accuracy_term(P, tree, pts, n=24):
    """Area-weighted mean distance from each part's whole surface to the nearest given point (the scorer's Chamfer
    'accuracy', which also counts surface buried inside other parts).  Surface sampled at the centres of an n x n
    grid of angles, each weighted by its cell's area (area weights are not differentiated).  -> (value, grads)."""
    K = len(P["t"]); ec, oc = _param_grid(n)
    em = 0.5 * (ec[1:] + ec[:-1]); omc = 0.5 * (oc[1:] + oc[:-1])
    E, O = np.meshgrid(em, omc, indexing="ij")
    Ec, Oc = np.meshgrid(ec, oc, indexing="ij")
    Ys, D1, D2, Ar = [], [], [], []
    for k in range(K):
        Y, d1, d2 = _sq_points(E, O, P["a"][k], P["e"][k])
        C = _sq_points(Ec, Oc, P["a"][k], P["e"][k])[0]
        A = 0.5 * np.linalg.norm(np.cross(C[1:, 1:] - C[:-1, :-1], C[1:, :-1] - C[:-1, 1:]), axis=-1)
        Ys.append(Y.reshape(-1, 3)); D1.append(d1.reshape(-1, 3)); D2.append(d2.reshape(-1, 3)); Ar.append(A.reshape(-1))
    Ys = np.stack(Ys); Ar = np.stack(Ar); tot = max(Ar.sum(), 1e-12)
    Xw = np.einsum("kij,kmj->kmi", P["R"], Ys) + P["t"][:, None, :]                  # (K, m, 3) world
    d, j = tree.query(Xw.reshape(-1, 3)); d = d.reshape(K, -1); near = pts[j].reshape(K, -1, 3)
    val = (Ar * d).sum() / tot
    gx = (Ar / tot)[..., None] * (Xw - near) / np.maximum(d, 1e-9)[..., None]       # d val / d x_world
    gl = np.einsum("kji,kmj->kmi", P["R"], gx)                                        # R^T g  (local)
    G = dict(t=gx.sum(1), w=np.cross(Ys, gl).sum(1), la=(gl * Ys).sum(1),
             e=np.stack([(gl * np.stack(D1)).sum((1, 2)), (gl * np.stack(D2)).sum((1, 2))], 1))
    return val, G


def hard_iou(X, y, w, P):
    if len(P["t"]) == 0: return 0.0
    s = signed_radial(X, P["t"], P["R"], P["a"], P["e"])
    ins = (s <= -1e-4).any(0)
    I = (w * (ins & (y > 0.5))).sum(); U = (w * (ins | (y > 0.5))).sum()
    return I / max(U, 1e-12)


def _orthonormal(P):
    for i in range(len(P["R"])):
        U_, _, Vt = np.linalg.svd(P["R"][i]); R = U_ @ Vt
        if np.linalg.det(R) < 0: U_[:, -1] *= -1; R = U_ @ Vt
        P["R"][i] = R
    return P


def refine(X, y, w, P, iters=200, tau0=0.01, tau1=0.002, lr=None, freeze=None, amax=None, keep_best=False, check=20, surf=None, surf_w=0.0, surf_delta=0.005,
           ov_w=0.0, w_ov=None, acc_w=0.0, acc_n=24, comp_w=0.0):
    """Adam ascent on soft IoU, temperature annealed from tau0 to tau1.  Returns a new P.
    surf, surf_w: optional surface points (m, 3) of the object and the weight of the surface penalty (surface_term).
    ov_w, w_ov: weight of the soft overlap penalty and the volume weights it uses (default w), see soft_iou_grad.
    acc_w: weight of the accuracy penalty (accuracy_term: every part's whole surface to the nearest point of surf).
    keep_best: the hard IoU on the sample is measured every `check` iterations (and at the start and end), and the best
    parts seen are returned, so the result is never worse on the sample than the input."""
    P = {k: np.array(v, float).copy() for k, v in P.items()}
    K = len(P["t"])
    if K == 0: return P
    lr = lr or dict(t=0.004, w=0.03, la=0.03, e=0.03)
    m = {k: np.zeros((K, 3 if k != "e" else 2)) for k in ("t", "w", "la", "e")}; v = {k: np.zeros_like(m[k]) for k in m}
    b1, b2, eps = 0.9, 0.999, 1e-8
    best_iou, best = (hard_iou(X, y, w, P), {k: v_.copy() for k, v_ in P.items()}) if keep_best else (-1.0, None)
    tree = None
    if acc_w > 0 and surf is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.asarray(surf, float))
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / max(iters - 1, 1))
        iou, G = soft_iou_grad(X, y, w, P, tau, ov_w=ov_w, w_ov=w_ov)
        if tree is not None:
            _, Ga = accuracy_term(P, tree, np.asarray(surf, float), n=acc_n)
            G = {k_: G[k_] - acc_w * Ga[k_] for k_ in G}
        if surf is not None and surf_w > 0:           # ascent on IoU - surf_w * surface penalty
            _, Gs = surface_term(surf, P, delta=surf_delta)
            G = {k_: G[k_] - surf_w * Gs[k_] for k_ in G}
        if surf is not None and comp_w > 0:           # every given point near SOME part's surface
            _, Gc = surface_term(surf, P, delta=surf_delta, absolute=True)
            G = {k_: G[k_] - comp_w * Gc[k_] for k_ in G}
        for k in m:
            g = G[k]
            if freeze is not None: g = g * (~freeze)[:, None]
            m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g
            step = lr[k] * (m[k] / (1 - b1 ** (it + 1))) / (np.sqrt(v[k] / (1 - b2 ** (it + 1))) + eps)
            if k == "t": P["t"] += step
            elif k == "la": P["a"] = np.maximum(P["a"] * np.exp(step), A_MIN)
            elif k == "e": P["e"] = np.clip(P["e"] + step, E_MIN, E_MAX)
            else:
                for i in range(K): P["R"][i] = P["R"][i] @ _rodrigues(step[i])
        if amax is not None: P["a"] = np.minimum(P["a"], amax)
        if keep_best and ((it + 1) % check == 0 or it == iters - 1):
            P = _orthonormal(P); h = hard_iou(X, y, w, P)
            if h > best_iou: best_iou, best = h, {k: v_.copy() for k, v_ in P.items()}
    return best if keep_best else _orthonormal(P)


def part_from_points(Z, e=(0.5, 0.5), q=(2, 98)):
    """Initial part covering points Z (m, 3): PCA axes, half-lengths from percentile extents."""
    c = Z.mean(0)
    if len(Z) < 4: return c, np.eye(3), np.full(3, 0.02), np.array(e, float)
    C = np.cov((Z - c).T); ev, V = np.linalg.eigh(C); V = V[:, ::-1]
    if np.linalg.det(V) < 0: V[:, -1] *= -1
    L = (Z - c) @ V; lo, hi = np.percentile(L, q[0], 0), np.percentile(L, q[1], 0)
    c = c + V @ ((lo + hi) / 2); a = np.maximum((hi - lo) / 2, 0.01)
    return c, V, a, np.array(e, float)


def stack(parts):
    if not parts: return dict(t=np.zeros((0, 3)), R=np.zeros((0, 3, 3)), a=np.zeros((0, 3)), e=np.zeros((0, 2)))
    return dict(t=np.array([p[0] for p in parts]), R=np.array([p[1] for p in parts]), a=np.array([p[2] for p in parts]), e=np.array([p[3] for p in parts]))


def sample_grid(inside, origin, h, n=12000, band=2, deep_rate=0.15, seed=0, label=None):
    """Weighted sample of a voxel volume for fitting: (X (m,3), y (m,), w (m,)).
    Voxels within `band` voxels of the inside/outside boundary are drawn at a rate `deep_rate` times higher than the
    others (inside voxels and outside voxels within the object's box grown by 4 voxels); weights undo the rates, so
    weighted sums estimate volumes.  Points are jittered uniformly within their voxel.  label: optional callable
    X -> bool giving the labels (default: the voxel's own label)."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    ins = np.asarray(inside, bool)
    if not ins.any(): return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    st = ndimage.generate_binary_structure(3, 1)
    bandm = ndimage.binary_dilation(ins, st, iterations=band) & ~ndimage.binary_erosion(ins, st, iterations=band)
    ii = np.argwhere(ins); lo = np.maximum(ii.min(0) - 4, 0); hi = np.minimum(ii.max(0) + 5, ins.shape)
    box = np.zeros_like(ins); box[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    cand = box | ins | bandm
    idx = np.argwhere(cand); b = bandm[cand]
    p = np.where(b, 1.0, deep_rate); p = p * min(1.0, n / p.sum())         # inclusion probabilities
    keep = rng.random(len(p)) < p
    idx, p = idx[keep], p[keep]
    X = np.asarray(origin, float) + h * (idx + rng.uniform(-0.5, 0.5, idx.shape))
    y = ins[idx[:, 0], idx[:, 1], idx[:, 2]].astype(float) if label is None else np.asarray(label(X), float)
    return X, y, 1.0 / p


def hard_masks(X, P):
    """(K, n) bool: inside each part by the scorer's rule (signed radial distance <= -1e-4)."""
    if len(P["t"]) == 0: return np.zeros((0, len(X)), bool)
    return np.stack([signed_radial(X, P["t"][k:k + 1], P["R"][k:k + 1], P["a"][k:k + 1], P["e"][k:k + 1])[0] <= -1e-4
                     for k in range(len(P["t"]))])


def _iou_mask(u, y, w):
    I = (w * (u & y)).sum(); U = (w * (u | y)).sum(); return I / max(U, 1e-12)


def largest_missed(X, y, w, u, radius):
    """Points of the largest connected piece (weighted) of inside points not covered by the union mask u."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.nonzero(y & ~u)[0]
    if len(idx) < 4: return None
    Z = X[idx]; pairs = cKDTree(Z).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0: return None
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(Z), len(Z)))
    nc, lab = connected_components(g, directed=False)
    best = np.argmax(np.bincount(lab, w[idx], minlength=nc))
    return idx[lab == best]


def without(P, k):
    return {key: np.delete(v, k, 0) for key, v in P.items()}


def with_part(P, part):
    return {key: np.concatenate([P[key], np.asarray(part[i], float)[None]], 0) for i, key in enumerate(("t", "R", "a", "e"))}


def swap_polish(X, y, w, P, rounds=3, radius=None, iters=150, e0=(0.3, 0.3), **rk):
    """Repeatedly drop the part that adds least to the IoU and put a new part on the largest uncovered piece of the
    volume, refine, and keep the change only if the hard IoU on the sample rises."""
    yb = y > 0.5
    if radius is None:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(X).query(X[:2000], 2); radius = 2.0 * float(np.median(d[:, 1]))
    M = hard_masks(X, P); cur = _iou_mask(M.any(0), yb, w)
    for _ in range(rounds):
        K = len(P["t"])
        if K < 2: break
        loss = [cur - _iou_mask(np.delete(M, k, 0).any(0), yb, w) for k in range(K)]
        k = int(np.argmin(loss)); Q = without(P, k); uQ = np.delete(M, k, 0).any(0)
        piece = largest_missed(X, yb, w, uQ, radius)
        if piece is None: break
        Q = with_part(Q, part_from_points(X[piece], e=e0))
        Q = refine(X, y, w, Q, iters=iters, tau0=0.015, tau1=0.004, **rk)
        MQ = hard_masks(X, Q); new = _iou_mask(MQ.any(0), yb, w)
        if new <= cur + 1e-4: break
        P, M, cur = Q, MQ, new
    return P, cur


def skin_weights(X, points, skin=0.01):
    """Weights (len(X),) = min(1, d / skin), d = distance from each sample to the nearest input point.  Used to take
    samples in the skin near the surface out of the IoU term, where the surface term decides instead."""
    from scipy.spatial import cKDTree
    if NB:
        import knn_nb; d = knn_nb.nn_dist(np.ascontiguousarray(points, np.float64), np.ascontiguousarray(X, np.float64))
    else: d = cKDTree(np.asarray(points, float)).query(X)[0]
    return np.minimum(1.0, d / skin)


# ---------------------------------------------------------------- fast refine: all (part, point) pairs in one pass
def _pairs_forward(Xp, t, R, a, e, k=None, xd=None):
    """Per-row parameters: Xp (m,3) points, t (m,3), R (m,3,3), a (m,3), e (m,2), optional taper k (m,2) along the
    local z axis (contract.py: x <- x (1 + kx z / a3)) -> s (m,), cache.  With a taper, s is the signed radial distance
    of the un-tapered point (same zero set as the scorer's test).  xd: the local coordinates R^T (x - t), when the
    caller has them (then Xp, t, R are not used)."""
    if xd is None: xd = np.einsum("mj,mji->mi", Xp - t, R)                # R^T (x - t)
    tap = None
    if k is not None:
        zn = xd[:, 2] / a[:, 2]
        fx = 1 + k[:, 0] * zn; fy = 1 + k[:, 1] * zn; cx = fx < 0.05; cy = fy < 0.05    # beyond the tip: held at 0.05
        fx = np.where(cx, 0.05, fx); fy = np.where(cy, 0.05, fy)
        xl = np.stack([xd[:, 0] / fx, xd[:, 1] / fy, xd[:, 2]], 1); tap = (xd, fx, fy, np.stack([np.where(cx, 0.0, k[:, 0]), np.where(cy, 0.0, k[:, 1])], 1), a[:, 2], ~cx, ~cy)
    else: xl = xd
    lnu = np.log(np.maximum(np.abs(xl), 1e-9)) - np.log(a)
    e1 = e[:, 0]; e2 = e[:, 1]
    ux = np.exp(lnu[:, 0] * (2 / e2)); uy = np.exp(lnu[:, 1] * (2 / e2)); A = np.maximum(ux + uy, 1e-30)
    lnA = np.log(A); Ae = np.exp(lnA * (e2 / e1)); wz = np.exp(lnu[:, 2] * (2 / e1))
    F = np.maximum(Ae + wz, 1e-30); lnF = np.log(F); f = np.exp(lnF * (-e1 / 2))
    r0 = np.maximum(np.sqrt((xl * xl).sum(1)), 1e-12)
    return r0 * (1 - f), (xl, lnu, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2, tap)


def _pairs_backward(g, cache, R, pk, K, seg=None):
    """g (m,) = d obj / d s per pair; R (m,3,3) per pair; pk (m,) part of each pair -> grads summed per part
    (also 'k', the taper, when the forward pass had one).
    seg (n5): the pairs are sorted by part, part k holding rows off[k]:off[k+1]; seg = (off, R (K,3,3) per part).  Then
    the sums per part are taken over each block (np.add.reduceat) and the translation gradient is R_k times the summed
    local gradient (the same sum, fewer operations); R and pk are not used."""
    xl, lnu, ux, uy, A, lnA, Ae, wz, F, lnF, f, r0, e1, e2, tap = cache
    gs = g * r0
    gF = gs * (e1 / 2) * f / F
    c = gF * (2 / e1); cA = c * Ae / A
    gl = np.stack([cA * ux, cA * uy, c * wz], 1)                          # d obj / d ln u  (m,3)
    sgx = np.where(xl >= 0, 1.0, -1.0); ax = np.maximum(np.abs(xl), 1e-9)
    gx = gl * sgx / ax + (g * (1 - f) / r0)[:, None] * xl                 # d obj / d xl (the un-tapered local point)
    gla = -gl
    if tap is not None:                                                   # chain through x_u = x_d / (1 + kx z / a3), ...
        xd, fx, fy, kk, a3, okx, oky = tap                                # kk, ok: zero / False where held at the tip
        gkx = -gx[:, 0] * xl[:, 0] * xd[:, 2] / (a3 * fx) * okx; gky = -gx[:, 1] * xl[:, 1] * xd[:, 2] / (a3 * fy) * oky
        gz = gx[:, 2] - gx[:, 0] * xl[:, 0] * kk[:, 0] / (a3 * fx) - gx[:, 1] * xl[:, 1] * kk[:, 1] / (a3 * fy)
        gla = gla.copy(); gla[:, 2] -= kk[:, 0] * gkx + kk[:, 1] * gky
        gx = np.stack([gx[:, 0] / fx, gx[:, 1] / fy, gz], 1); xl = xd
    if seg is not None:
        off, RK = seg; cnt = np.diff(off); ne = cnt > 0; st = off[:-1][ne]
        def red(v):
            r = np.zeros((K, v.shape[1]))
            if len(st): r[ne] = np.add.reduceat(v, st, axis=0)
            return r
        gt = None
    else:
        gt = -np.einsum("mij,mj->mi", R, gx)
        red = lambda v: np.stack([np.bincount(pk, v[:, j], minlength=K) for j in range(v.shape[1])], 1)
    gw = np.stack([gx[:, 1] * xl[:, 2] - gx[:, 2] * xl[:, 1], gx[:, 2] * xl[:, 0] - gx[:, 0] * xl[:, 2],
                   gx[:, 0] * xl[:, 1] - gx[:, 1] * xl[:, 0]], 1)        # gx x xl
    dAe_de1 = Ae * lnA * (-e2 / e1 ** 2); dwz_de1 = wz * lnu[:, 2] * (-2 / e1 ** 2)
    dA_de2 = (ux * lnu[:, 0] + uy * lnu[:, 1]) * (-2 / e2 ** 2); dAe_de2 = Ae * (lnA / e1 + (e2 / e1) * dA_de2 / A)
    ge1 = gs * (f * 0.5 * lnF) + gF * (dAe_de1 + dwz_de1); ge2 = gF * dAe_de2
    out = dict(t=-np.einsum("kij,kj->ki", seg[1], red(gx)) if seg is not None else red(gt), w=red(gw), la=red(gla), e=red(np.stack([ge1, ge2], 1)))
    if tap is not None: out["k"] = red(np.stack([gkx, gky], 1))
    return out


def _local(Xp, P, off):
    """(n5) Local coordinates R_k^T (x - t_k) of pairs sorted by part (part k: rows off[k]:off[k+1]): one matmul per part."""
    xd = np.empty_like(Xp)
    for k in range(len(off) - 1):
        a, b = off[k], off[k + 1]
        if b > a: np.dot(Xp[a:b] - P["t"][k], P["R"][k], out=xd[a:b])
    return xd


def _near_pairs(X, P, margin):
    """(part index, point index) pairs with the point inside the part's box grown by `margin` (a tapered part's box
    is widened by its taper)."""
    pk, pi = [], []
    for k in range(len(P["t"])):
        xl = (X - P["t"][k]) @ P["R"][k]
        a = P["a"][k] if "k" not in P else P["a"][k] * np.array([1 + abs(P["k"][k][0]), 1 + abs(P["k"][k][1]), 1.0])
        idx = np.nonzero((np.abs(xl) < a * 1.05 + margin).all(1))[0]
        pk.append(np.full(len(idx), k)); pi.append(idx)
    return np.concatenate(pk).astype(np.intp), np.concatenate(pi).astype(np.intp)


def refine_fast(X, y, w, P, iters=200, tau0=0.01, tau1=0.002, lr=None, surf=None, surf_w=0.0, surf_delta=0.005,
                ov_w=0.0, w_ov=None, refresh=10, slack=0.015, surf_margin=0.03, taper=False, k_max=0.95, upright=None, freeze=None, long_cap=None, no_lens=None, bg=None):
    """freeze: optional bool (K,): those parts are not moved (n5).
    bg: optional fixed other parts (n5, `background`): dict lo (n,) = sum of log(1 - o) of the held parts at each
    sample, s1 = their weighted soft volume, smin (len(surf),) = their smallest signed distance at each surface point;
    P then holds only the parts that move.  Use with tau0 == tau1 (bg is computed at one temperature).
    long_cap=(ratio, cap, slant) (n5): the taper of local x (y) is kept within +-min(cap, slant * a3 / a1 (a2)) when
    a3 < ratio * a1 (a2): a part much longer than its taper axis, tapered on its length, gets slanted ends (needles,
    wedge-ended boards); the slope of its ends (k a1 / a3) is kept at most `slant`.
    no_lens=(ratio, cap) (n5): a part whose longer local x/y half-length is >= ratio x a3 keeps e1 <= cap (e1 shapes every
    section through local z: near 1 such a part is a lens or a spindle seen from the side).
    Same objective as refine (soft IoU - surf_w * surface term - ov_w * soft overlap), computed on cached
    (part, point) pairs in one vectorised pass.  The pairs (each part's box grown by 6 tau + slack) are recomputed
    every `refresh` steps.
    taper=True: the parts' tapers along their local z axes (P['k'], (K, 2), zeros if absent) are optimised too, kept
    within +-k_max.  A taper in P is used (and returned) either way."""
    P = {k: np.array(v, float).copy() for k, v in P.items()}
    K = len(P["t"]); n = len(X)
    if K == 0: return P
    lr = dict(dict(t=0.004, w=0.03, la=0.03, e=0.03, k=0.02), **(lr or {}))
    if taper and "k" not in P: P["k"] = np.zeros((K, 2))
    TK = "k" in P
    m = {k: np.zeros((K, 3 if k not in ("e", "k") else 2)) for k in ("t", "w", "la", "e") + (("k",) if taper else ())}; v = {k: np.zeros_like(m[k]) for k in m}
    b1, b2, eps = 0.9, 0.999, 1e-8
    wv = w if w_ov is None else w_ov
    S = None if surf is None or surf_w <= 0 else np.asarray(surf, float); ns = 0 if S is None else len(S)
    # Offload the joint fit only. Single-part and fixed-background fits stay on CPU.
    if USE_CUDA and TK and 1 < K <= 32 and bg is None and freeze is None:
        import sqfit_cuda
        return _orthonormal(sqfit_cuda.refine_fast_cuda(
            X, y, w, P, iters=iters, tau0=tau0, tau1=tau1, lr=lr,
            surf=S, surf_w=surf_w, surf_delta=surf_delta, ov_w=ov_w, w_ov=w_ov,
            refresh=refresh, slack=slack, surf_margin=surf_margin, taper=taper, k_max=k_max,
            A_MIN=A_MIN, E_MIN=E_MIN, E_MAX=E_MAX, upright=upright, long_cap=long_cap, no_lens=no_lens))
    if TK and NB:
        return _refine_fast_nb(X, y, w, P, K, n, iters, tau0, tau1, lr, S, ns, surf_w, surf_delta, ov_w, wv, refresh, slack, surf_margin, taper, k_max, m, v, b1, b2, eps, upright, freeze, long_cap, no_lens, bg)
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / max(iters - 1, 1))
        if it % refresh == 0:
            pk, pi = _near_pairs(X, P, 6 * tau + slack); Xp = X[pi]; off = np.searchsorted(pk, np.arange(K + 1))
            if S is not None:
                sk_, si_ = _near_pairs(S, P, surf_margin + slack); Sp = S[si_]; soff = np.searchsorted(sk_, np.arange(K + 1))
                perm = np.argsort(si_, kind="stable"); gid_ = si_[perm]                  # surface pairs grouped by point
                gst = np.flatnonzero(np.r_[True, gid_[1:] != gid_[:-1]]); grp = np.cumsum(np.r_[True, gid_[1:] != gid_[:-1]]) - 1
        s, cache = _pairs_forward(None, None, None, P["a"][pk], P["e"][pk], P["k"][pk] if TK else None, xd=_local(Xp, P, off))
        o = _sig(-s / tau); om = np.maximum(1 - o, 1e-7)
        out = np.exp(np.bincount(pi, np.log(om), minlength=n) + (0.0 if bg is None else bg["lo"])); oU = 1 - out
        I = (w * y * oU).sum(); U = max((w * (oU + y - y * oU)).sum(), 1e-12)
        dJ_doU = w * (y * U - I * (1 - y)) / U ** 2
        if ov_w > 0:
            S1 = (wv[pi] * o).sum() + (0.0 if bg is None else bg["s1"]); SU = max((wv * oU).sum(), 1e-12)
            dJ_doU = dJ_doU + ov_w * wv * S1 / SU ** 2
        dJ_do = dJ_doU[pi] * (out[pi] / om)
        if ov_w > 0: dJ_do = dJ_do - ov_w * wv[pi] / SU
        G = _pairs_backward(dJ_do * (-o * (1 - o) / tau), cache, None, pk, K, seg=(off, P["R"]))
        if S is not None and len(si_):
            ss, sc = _pairs_forward(None, None, None, P["a"][sk_], P["e"][sk_], P["k"][sk_] if TK else None, xd=_local(Sp, P, soff))
            ss = np.where((np.abs(sc[0]) < P["a"][sk_] * 1.05 + surf_margin).all(1), ss, np.inf)   # refine's exact margin
            sp_ = ss[perm]; mn = np.minimum.reduceat(sp_, gst)                  # per surface point: the pair with smallest s
            hit = np.flatnonzero(sp_ == mn[grp]); hit = hit[np.r_[True, grp[hit][1:] != grp[hit][:-1]]] if len(hit) else hit
            pick = perm[hit]                                              # (the first such pair, as the stable lexsort took)
            pick = pick[np.isfinite(ss[pick])]
            if bg is not None: pick = pick[ss[pick] < bg["smin"][si_[pick]]]   # a held part is nearer: not this one's point
            gsel = np.zeros(len(ss)); gsel[pick] = np.clip(ss[pick] / surf_delta, -1, 1) / ns
            Gs = _pairs_backward(gsel, sc, None, sk_, K, seg=(soff, P["R"]))
            G = {k_: G[k_] - surf_w * Gs[k_] for k_ in G}
        for k in m:
            g = G[k]
            m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g
            step = lr[k] * (m[k] / (1 - b1 ** (it + 1))) / (np.sqrt(v[k] / (1 - b2 ** (it + 1))) + eps)
            if freeze is not None: step = step * (~freeze)[:, None]
            if k == "t": P["t"] += step
            elif k == "la": P["a"] = np.maximum(P["a"] * np.exp(step), A_MIN)
            elif k == "e":
                P["e"] = np.clip(P["e"] + step, E_MIN, E_MAX)
                if no_lens is not None:                   # n5: a part much longer than its z: no lens-shaped profile
                    flat = P["a"][:, :2].max(1) >= no_lens[0] * P["a"][:, 2]
                    P["e"][:, 0] = np.where(flat, np.minimum(P["e"][:, 0], no_lens[1]), P["e"][:, 0])
            elif k == "k":
                lim = k_max
                if long_cap is not None:                  # n5: no slanted ends on a part much longer than its z
                    rz = P["a"][:, 2:3] / P["a"][:, :2]          # an end's slant = k * a_xy / a_z: at most long_cap[2]
                    lim = np.where(rz < long_cap[0], np.minimum(long_cap[1], long_cap[2] * rz), k_max)
                P["k"] = np.clip(P["k"] + step, -lim, lim)
            else:
                if upright is not None:                   # m2: upright parts turn only about the vertical (world y)
                    u = P["R"][:, 1, :]                   # world y in each part's local frame (rows of R^T e_y)
                    step = np.where(upright[:, None], (step * u).sum(1, keepdims=True) * u, step)
                for i in range(K): P["R"][i] = P["R"][i] @ _rodrigues(step[i])
    return _orthonormal(P)


def background(X, S, P, tau, wv, slack=0.015, surf_margin=0.03):
    """(n5) The `bg` argument of refine_fast for parts P held fixed: their soft inside values at temperature tau on the
    samples X (weights wv for the overlap) and their smallest signed distance at the surface points S."""
    n = len(X); TK = "k" in P
    if len(P["t"]) == 0: return dict(lo=np.zeros(n), s1=0.0, smin=np.full(len(S), np.inf))
    pk, pi = _near_pairs(X, P, 6 * tau + slack)
    s, _ = _pairs_forward(X[pi], P["t"][pk], P["R"][pk], P["a"][pk], P["e"][pk], P["k"][pk] if TK else None)
    o = _sig(-s / tau)
    lo = np.bincount(pi, np.log(np.maximum(1 - o, 1e-7)), minlength=n)
    smin = np.full(len(S), np.inf)
    if len(S):
        sk, si = _near_pairs(S, P, surf_margin + slack)
        ss, sc = _pairs_forward(S[si], P["t"][sk], P["R"][sk], P["a"][sk], P["e"][sk], P["k"][sk] if TK else None)
        ss = np.where((np.abs(sc[0]) < P["a"][sk] * 1.05 + surf_margin).all(1), ss, np.inf)
        np.minimum.at(smin, si, ss)
    return dict(lo=lo, s1=float((wv[pi] * o).sum()), smin=smin)



NB = True   # (fast-shape) refine_fast of tapered parts through the numba kernels of sqfit_nb (bit-for-bit the same result)


def _refine_fast_nb(X, y, w, P, K, n, iters, tau0, tau1, lr, S, ns, surf_w, surf_delta, ov_w, wv, refresh, slack, surf_margin, taper, k_max, m, v, b1, b2, eps, upright, freeze, long_cap, no_lens, bg):
    """The loop of refine_fast (tapered parts) with the per-pair work in numba (sqfit_nb); same numbers."""
    import sqfit_nb as NBK
    X = np.ascontiguousarray(X, float); y = np.ascontiguousarray(y, float); w = np.ascontiguousarray(w, float); wv = np.ascontiguousarray(wv, float)
    use_ov = ov_w > 0; GK = np.zeros((K, 13)); GS = np.zeros((K, 13))
    for it in range(iters):
        tau = tau0 * (tau1 / tau0) ** (it / max(iters - 1, 1))
        if it % refresh == 0:
            pk, pi = _near_pairs_nb(NBK, X, P, 6 * tau + slack); Xp = np.ascontiguousarray(X[pi])
            off = np.searchsorted(pk, np.arange(K+1))
            s = np.empty(len(pk)); C = np.empty((len(pk), NBK.NCOL))
            if S is not None:
                sk_, si_ = _near_pairs_nb(NBK, S, P, surf_margin + slack); Sp = np.ascontiguousarray(S[si_])
                soff = np.searchsorted(sk_, np.arange(K+1))
                ss = np.empty(len(sk_)); SC = np.empty((len(sk_), NBK.NCOL))
        t_, R_, a_, e_, k_ = (np.ascontiguousarray(P[q]) for q in ("t", "R", "a", "e", "k")); la = np.log(a_)
        NBK.forward(Xp, pk, t_, R_, a_, la, e_, k_, s, C, _local(Xp, P, off))
        o = _sig(-s / tau)
        out, om = NBK.union(o, pi, n, None if bg is None else bg["lo"])
        I, Ur, S1, SUr, oU = NBK.sums(w, y, wv, out, o, pi)
        I = np.float64(I); U = max(np.float64(Ur), 1e-12); S1 = np.float64(S1) + (0.0 if bg is None else bg["s1"]); SU = max(np.float64(SUr), 1e-12)
        g = NBK.pair_grad(o, om, out, pi, w, y, wv, I, U, U ** 2, float(ov_w), S1, SU, SU ** 2, float(tau), use_ov)
        _reduce_pairs(NBK, g, C, pk, R_, K, GK, off)
        G = dict(t=GK[:, 0:3].copy(), w=GK[:, 3:6].copy(), la=GK[:, 6:9].copy(), e=GK[:, 9:11].copy(), k=GK[:, 11:13].copy())
        if S is not None and len(si_):
            NBK.forward(Sp, sk_, t_, R_, a_, la, e_, k_, ss, SC, _local(Sp, P, soff))
            gsel = NBK.surf_select(ss, SC, si_, sk_, a_, float(surf_margin), float(surf_delta), float(ns), ns, None if bg is None else bg["smin"])
            _reduce_pairs(NBK, gsel, SC, sk_, R_, K, GS, soff)
            Gs = dict(t=GS[:, 0:3], w=GS[:, 3:6], la=GS[:, 6:9], e=GS[:, 9:11], k=GS[:, 11:13])
            G = {k_q: G[k_q] - surf_w * Gs[k_q] for k_q in G}
        for k in m:
            g = G[k]
            m[k] = b1 * m[k] + (1 - b1) * g; v[k] = b2 * v[k] + (1 - b2) * g * g
            step = lr[k] * (m[k] / (1 - b1 ** (it + 1))) / (np.sqrt(v[k] / (1 - b2 ** (it + 1))) + eps)
            if freeze is not None: step = step * (~freeze)[:, None]
            if k == "t": P["t"] += step
            elif k == "la": P["a"] = np.maximum(P["a"] * np.exp(step), A_MIN)
            elif k == "e":
                P["e"] = np.clip(P["e"] + step, E_MIN, E_MAX)
                if no_lens is not None:                   # n5: a part much longer than its z: no lens-shaped profile
                    flat = P["a"][:, :2].max(1) >= no_lens[0] * P["a"][:, 2]
                    P["e"][:, 0] = np.where(flat, np.minimum(P["e"][:, 0], no_lens[1]), P["e"][:, 0])
            elif k == "k":
                lim = k_max
                if long_cap is not None:                  # n5: no slanted ends on a part much longer than its z
                    rz = P["a"][:, 2:3] / P["a"][:, :2]          # an end's slant = k * a_xy / a_z: at most long_cap[2]
                    lim = np.where(rz < long_cap[0], np.minimum(long_cap[1], long_cap[2] * rz), k_max)
                P["k"] = np.clip(P["k"] + step, -lim, lim)
            else:
                if upright is not None:                   # m2: upright parts turn only about the vertical (world y)
                    u = P["R"][:, 1, :]                   # world y in each part's local frame (rows of R^T e_y)
                    step = np.where(upright[:, None], (step * u).sum(1, keepdims=True) * u, step)
                NBK.rotate_all(P["R"], np.ascontiguousarray(step, float))
    return _orthonormal(P)


def _near_pairs_nb(NBK, X, P, margin):
    if len(X) < 2: return _near_pairs(X, P, margin)
    return NBK.near_pairs(X, np.ascontiguousarray(P["t"]), np.ascontiguousarray(P["R"]), np.ascontiguousarray(P["a"]), np.ascontiguousarray(P["k"]), float(margin))


def _reduce_pairs(kernels, g, C, pk, R, K, result, off):
    """Preserve the final complete-cloud program's np.add.reduceat order."""
    rows = np.empty((len(g), 13))
    kernels.backward(g, C, pk, R, K, result, rows)
    mask = np.diff(off) > 0
    result.fill(0)
    if len(rows):
        result[mask] = np.add.reduceat(rows, off[:-1][mask], axis=0)
    result[:, :3] = -np.einsum("kij,kj->ki", R, result[:, :3])
