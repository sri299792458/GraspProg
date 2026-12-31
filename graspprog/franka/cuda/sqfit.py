"""Superquadric fitting to a set of surface points (used by decompose.py).

fit(points) -> dict(size, shape, R, t, cost): least squares on the radial distance of each point to the superquadric
surface (Solina-style radial Euclidean distance), over half-lengths, the two exponents, rotation and centre.  Surface
points outside the part count OUT_W times; surface points inside it get a robust (Cauchy-like) loss; extra points may
be given that must stay outside or inside the part.
Own Levenberg-Marquardt with an analytic Jacobian (a1; the earlier batched finite differences gave the same fits, slower).
One start per entry of `perms` (the PCA axes, permuted); the lowest cost wins.  decompose.py passes one start.
"""
import numpy as np
import kfit
from numpy.linalg import _umath_linalg, linalg as _npl
_solve1 = _umath_linalg.solve1                                   # what np.linalg.solve(A, b) calls for a 1-D b
_EXTOBJ = _npl.get_linalg_error_extobj(_npl._raise_linalgerror_singular)

E_LO, E_HI = 0.1, 1.9
FULL = True          # fast version: the whole LM compiled (kfit.lm_full); False: the exact version's split
OUT_W = 2.0          # surface points outside the part count this many times more than points inside it (missing material -> collisions)


def implicit(xl, a, e):
    e1, e2 = e
    u = np.clip(np.abs(xl) / a, 1e-12, 1e6)
    return (u[..., 0] ** (2 / e2) + u[..., 1] ** (2 / e2)) ** (e2 / e1) + u[..., 2] ** (2 / e1)


def _rd(xl, a, e1, e2):
    """Batched radial distance. xl (..., n, 3); a (..., 1, 3); e1, e2 (..., 1).  Positive outside."""
    u = np.clip(np.abs(xl) / a, 1e-9, 1e4)
    lu = np.log(u)
    lxy = np.logaddexp(lu[..., 0] * (2 / e2), lu[..., 1] * (2 / e2)) * (e2 / e1)
    lF = np.logaddexp(lxy, lu[..., 2] * (2 / e1))
    r = np.linalg.norm(xl, axis=-1)
    return r * (1.0 - np.exp(-lF * e1 / 2))


def radial_dist(xl, a, e):
    return _rd(np.asarray(xl, float), np.asarray(a, float)[None, :], float(e[0]), float(e[1]))


def rodrigues(w):
    """w (B, 3) -> (B, 3, 3)"""
    th = np.linalg.norm(w, axis=-1)[:, None, None]
    k = w / np.maximum(th[:, :, 0], 1e-12)
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _decode(P, R0):
    a = np.exp(P[:, 0:3])
    e = E_LO + (E_HI - E_LO) / (1 + np.exp(-P[:, 3:5]))
    R = rodrigues(P[:, 5:8]) @ R0
    return a, e, R, P[:, 8:11]


def _rot1(w):
    """Rodrigues for one rotation vector -> (3, 3)."""
    x, y, z = float(w[0]), float(w[1]), float(w[2]); th = (x * x + y * y + z * z) ** 0.5
    if th < 1e-12: return np.eye(3)
    x, y, z = x / th, y / th, z / th; sn, c = np.sin(th), np.cos(th); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * sn, x * z * C + y * sn],
                     [y * x * C + z * sn, c + y * y * C, y * z * C - x * sn],
                     [z * x * C - y * sn, z * y * C + x * sn, c + z * z * C]])


def _dec1(p, R0):
    a = np.exp(p[0:3]); e = E_LO + (E_HI - E_LO) / (1 + np.exp(-p[3:5]))
    R = R0 if not (p[5] or p[6] or p[7]) else _rot1(p[5:8]) @ R0
    return a, e, R, p[8:11]


def _rd1(xl, a, e1, e2):
    """Radial distance for one part: xl (n, 3)."""
    lu = np.log(np.clip(np.abs(xl) / a, 1e-9, 1e4))
    lF = np.logaddexp(np.logaddexp(lu[:, 0] * (2 / e2), lu[:, 1] * (2 / e2)) * (e2 / e1), lu[:, 2] * (2 / e1))
    r = np.sqrt(np.einsum("ij,ij->i", xl, xl))
    return r * (1.0 - np.exp(-lF * (e1 / 2)))


def _post(d, kind, w):
    """kind 0: surface point (outside counts OUT_W times), 1: must be outside (only d < 0 counts), 2: must be inside
    (only d > 0 counts); times the point weight w.  kind may be passed as the pair of factors (for d > 0, for d <= 0)."""
    if kind is None: return d
    cp, cn = kind if isinstance(kind, tuple) else _factors(kind)
    return d * np.where(d > 0, cp, cn) * w


def _factors(kind):
    return np.where(kind == 0, OUT_W, np.where(kind == 2, 1.0, 0.0)), np.where(kind == 2, 0.0, 1.0)


def _resid1(p, R0, X, kind, w):
    a, e, R, t = _dec1(p, R0)
    return _post(_rd1((X - t) @ R, a, e[0], e[1]), kind, w)


def _jac1(p, R0, X, kind, w):
    """Residuals (n,) and analytic Jacobian (11, n) at p with zero rotation vector (rows: log sizes, shape logits,
    rotation vector, centre).  Same residual definition as _resid1."""
    a, e, R, t = _dec1(p, R0); e1, e2 = e
    v = X - t; xl = v @ R
    ax = np.abs(xl); lu = np.log(np.clip(ax / a, 1e-9, 1e4))
    l0, l1, l2 = lu[:, 0] * (2 / e2), lu[:, 1] * (2 / e2), lu[:, 2] * (2 / e1)
    lA = np.logaddexp(l0, l1); lxy = lA * (e2 / e1); lF = np.logaddexp(lxy, l2)
    r = np.sqrt(np.einsum("ij,ij->i", xl, xl)); s = np.exp(-lF * (e1 / 2)); d = r * (1.0 - s)
    w0 = np.exp(l0 - lA); w1 = 1.0 - w0; sB = np.exp(lxy - lF); sC = 1.0 - sB
    q = np.empty_like(xl); q[:, 0] = sB * w0; q[:, 1] = sB * w1; q[:, 2] = sC
    rs = r * s
    g = ((1 - s) / np.maximum(r, 1e-12))[:, None] * xl + rs[:, None] * q / (np.maximum(ax, 1e-12) * np.where(xl < 0, -1.0, 1.0))
    G = g @ R.T
    J = np.empty((11, len(X)))
    J[0:3] = (-rs[:, None] * q).T
    # shape exponents: dlF/de1, dlF/de2, then chain through the logistic map of the logits
    dlA_e2 = -(2 / e2 ** 2) * (w0 * lu[:, 0] + w1 * lu[:, 1])
    dlF_e1 = sB * (-(e2 / e1 ** 2) * lA) + sC * (-2 * lu[:, 2] / e1 ** 2)
    dlF_e2 = sB * (lA / e1 + (e2 / e1) * dlA_e2)
    sg = 1 / (1 + np.exp(-p[3:5])); de = (E_HI - E_LO) * sg * (1 - sg)
    J[3] = rs * (lF / 2 + (e1 / 2) * dlF_e1) * de[0]
    J[4] = rs * (e1 / 2) * dlF_e2 * de[1]
    J[5] = G[:, 1] * v[:, 2] - G[:, 2] * v[:, 1]; J[6] = G[:, 2] * v[:, 0] - G[:, 0] * v[:, 2]; J[7] = G[:, 0] * v[:, 1] - G[:, 1] * v[:, 0]
    J[8:11] = -G.T
    if kind is None: return d, J
    cp, cn = kind if isinstance(kind, tuple) else _factors(kind)
    f = np.where(d > 0, cp, cn) * w
    return d * f, J * f[None]


def _lm(p, R0, X, amax, iters=40, scale=0.003, kind=None, w=None):
    """Levenberg-Marquardt with Cauchy-like robust weights. Returns (p, R0, residuals).
    NB: after the first step the per-point weights w are replaced by the robust weights (the name is reused); this is
    what decompose was tuned with, and it makes LM stop early (a6, board 1117-103202-026), so it is kept.
    The residuals, Jacobian, weights and cost are compiled (kfit.py) with the numbers of _lm_numpy (kept for checks)."""
    n = len(X); lam = 1e-2; s2 = scale ** 2
    X = np.ascontiguousarray(X, np.float64)
    rob = np.ones(n, bool) if kind is None else (kind == 0)       # robust (Cauchy) loss for surface points only
    if kind is not None: cp, cn = _factors(kind); cp = np.ascontiguousarray(cp, np.float64); cn = np.ascontiguousarray(cn, np.float64)
    else: cp = cn = np.zeros(n)
    hk = kind is not None
    w = np.ones(n) if w is None else np.ascontiguousarray(w, np.float64)
    lamax, la3 = np.log(amax), np.log(3e-4); I11 = 1e-12 * np.eye(11)
    if FULL: return kfit.lm_full(np.ascontiguousarray(p, np.float64), np.ascontiguousarray(R0, np.float64), X, float(amax), int(iters), float(scale), hk, cp, cn, w, rob, kfit.PW)
    r = np.empty(n); c = kfit.resid_cost(p, R0, X, hk, cp, cn, w, rob, scale, s2, r, kfit.PW)
    J = np.empty((11, n)); Jw = np.empty((11, n)); wr = np.empty(n); rn = np.empty(n)
    for _ in range(iters):
        kfit.jac(p, R0, X, hk, cp, cn, w, rob, scale, r, J, Jw, wr, kfit.PW); w = wr.copy()
        A = Jw @ J.T; g = Jw @ r; dA = np.diag(np.diag(A)) + I11
        improved = False
        for _ in range(6):
            pn = p - _solve1(A + lam * dA, g, signature='dd->d', extobj=_EXTOBJ)     # = np.linalg.solve, without its Python checks
            pn[0:3] = np.minimum(pn[0:3], lamax); pn[0:3] = np.maximum(pn[0:3], la3)
            pn[3:5] = np.clip(pn[3:5], -6, 6)
            cn_ = kfit.resid_cost(pn, R0, X, hk, cp, cn, w, rob, scale, s2, rn, kfit.PW)
            if cn_ < c:
                rel = (c - cn_) / max(c, 1e-18)
                p, c = pn, cn_; r, rn = rn, r; lam = max(lam / 3, 1e-7); improved = True
                break
            lam *= 4
        if not improved or rel < 1e-5: break
        # fold the rotation into R0 to keep the rotation vector small
        R0 = _rot1(p[5:8]) @ R0; p = p.copy(); p[5:8] = 0
    return p, R0, r


def _lm_numpy(p, R0, X, amax, iters=40, scale=0.003, kind=None, w=None):
    """Levenberg-Marquardt with Cauchy-like robust weights. Returns (p, R0, residuals).
    NB: after the first step the per-point weights w are replaced by the robust weights (the name is reused); this is
    what decompose was tuned with, and it makes LM stop early (a6, board 1117-103202-026), so it is kept."""
    n = len(X); lam = 1e-2; s2 = scale ** 2
    rob = np.ones(n, bool) if kind is None else (kind == 0)       # robust (Cauchy) loss for surface points only
    if kind is not None: kind = _factors(kind)
    lamax, la3 = np.log(amax), np.log(3e-4); I11 = 1e-12 * np.eye(11)
    def cost(r):
        rb = rob & (r < 0)                                          # robust only for points inside the part
        return float(np.sum(s2 * np.log1p((r[rb] / scale) ** 2)) + np.sum(r[~rb] ** 2))
    r = _resid1(p, R0, X, kind, w); c = cost(r)
    for _ in range(iters):
        r, J = _jac1(p, R0, X, kind, w)
        w = np.where(rob & (r < 0), 1.0 / (1 + (r / scale) ** 2), 1.0)
        Jw = J * w; A = Jw @ J.T; g = Jw @ r; dA = np.diag(np.diag(A)) + I11
        improved = False
        for _ in range(6):
            pn = p - np.linalg.solve(A + lam * dA, g)
            pn[0:3] = np.minimum(pn[0:3], lamax); pn[0:3] = np.maximum(pn[0:3], la3)
            pn[3:5] = np.clip(pn[3:5], -6, 6)
            rn = _resid1(pn, R0, X, kind, w); cn = cost(rn)
            if cn < c:
                rel = (c - cn) / max(c, 1e-18)
                p, r, c = pn, rn, cn; lam = max(lam / 3, 1e-7); improved = True
                break
            lam *= 4
        if not improved or rel < 1e-5: break
        # fold the rotation into R0 to keep the rotation vector small
        R0 = _rot1(p[5:8]) @ R0; p = p.copy(); p[5:8] = 0
    return p, R0, r


def pca_frame(X):
    c = X.mean(0)
    C = np.cov((X - c).T) if len(X) > 3 else np.eye(3)
    ev, V = np.linalg.eigh(C)
    V = V[:, ::-1].copy()
    if np.linalg.det(V) < 0: V[:, 2] *= -1
    return c, V


def _logit(e): e = np.clip((np.asarray(e, float) - E_LO) / (E_HI - E_LO), 1e-3, 1 - 1e-3); return np.log(e / (1 - e))


def _sub(A, n, rng):
    A = np.asarray(A, float).reshape(-1, 3)
    return A[rng.choice(len(A), n, replace=False)] if len(A) > n else A


def fit(X, nmax=300, iters=40, perms=((0, 1, 2), (1, 2, 0), (2, 0, 1)), e0=(0.7, 0.7), seed=0, out=None, inn=None, w_out=1.0, w_in=0.5, frame=None):
    """X (n, 3) surface points; out: points that should lie outside; inn: points that should lie inside.
    frame: points to take the starting PCA box from (default X).
    Returns dict(size, shape, R, t, cost = mean |radial distance| over the surface points used)."""
    rng = np.random.default_rng(seed)
    X = _sub(X, nmax, rng)
    Xo = _sub(out, nmax, rng) if out is not None else np.zeros((0, 3))
    Xi = _sub(inn, nmax // 2, rng) if inn is not None else np.zeros((0, 3))
    ns = len(X)
    kind = np.concatenate([np.zeros(ns), np.ones(len(Xo)), np.full(len(Xi), 2)])
    w = np.concatenate([np.ones(ns), np.full(len(Xo), w_out), np.full(len(Xi), w_in)])
    XA = np.concatenate([X, Xo, Xi])
    if not len(Xo) and not len(Xi): kind = w = None
    if frame is not None: X = np.asarray(frame, float)
    c, V = pca_frame(X)
    xl = (X - c) @ V
    lo, hi = np.percentile(xl, 1, axis=0), np.percentile(xl, 99, axis=0)
    half = np.maximum((hi - lo) / 2, 1e-3)
    t0 = c + V @ ((lo + hi) / 2)
    amax = 1.5 * np.linalg.norm(hi - lo) / 2 + 0.005
    best = None
    for perm in perms:
        Rp = V[:, list(perm)].copy()
        if np.linalg.det(Rp) < 0: Rp[:, 0] *= -1
        p0 = np.concatenate([np.log(np.clip(half[list(perm)], 5e-4, amax * 0.9)), _logit(e0), np.zeros(3), t0])
        p, R0, r = _lm(p0, Rp, XA, amax, iters=iters, kind=kind, w=w)
        cost = float(np.mean(np.abs(r[:ns]))) + (float(np.mean(np.abs(r[ns:]))) if len(r) > ns else 0.0)
        if best is None or cost < best[0]: best = (cost, p, R0)
    a, e, R, t = _decode(best[1][None], best[2])
    return dict(size=a[0], shape=e[0], R=R[0], t=t[0], cost=best[0])
