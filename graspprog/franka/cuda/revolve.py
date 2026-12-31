"""Surfaces of revolution in single views (c6).

Many objects are surfaces of revolution (bottles, cans, cups, bowls, vases, wheels).  All their normal lines meet one
axis.  axis() finds the line that the seen points' normal lines meet best (line-complex eigenproblem, Pottmann &
Wallner, then robust Gauss-Newton on the line-to-line distances); revolve() turns the seen points about it, which gives
the whole object, back included.  complete.py tries this first on a view and keeps it only when almost none of the
revolved points land where the camera saw empty space (in front of the seen surface or outside the outline).
"""
import numpy as np
from scipy.spatial import cKDTree


def normals(U, k=16):
    _, nb = cKDTree(U).query(U, k)
    Q = U[nb] - U[nb].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]


def _perp(d):
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1); return e1, np.cross(d, e1)


def line_dist(P, N, a, d):
    """signed distance between each normal line (P, N) and the axis through a along d (unit); and |d x N|"""
    c = np.cross(d, N); nc = np.linalg.norm(c, axis=1)
    return ((P - a) * c).sum(1) / np.maximum(nc, 1e-9), nc


def axis(P, N, iters=15):
    """-> (point on the axis, unit direction)"""
    m = P.mean(0); X = P - m
    v = np.concatenate([np.cross(X, N), N], 1)                      # line (n, p x n) in the complex (c, cbar): c.(p x n) + cbar.n = 0
    A = v.T @ v / len(v); A11, A12, A22 = A[:3, :3], A[:3, 3:], A[3:, 3:] + 1e-12 * np.eye(3)
    S = A11 - A12 @ np.linalg.solve(A22, A12.T)
    c = np.linalg.eigh(S)[1][:, 0]; cb = -np.linalg.solve(A22, A12.T @ c)
    d = c / np.linalg.norm(c); a = np.cross(c, cb) / (c @ c); a = a - d * (a @ d)
    for _ in range(iters):                                         # robust Gauss-Newton: a moves across d, d tilts
        r, nc = line_dist(X, N, a, d); good = nc > 0.2              # normals almost along the axis say little
        if good.sum() < 20: break
        s = np.median(np.abs(r[good])) * 1.5 + 1e-4; w = good / (1 + (r / s) ** 2)
        e1, e2 = _perp(d); J = np.zeros((len(X), 4)); h = 1e-5
        for j, (da, dd) in enumerate(((e1, None), (e2, None), (None, e1), (None, e2))):
            a2 = a + h * da if da is not None else a
            d2 = d + h * dd if dd is not None else d
            J[:, j] = (line_dist(X, N, a2, d2 / np.linalg.norm(d2))[0] - r) / h
        step = -np.linalg.solve((J * w[:, None]).T @ J + 1e-9 * np.eye(4), (J * w[:, None]).T @ r)
        a = a + step[0] * e1 + step[1] * e2; d = d + step[2] * e1 + step[3] * e2; d /= np.linalg.norm(d); a = a - d * (a @ d)
        if np.abs(step).max() < 1e-6: break
    return a + m, d


def revolve(P, a, d, k=12):
    """copies of P turned about the axis by 360/k, 2 x 360/k, ... degrees (P itself not included)"""
    X = P - a; h = X @ d; e1, e2 = _perp(d); u, v = X @ e1, X @ e2; out = []
    for th in 2 * np.pi * np.arange(1, k) / k:
        c, s = np.cos(th), np.sin(th)
        out.append(a + h[:, None] * d + (c * u - s * v)[:, None] * e1 + (s * u + c * v)[:, None] * e2)
    return np.concatenate(out)


def quality(P, N, a, d, sp):
    """-> (median line-distance residual over the point spacing, share of normals that say something about the axis,
    radius spread within height slices over the median radius).  A surface of revolution: small, large, small."""
    r, nc = line_dist(P, N, a, d); good = nc > 0.2
    lres = float(np.median(np.abs(r[good])) / max(sp, 1e-6)) if good.sum() >= 20 else np.inf
    X = P - a; h = X @ d; rad = np.linalg.norm(X - h[:, None] * d, axis=1)
    edges = np.quantile(h, np.linspace(0, 1, 21)); sp_ = []
    for i in range(20):
        s = (h >= edges[i]) & (h <= edges[i + 1])
        if s.sum() > 5: sp_.append(np.median(np.abs(rad[s] - np.median(rad[s]))))
    prof = float(np.median(sp_) / max(np.median(rad), 1e-3)) if sp_ else np.inf
    return lres, float(good.mean()), prof
