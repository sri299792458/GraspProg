"""Superquadric geometry shared by the steps: surface samples with normals, inside tests for the union of parts.

  surface(P, n)                    -> points (m, 3), outward unit normals (m, 3) of one part, spread evenly by area
  surface_cloud(parts, spacing)    -> points, normals, part index, outer (bool: not inside another part); the whole set
                                      thinned to about one point per `spacing` [m]
  inside_any(parts, X, margin=0)   -> (n,) bool: X inside some part (margin [m] grows the parts, approximately)
"""
import math
import numpy as np
from sqg4.contract import implicit_local


def _grad_local(xl, size, shape):
    e1, e2 = shape; a = np.abs(xl) / size; sg = np.sign(xl); sg[sg == 0] = 1
    A = a[:, 0] ** (2 / e2) + a[:, 1] ** (2 / e2)
    f = (2 / e1) * np.maximum(A, 1e-12) ** (e2 / e1 - 1)
    gx = f * a[:, 0] ** (2 / e2 - 1) * sg[:, 0] / size[0]
    gy = f * a[:, 1] ** (2 / e2 - 1) * sg[:, 1] / size[1]
    gz = (2 / e1) * a[:, 2] ** (2 / e1 - 1) * sg[:, 2] / size[2]
    g = np.stack([gx, gy, gz], 1)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def unique_rows(X, return_inverse=False, return_index=False):
    """np.unique(X, axis=0[, return_inverse / return_index]) for a 2-D array: the rows in lexicographic order (a stable
    lexsort; np.unique sorts the rows as records), ~2x faster.  Rows that are equal keep the first one (equal rows here
    are exact copies, so which one is kept does not matter)."""
    X = np.asarray(X)
    if len(X) == 0:
        out = (X.reshape(0, X.shape[1] if X.ndim == 2 else 0),)
        if return_index: out += (np.zeros(0, np.int64),)
        if return_inverse: out += (np.zeros(0, np.int64),)
        return out if len(out) > 1 else out[0]
    o = np.lexsort(X.T[::-1]); Y = X[o]
    new = np.ones(len(Y), bool); new[1:] = (Y[1:] != Y[:-1]).any(1)
    out = (Y[new],)
    if return_index: out += (o[new],)
    if return_inverse:
        inv = np.empty(len(X), np.int64); inv[o] = np.cumsum(new) - 1; out += (inv,)
    return out if len(out) > 1 else out[0]


def basis3(d0, d1, d2, k):
    """e1 = np.cross(d, a) / np.linalg.norm(...), e2 = np.cross(d, e1) for a = the k-th axis, as numpy computes them
    (np.cross: a1 b2 - a2 b1, ...; norm: sqrt((x0 x0 + x1 x1) + x2 x2)), in plain floats: same numbers, ~20x faster."""
    a0, a1, a2 = (1.0 if k == 0 else 0.0), (1.0 if k == 1 else 0.0), (1.0 if k == 2 else 0.0)
    e0, e1, e2 = d1 * a2 - d2 * a1, d2 * a0 - d0 * a2, d0 * a1 - d1 * a0
    nr = math.sqrt((e0 * e0 + e1 * e1) + e2 * e2)
    e0, e1, e2 = e0 / nr, e1 / nr, e2 / nr
    return np.array([e0, e1, e2]), np.array([d1 * e2 - d2 * e1, d2 * e0 - d0 * e2, d0 * e1 - d1 * e0])


class _L:                                    # a light stand-in for a Primitive in local maths
    def __init__(self, size, shape): self.size, self.shape = size, shape


def surface(P, n=600):
    """Points on part P spread roughly evenly by area: an even grid on its bounding box, each point sent along the ray
    from the centre onto the surface; the grid on each face is sized by the face's area."""
    a = np.asarray(P.size, float); areas = np.array([a[1] * a[2], a[0] * a[2], a[0] * a[1]])   # faces normal to x, y, z
    pts = []
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        m = max(1, int(round(n * areas[ax] / (2 * areas.sum()))))
        ku = max(1, int(round(np.sqrt(m * a[o[0]] / a[o[1]])))); kv = max(1, int(round(m / ku)))
        gu = ((np.arange(ku) + 0.5) / ku * 2 - 1) * a[o[0]]; gv = ((np.arange(kv) + 0.5) / kv * 2 - 1) * a[o[1]]
        U, Vv = [x.ravel() for x in np.meshgrid(gu, gv, indexing="ij")]
        for s in (-1.0, 1.0):
            X = np.zeros((len(U), 3)); X[:, ax] = s * a[ax]; X[:, o[0]] = U; X[:, o[1]] = Vv; pts.append(X)
    q = np.concatenate(pts)
    L = _L(a, np.asarray(P.shape, float))
    Fq = implicit_local(L, q)
    xl = q * np.maximum(Fq, 1e-12)[:, None] ** (-P.shape[0] / 2)
    nl = _grad_local(xl, a, L.shape)
    return xl @ P.R.T + P.t, nl @ P.R.T


def inside_any(parts, X, margin=0.0):
    X = np.asarray(X, float); out = np.zeros(len(X), bool)
    for P in parts:
        c = np.linalg.norm(P.size) + margin
        near = np.flatnonzero(~out & (np.abs(X - P.t) <= c).all(1))
        if not len(near): continue
        xl = (X[near] - P.t) @ P.R
        if margin > 0:
            s = P.size + margin; L = _L(s, P.shape)
        else: L = P
        out[near[implicit_local(L, xl) < 1.0]] = True
    return out


def surface_cloud(parts, spacing=0.003, max_points=12000):
    """The parts' surfaces as one point set, about `spacing` apart (wider if the total would exceed max_points).
    outer = the point is not inside another part (it lies on the surface of the union)."""
    if not parts: z = np.zeros((0, 3)); return z, z, np.zeros(0, int), np.zeros(0, bool)
    areas = []
    for P in parts:
        a = P.size; areas.append(8 * (a[0] * a[1] + a[1] * a[2] + a[0] * a[2]))     # bounding-box area: an upper bound
    areas = np.array(areas); sp = max(spacing, np.sqrt(areas.sum() / max_points))
    X, N, I = [], [], []
    for j, P in enumerate(parts):
        x, nrm = surface(P, max(24, int(areas[j] / sp ** 2)))
        X.append(x); N.append(nrm); I.append(np.full(len(x), j))
    X, N, I = np.concatenate(X), np.concatenate(N), np.concatenate(I)
    outer = np.ones(len(X), bool)
    if len(parts) > 1:
        for j, P in enumerate(parts):
            m = I != j; near = np.flatnonzero(m & (np.abs(X - P.t) <= np.linalg.norm(P.size)).all(1))
            if len(near): outer[near[implicit_local(P, (X[near] - P.t) @ P.R) < 0.999]] = False
    return X, N, I, outer
