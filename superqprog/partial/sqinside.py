"""'Inside a part' exactly as the score computes it (a copy of sqg3.grade.inside, which the sandbox cannot import).

grade.inside evaluates the superquadric formula in single precision with clipping (every power kept within 1e-3 .. 500,
x and y divided by 1.0001, and a margin), so it differs slightly from contract.implicit < 1, most for extreme
exponents.  Use these functions when a fitter needs to know what the score will count as inside.

  inside_each(size, shape, R, t, q) -> bool (k, n): point j inside part i, as the score counts it
  inside_any(...)                   -> bool (n,)
  iou(size, shape, R, t, q, occ)    -> the score's IoU for parts given as arrays
  prims_arrays(list[Primitive])     -> size, shape, R, t arrays (rounded to single precision, as the score sees them)
Tested equal to grade.inside on random parts and points (see the README).
"""
import numpy as np

f32 = np.float32


def _pow(x, y):
    return np.clip(np.clip(np.abs(x), f32(1e-3), f32(5e2)) ** y, f32(1e-3), f32(5e2))


def _mul(x, y):
    x = np.sign(x) * np.clip(np.abs(x), f32(1e-4), f32(1e6)); y = np.sign(y) * np.clip(np.abs(y), f32(1e-4), f32(1e6))
    return x * y + f32(1e-4)


def _one(a, e, R, t, q):
    X = (q - t) @ R; X = np.where(X > 0, f32(1), f32(-1)) * np.maximum(np.abs(X), f32(1e-6)); x, y, z = X[:, 0], X[:, 1], X[:, 2]
    r0 = np.sqrt(x * x + y * y + z * z); k = _mul(f32(0) / a[2], z) + f32(1)
    x = x / k; y = y / k; e1, e2 = e
    F = _pow(_pow(x / a[0], f32(2)), f32(1) / e2) + _pow(_pow(y / a[1], f32(2)), f32(1) / e2)
    f = _pow(_pow(F, e2 / e1) + _pow(_pow(z / a[2], f32(2)), f32(1) / e1), -e1 / f32(2))
    return _mul(r0, f32(1) - f) <= 0


def inside_each(size, shape, R, t, q):
    q = np.asarray(q, f32); size = np.asarray(size, f32); shape = np.asarray(shape, f32)
    R = np.asarray(R, f32); t = np.asarray(t, f32)
    out = np.zeros((len(size), len(q)), bool)
    with np.errstate(all="ignore"):
        for i in range(len(size)): out[i] = _one(size[i], shape[i], R[i], t[i], q)
    return out


def inside_any(size, shape, R, t, q):
    if len(size) == 0: return np.zeros(len(q), bool)
    return inside_each(size, shape, R, t, q).any(0)


def iou(size, shape, R, t, q, occ):
    p = inside_any(size, shape, R, t, q)
    return float((p & occ).sum()) / max(float((p | occ).sum()), 1e-6)


def prims_arrays(prims):
    size = np.array([p.size for p in prims], f32).reshape(-1, 3)
    shape = np.clip(np.array([p.shape for p in prims], f32).reshape(-1, 2), f32(0.1), f32(1.9))
    R = np.array([p.R for p in prims], f32).reshape(-1, 3, 3); t = np.array([p.t for p in prims], f32).reshape(-1, 3)
    return size, shape, R, t
