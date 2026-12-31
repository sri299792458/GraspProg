"""The grader's measures, copied verbatim from sqg3/grade.py (inside_count, part_mesh, the draw seed: from sqg6/grade.py, with taper and bend; e1) (the sandbox can import only sqg3.contract).

The Chamfer distance is measured against the 4096 points the program is given, and the part surfaces are drawn with a
seed made from the parts' own numbers, so `surface(parts, points)` here gives exactly what the grader will report,
provided the parts are first rounded to single precision as the harness does (`as_dict` does that).
`inside_count(parts, q)` gives overlap and union on any sample q.  Checked bit-identical against sqg3.grade (b2).
"""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
import measures_nb, knn_nb
NB = True   # (fast-shape) _angles through measures_nb (same numbers)
_TWO = 2.0   # passed to the numba code at run time (a constant 2.0 would be folded into x * x)
KEYS = ("iou", "overlap", "chamfer", "accuracy", "completeness", "fscore", "covered", "clean")
ZERO = dict(iou=0.0, overlap=0.0, chamfer=1.0, accuracy=1.0, completeness=1.0, fscore=0.0, covered=0.0, clean=0.0)     # only if the scorer itself fails
f32 = np.float32
MESH_N = 100                                        # the benchmark's mesh resolution per part


def _pow(x, y):                                     # benchmark: safe_pow
    return np.clip(np.clip(np.abs(x), f32(1e-3), f32(5e2)) ** y, f32(1e-3), f32(5e2))


def _mul(x, y):                                     # benchmark: safe_mul
    x = np.sign(x) * np.clip(np.abs(x), f32(1e-4), f32(1e6)); y = np.sign(y) * np.clip(np.abs(y), f32(1e-4), f32(1e6)); return x * y + f32(1e-4)


_AX = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (2, 0, 1)}


def _tb(prims):
    """taper (k, 2) and bend (k, 6) of a set of parts; zeros when the parts carry none."""
    k = len(prims["size"]); T = prims.get("taper"); B = prims.get("bend")
    return (np.zeros((k, 2)) if T is None else np.asarray(T, float).reshape(k, 2)), (np.zeros((k, 6)) if B is None else np.asarray(B, float).reshape(k, 6))


def _unbend(c, kb, al, axis):                       # benchmark: inverse_bending_axis (single precision); c = [x, y, z]
    if not abs(kb) > 1e-3: return c
    iu, iv, iw = _AX[axis]; u, v, w = c[iu], c[iv], c[iw]; inv = f32(1) / (kb + f32(1e-6))
    Rv = np.sqrt(u * u + v * v) * np.cos(al - np.arctan2(v, u)); gamma = np.arctan2(w, inv - Rv); r = inv - np.sqrt(w * w + (inv - Rv) ** 2)
    out = list(c); out[iu] = (u - (Rv - r) * np.cos(al)).astype(f32); out[iv] = (v - (Rv - r) * np.sin(al)).astype(f32); out[iw] = (inv * gamma).astype(f32); return out


def inside_count(prims, q):
    """prims: dict with size (k, 3), shape (k, 2), R (k, 3, 3), t (k, 3) and optionally taper (k, 2), bend (k, 6).
    -> int (len(q),): in how many parts each point lies.  (sqg6/grade.py, verbatim; e1)"""
    if NB and len(q) >= 2:
        T, B = _tb(prims)
        if not B.any():                             # (fast-shape) the same numbers in numba (parts without bends)
            return measures_nb.inside_count(np.ascontiguousarray(q, f32), np.ascontiguousarray(prims["size"], f32).reshape(-1, 3), np.ascontiguousarray(prims["shape"], f32).reshape(-1, 2),
                                            np.ascontiguousarray(prims["R"], f32).reshape(-1, 3, 3), np.ascontiguousarray(prims["t"], f32).reshape(-1, 3), np.ascontiguousarray(T, f32))
    out = np.zeros(len(q), np.int16); q = np.asarray(q, f32); T, B = _tb(prims); sg = lambda v: np.where(v > 0, f32(1), f32(-1)) * np.maximum(np.abs(v), f32(1e-6))
    with np.errstate(all="ignore"):
        for a, e, R, t, tp, bd in zip(np.asarray(prims["size"], f32), np.asarray(prims["shape"], f32), np.asarray(prims["R"], f32), np.asarray(prims["t"], f32), T.astype(f32), B.astype(f32)):
            X = sg((q - t) @ R); c = [X[:, 0], X[:, 1], X[:, 2]]
            r0 = np.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
            c = _unbend(_unbend(_unbend(c, bd[0], bd[1], "z"), bd[2], bd[3], "x"), bd[4], bd[5], "y"); x, y, z = c
            fx = sg(_mul(tp[0] / a[2], z) + f32(1)); fy = sg(_mul(tp[1] / a[2], z) + f32(1))        # tapering factors (1.0001 without tapering)
            x = x / fx; y = y / fy; e1, e2 = e
            F = _pow(_pow(x / a[0], f32(2)), f32(1) / e2) + _pow(_pow(y / a[1], f32(2)), f32(1) / e2)
            f = _pow(_pow(F, e2 / e1) + _pow(_pow(z / a[2], f32(2)), f32(1) / e1), -e1 / f32(2))
            out += _mul(r0, f32(1) - f) <= 0
    return out


def inside(prims, q):
    """-> bool (len(q),): inside at least one part."""
    return inside_count(prims, q) > 0


# ---------- the surface of the parts, as the benchmark meshes it ----------
def _angles(a1, a2, e, ta, tb, N):
    """N angles between ta and tb, spread so that the points of the superellipse are about equally spaced."""
    if NB and all(type(v) in (float, np.float64) for v in (a1, a2, e, ta, tb)): return measures_nb.angles(float(a1), float(a2), float(e), float(ta), float(tb), int(N), _TWO)
    xy = lambda th: (a1 * np.copysign(np.abs(np.cos(th)) ** e, np.cos(th)), a2 * np.copysign(np.abs(np.sin(th)) ** e, np.sin(th)))
    dist = lambda A, B: np.sqrt((A[0] - B[0]) ** 2 + (A[1] - B[1]) ** 2)
    th = np.empty(N); th[0] = ta; th[N - 1] = tb; stack = [(xy(ta), xy(tb), ta, tb, N - 2, 1)]
    while stack:
        A, B, a, b, n, off = stack.pop()
        if n <= 0: continue
        m = (a + b) / 2; C = xy(m); dA, dB = dist(A, C), dist(C, B); tot = dA + dB
        nA = n // 2 if tot < 1e-12 else int(round(dA / tot * (n - 1))); nB = n - nA - 1; th[nA + off] = m
        stack.append((A, C, a, m, nA, off)); stack.append((C, B, m, b, nB, off + nA + 1))
    return th


def _faces(N):
    J, I = np.meshgrid(np.arange(N - 1), np.arange(N - 1)); p1, p2, p3, p4 = I * N + J, I * N + J + 1, (I + 1) * N + J, (I + 1) * N + J + 1
    i = np.arange(N - 1); s1, s2, s3, s4 = i * N + N - 1, i * N, (i + 1) * N + N - 1, (i + 1) * N
    return np.concatenate([np.stack([p1, p2, p3], -1).reshape(-1, 3), np.stack([p3, p2, p4], -1).reshape(-1, 3), np.stack([s1, s2, s3], -1), np.stack([s3, s2, s4], -1),
                           np.array([[(N - 1) * N + N - 1, (N - 1) * N, N - 1], [N - 1, (N - 1) * N, 0]])])


_F = _faces(MESH_N)


def _bend(x, y, z, kb, al, axis):                    # benchmark: apply_bending_axis (double precision)
    if np.abs(kb) < 1e-3: return x, y, z
    c = [x, y, z]; iu, iv, iw = _AX[axis]; u, v, w = c[iu], c[iv], c[iw]
    r = np.sqrt(u ** 2 + v ** 2) * np.cos(al - np.arctan2(v, u)); inv = 1.0 / kb; gamma = w * kb; rho = inv - r; Rr = inv - rho * np.cos(gamma)
    c[iu] = u + (Rr - r) * np.cos(al); c[iv] = v + (Rr - r) * np.sin(al); c[iw] = rho * np.sin(gamma); return c[0], c[1], c[2]


def part_mesh(a, e, R, t, N=MESH_N, taper=None, bend=None):
    """Vertices (N*N, 3) and faces of one part's surface, tapered and bent as the benchmark's mesh is."""
    if NB and (bend is None or not np.any(np.abs(np.asarray(bend, float)[[0, 2, 4]]) >= 1e-3)) and all(np.asarray(v).dtype == np.float64 for v in (a, e, R, t)):
        au = _angles(a[0], a[1], e[1], -np.pi, np.pi, N); av = _angles(a[0], a[2], e[0], -np.pi / 2, np.pi / 2, N)
        tp = np.zeros(2) if taper is None else np.asarray(taper, float)
        V = measures_nb.part_mesh(np.ascontiguousarray(a, float), np.ascontiguousarray(e, float), np.ascontiguousarray(R, float), np.ascontiguousarray(t, float), np.ascontiguousarray(tp), taper is not None, au, av, N)
        return V, (_F if N == MESH_N else _faces(N))
    sg = lambda v, m: np.sign(v) * np.abs(v) ** m
    u = np.tile(_angles(a[0], a[1], e[1], -np.pi, np.pi, N), N); v = np.repeat(_angles(a[0], a[2], e[0], -np.pi / 2, np.pi / 2, N), N)
    x = a[0] * sg(np.cos(v), e[0]) * sg(np.cos(u), e[1]); y = a[1] * sg(np.cos(v), e[0]) * sg(np.sin(u), e[1]); z = a[2] * sg(np.sin(v), e[0]); x[:N] = 0.0; x[-N:] = 0.0
    if taper is not None: zn = z / a[2]; x = x * (taper[0] * zn + 1); y = y * (taper[1] * zn + 1)
    if bend is not None:
        x, y, z = _bend(x, y, z, bend[4], bend[5], "y"); x, y, z = _bend(x, y, z, bend[2], bend[3], "x"); x, y, z = _bend(x, y, z, bend[0], bend[1], "z")
    return np.stack([x, y, z], 1) @ np.asarray(R, float).T + t, (_F if N == MESH_N else _faces(N))


_PARTS = {}                                         # per-part triangle data, reused while the parts stay the same (b3)


def _part_tris(a, e, R, t, tp, bd):
    """(A, B - A, C - A, area) of one part's mesh triangles; cached on the part's numbers (same arithmetic as before)."""
    R = np.asarray(R, float)
    key = a.tobytes() + e.tobytes() + R.tobytes() + t.tobytes() + tp.tobytes() + bd.tobytes()
    hit = _PARTS.get(key)
    if hit is None:
        v, f = part_mesh(a, e, R, t, taper=tp, bend=bd)
        if NB: hit = measures_nb.tris(np.ascontiguousarray(v, float), f)
        else:
            A, B, C = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            BA, CA = B - A, C - A
            hit = (A, BA, CA, 0.5 * np.linalg.norm(np.cross(BA, CA), axis=1))
        if len(_PARTS) > 256: _PARTS.clear()
        _PARTS[key] = hit
    return hit


def surface_points(prims, n, rng):
    """n points drawn evenly by area from the surfaces of all parts (every part's whole surface).
    Same numbers as the grader's version; the per-part triangles are cached (b3)."""
    TP, BD = _tb(prims)
    T = [_part_tris(a, e, R, t, tp, bd) for a, e, R, t, tp, bd in zip(np.asarray(prims["size"], float), np.asarray(prims["shape"], float), prims["R"], np.asarray(prims["t"], float), TP, BD)]
    if NB:                                          # (fast-shape) gather from each part's arrays instead of joining them; same numbers
        area = np.concatenate([x[3] for x in T]); pick = np.searchsorted(np.cumsum(area), rng.random(n) * area.sum()); pick = np.minimum(pick, len(area) - 1)
        r1, r2 = rng.random(n), rng.random(n); flip = r1 + r2 > 1; r1[flip] = 1 - r1[flip]; r2[flip] = 1 - r2[flip]
        offs = np.cumsum([0] + [len(x[3]) for x in T]); part = np.searchsorted(offs, pick, side="right") - 1
        out = np.empty((n, 3), f32)
        for q, x in enumerate(T):
            sel = np.flatnonzero(part == q)
            if len(sel) == 0: continue
            loc = pick[sel] - offs[q]
            out[sel] = (x[0][loc] + r1[sel, None] * x[1][loc] + r2[sel, None] * x[2][loc]).astype(f32)
        return out
    A = np.concatenate([x[0] for x in T]); BA = np.concatenate([x[1] for x in T]); CA = np.concatenate([x[2] for x in T])
    area = np.concatenate([x[3] for x in T]); pick = np.searchsorted(np.cumsum(area), rng.random(n) * area.sum()); pick = np.minimum(pick, len(area) - 1)
    r1, r2 = rng.random(n), rng.random(n); flip = r1 + r2 > 1; r1[flip] = 1 - r1[flip]; r2[flip] = 1 - r2[flip]
    return (A[pick] + r1[:, None] * BA[pick] + r2[:, None] * CA[pick]).astype(f32)


_TREES = {}
_GTREES = {}


def _gtree(pts):
    """(fast-shape) knn_nb.Tree of the given points (same distances as the cKDTree), reused like _tree."""
    key = pts.tobytes()
    if key not in _GTREES:
        if len(_GTREES) > 4: _GTREES.clear()
        _GTREES[key] = knn_nb.Tree(pts)
    return _GTREES[key]




def _tree(pts):
    """cKDTree of the given points, reused across calls with the same points (b3)."""
    key = pts.tobytes()
    if key not in _TREES:
        if len(_TREES) > 4: _TREES.clear()
        _TREES[key] = cKDTree(pts)
    return _TREES[key]


def surface(prims, pts):
    """Chamfer distance and F-score of the parts' surface against the given points `pts` (the program's input)."""
    pts = np.asarray(pts, f32)
    if len(prims["size"]) == 0:
        d = float(np.linalg.norm(pts - pts.mean(0), axis=1).mean()); return dict(chamfer=d, accuracy=d, completeness=d, fscore=0.0)
    T, B = _tb(prims)
    seed = int.from_bytes(hashlib.sha1(b"".join(np.ascontiguousarray(np.asarray(prims[k], f32)).tobytes() for k in ("size", "shape", "R", "t")) + (T.astype(f32).tobytes() + B.astype(f32).tobytes() if (T.any() or B.any()) else b"")).digest()[:8], "little")   # plain parts: the same draw as without the two fields
    S = surface_points(prims, len(pts), np.random.default_rng(seed)); S = S[np.isfinite(S).all(1)]
    if len(S) == 0: d = float(np.linalg.norm(pts - pts.mean(0), axis=1).mean()); return dict(chamfer=d, accuracy=d, completeness=d, fscore=0.0)
    if NB: comp = knn_nb.nn_dist(np.asarray(S, np.float64), np.asarray(pts, np.float64)); acc = _gtree(pts).dist(S)
    else: comp = cKDTree(S).query(pts)[0]; acc = _tree(pts).query(S)[0]
    rec, pre = float((comp <= 0.01).mean()), float((acc <= 0.01).mean())
    return dict(chamfer=float(0.5 * (comp.mean() + acc.mean())), accuracy=float(acc.mean()), completeness=float(comp.mean()), fscore=2 * pre * rec / (pre + rec + 1e-6))


def score(prims, q, occ, pts=None):
    """All measures of one object.  q, occ: the labelled query points; pts: the points the program was given (without
    them the surface measures are left out)."""
    out = dict(iou=0.0, overlap=0.0, covered=0.0, clean=0.0)
    if pts is not None: out.update(surface(prims, pts))
    if len(prims["size"]):
        c = inside_count(prims, q); p = c > 0; inter = float((p & occ).sum()); n_in = float(p.sum())
        out.update(iou=inter / max(float((p | occ).sum()), 1e-6), overlap=float((c > 1).sum()) / max(n_in, 1.0), covered=inter / max(float(occ.sum()), 1.0), clean=inter / max(n_in, 1.0))
    return out


def as_dict(prims):
    """list of Primitive -> the dict the grader takes, rounded to single precision like the harness (taper and bend
    included)."""
    return dict(size=np.array([p.size for p in prims], f32).reshape(-1, 3), shape=np.array([np.clip(p.shape, 0.1, 1.9) for p in prims], f32).reshape(-1, 2),
                R=np.array([p.R for p in prims], f32).reshape(-1, 3, 3), t=np.array([p.t for p in prims], f32).reshape(-1, 3),
                taper=np.array([p.taper for p in prims], f32).reshape(-1, 2), bend=np.array([p.bend for p in prims], f32).reshape(-1, 6))
