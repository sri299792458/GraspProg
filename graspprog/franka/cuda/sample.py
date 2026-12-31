"""Grasp candidates from parts (a2).  Sees only the parts.

surface(parts, rng)    -> points on the outer surface of the union of parts, with outward normals and the index of the
                          part each lies on, roughly area-uniform.
chord_width(S, N, idx) -> width of the material along -normal from the surface points idx (first opposite-facing point).
candidates(S, N, rng, .) -> antipodal gripper poses: closing axis = outward normal at an anchor point whose chord fits
                          the gripper, approaches evenly spread round it, centred on the material between the pads,
                          pushed in to a label-like depth, kept only if no surface point lies inside the convex hull of
                          a gripper piece (collide.PIECES) grown by hull_pad and at least 3 lie between the pads.
Gripper frame (contract): base at the origin, approach +z, fingers close along x, pads at x = +-0.04, z 0.066 .. 0.1122.
The gripper's dimensions are the constants below; the `gripper` argument of the entry points is not read.
"""
import numpy as np
from scipy.spatial import cKDTree
import collide
import kern
import kgpu
import kfit
from sqg4.contract import implicit_local

# gripper boxes (from GRIPPER_MESH): fingers |x| 0.040..0.066, |y| < 0.0105, z 0.0585..0.1122; hand |x| < 0.104,
# |y| < 0.032, z -0.026..0.066
PAD_X, FING_OUT, FING_Y, PALM_Z, TIP_Z = 0.040, 0.066, 0.0105, 0.066, 0.1122
HAND_X, HAND_Y, HAND_Z0 = 0.104, 0.032, -0.026


def _spow(c, e):
    return np.sign(c) * np.abs(c) ** e


def _grad_local(P, xl):
    a = P.size; e1, e2 = P.shape
    u = np.maximum(np.abs(xl) / a, 1e-9)
    A = u[:, 0] ** (2 / e2) + u[:, 1] ** (2 / e2)
    k = (2 / e1) * np.maximum(A, 1e-12) ** (e2 / e1 - 1)
    g = np.stack([k * u[:, 0] ** (2 / e2 - 1) / a[0], k * u[:, 1] ** (2 / e2 - 1) / a[1],
                  (2 / e1) * u[:, 2] ** (2 / e1 - 1) / a[2]], 1) * np.sign(xl + 1e-15)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)


def _part_points(P, n, rng):
    """Points on one superquadric: radial projection of points on its bounding box surface, plus the parametric form."""
    a = P.size; e1, e2 = P.shape
    # box-surface points, area-weighted per face
    areas = np.array([a[1] * a[2], a[0] * a[2], a[0] * a[1]]); f = rng.choice(3, n, p=areas / areas.sum())
    q = rng.uniform(-1, 1, (n, 3)) * a; q[np.arange(n), f] = a[f] * rng.choice([-1, 1], n)
    Fq = implicit_local(P, q); x1 = q * np.maximum(Fq, 1e-12)[:, None] ** (-e1 / 2)
    eta = rng.uniform(-np.pi / 2, np.pi / 2, n); om = rng.uniform(-np.pi, np.pi, n)
    x2 = np.stack([a[0] * _spow(np.cos(eta), e1) * _spow(np.cos(om), e2), a[1] * _spow(np.cos(eta), e1) * _spow(np.sin(om), e2),
                   a[2] * _spow(np.sin(eta), e1)], 1)
    xl = np.concatenate([x1, x2]); xl = xl[np.isfinite(xl).all(1)]
    return xl @ P.R.T + P.t, _grad_local(P, xl) @ P.R.T


def surface(parts, rng, spacing=0.004, max_pts=4000):
    """-> S (n, 3) points on the outer surface of the union of the parts, N (n, 3) outward unit normals, I (n,) the
    index of the part each point lies on (c3).  About one point per cube of side `spacing` [m]; the spacing grows on
    large objects so that roughly max_pts points come out.  rng: the grasp step's random generator."""
    tot = sum(8 * (P.size[0] * P.size[1] + P.size[1] * P.size[2] + P.size[0] * P.size[2]) for P in parts) * 0.6
    spacing = max(spacing, np.sqrt(tot / max_pts))
    S, N, I = [], [], []
    for i, P in enumerate(parts):
        a = P.size; area = 8 * (a[0] * a[1] + a[1] * a[2] + a[0] * a[2])
        n = int(np.clip(3 * area / spacing ** 2, 300, 40000))
        p, nn = _part_points(P, n, rng)
        keep = np.ones(len(p), bool)
        pc = np.ascontiguousarray(p, np.float64)
        for j, Q in enumerate(parts):           # compiled: keep &= implicit_local(Q, (p - Q.t) @ Q.R) > 0.98, the same numbers
            if j != i: kfit.outside_and(pc, np.ascontiguousarray(Q.t, np.float64), np.ascontiguousarray(Q.R, np.float64), np.ascontiguousarray(Q.size, np.float64),
                                        float(Q.shape[0]), float(Q.shape[1]), 0.98, keep)
        S.append(p[keep]); N.append(nn[keep]); I.append(np.full(int(keep.sum()), i))
    S = np.concatenate(S) if S else np.zeros((0, 3)); N = np.concatenate(N) if N else np.zeros((0, 3)); I = np.concatenate(I) if I else np.zeros(0, int)
    if len(S) == 0: return S, N, I
    # voxel thinning: one point per cell
    key = np.floor(S / spacing).astype(np.int64)
    # np.unique(key, axis=0, return_index=True) on one int64 key with the same (lexicographic) order: the same indices
    k0 = key - key.min(0); span = k0.max(0) + 1
    if float(span[0]) * float(span[1]) * float(span[2]) < 2.0 ** 62:
        _, idx = np.unique((k0[:, 0] * span[1] + k0[:, 1]) * span[2] + k0[:, 2], return_index=True)
    else:
        _, idx = np.unique(key, axis=0, return_index=True)
    return S[idx], N[idx], I[idx]


def _frames(z, roll):
    """Rotation matrices with third column z and roll angle about it."""
    t = np.where(np.abs(z[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    x0 = np.cross(t, z); x0 /= np.linalg.norm(x0, axis=1, keepdims=True); y0 = np.cross(z, x0)
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    x = c * x0 + s * y0; y = np.cross(z, x)
    return np.stack([x, y, z], 2)


def _seg(red, v, k, K, fill):
    """Per-segment min/max of v by segment id k, fill where a segment is empty.  k sorted (c6): reduceat over the
    runs of k, the same numbers as ufunc.at, ~10x faster; unsorted k falls back to ufunc.at."""
    out = np.full(K, fill, v.dtype)
    if len(k) == 0: return out
    if (k[1:] >= k[:-1]).all():
        st = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]); ks = k[st]
        out[ks] = red(out[ks], red.reduceat(v, st))
    else:
        red.at(out, k, v)
    return out


def _segmin(v, k, K, fill):
    return _seg(np.minimum, v, k, K, fill)


def _segmax(v, k, K, fill):
    return _seg(np.maximum, v, k, K, fill)


def chord_width(S, N, idx, r_cyl=0.004, max_w=0.08, cos_opp=-0.3, seg=0.008):
    """Width of the material along -normal from each anchor S[idx]: distance to the first point (within r_cyl of
    the line) whose normal faces the other way.  inf when none within max_w (a value between max_w and max_w + r_cyl
    may also come back as inf; callers only compare it with max_w or less).
    The cylinder is covered by small balls along the line (c6): the same hits as one large ball, ~10x fewer pairs."""
    p, n = S[idx], N[idx]; k = len(idx)
    m = int(np.ceil(max_w / seg)); rr = float(np.hypot(seg / 2, r_cyl)) * (1 + 1e-6)
    C = (p[None] - n[None] * ((np.arange(m) + 0.5) * seg)[:, None, None]).reshape(-1, 3)
    pr = cKDTree(C).sparse_distance_matrix(cKDTree(S), rr, output_type="ndarray")
    ai, qi = pr["i"].astype(np.int64) % k, pr["j"].astype(np.int64)
    d = S[qi] - p[ai]; s_ = -(d * n[ai]).sum(1); rad = np.linalg.norm(d + s_[:, None] * n[ai], axis=1)
    hit = (rad < r_cyl) & (s_ > 0.0005) & ((N[qi] * n[ai]).sum(1) < cos_opp)
    return _seg(np.minimum, s_[hit], ai[hit], k, np.inf)

def candidates(S, N, rng, n_total=12000, n_pool=3000, max_w=0.078, z_target=0.082, margin=0.002, chunk=128, iters=3, hull_pad=None, anchors=None):
    """Antipodal candidates -> R (K,3,3), t (K,3), dict(anchor = index into S of each kept pose's anchor).
    Anchors: n_pool random surface points, kept if the chord along -normal fits the gripper (chord_width < max_w);
    n_total candidates spread over the kept anchors.  Each candidate: closing axis x = outward normal at the anchor,
    approach z across x, the approaches of one anchor evenly spaced round it (random offset).  Start with the anchor
    at x = +1 cm, z = z_target, then repeat: centre the material between the finger planes in x, move along z so the
    nearest such material sits at z_target.  Kept if no surface point is inside the finger or hand boxes (+margin) and
    at least 3 points lie between the pads.  hull_pad (a3; the grasp step always gives it): the boxes, grown by
    max(margin, hull_pad), only preselect points, and a point hits when it lies inside the convex hull of a
    gripper-mesh piece (collide.PIECES: 0 hand, 1 finger -x, 2 finger +x) grown by hull_pad [m].
    anchors (a1's second pass): surface point indices to use as anchors instead of n_pool random ones."""
    if len(S) < 10: return np.zeros((0, 3, 3)), np.zeros((0, 3)), {}
    pool = rng.permutation(len(S))[:n_pool] if anchors is None else np.asarray(anchors)       # anchors: a1's second pass
    good = pool[kern.chord_ok(np.ascontiguousarray(S, np.float64), np.ascontiguousarray(N, np.float64), np.ascontiguousarray(pool, np.int64), 0.004, float(max_w), -0.3)]   # = chord_width(S, N, pool) < max_w
    if len(good) == 0: good = pool
    per = int(np.clip(np.ceil(n_total / len(good)), 1, 16))
    ai = np.repeat(good, per); K = len(ai)
    rank = np.tile(np.arange(per), len(good))
    ang = np.repeat(rng.uniform(0, 2 * np.pi, len(good)), per) + 2 * np.pi * rank / per
    n = max(n_total, len(good)); ai, ang = ai[:n], ang[:n]; K = len(ai)
    x = N[ai]
    z = _frames(x, ang)[:, :, 0]                            # a unit vector across x at angle ang
    Rm = np.stack([x, np.cross(z, x), z], 2)
    t = S[ai] - x * 0.01 - z * z_target
    m = margin if hull_pad is None else max(margin, hull_pad)
    # pose test on the GPU (kgpu.py, single precision) or compiled (kern.py); the numpy original is _pose_test_numpy below
    P = collide.PIECES
    ok, sx, sz = (kgpu.candidates_test if kgpu.OK else kern.candidates_test)(np.ascontiguousarray(S, np.float32), np.ascontiguousarray(Rm, np.float32), np.ascontiguousarray(t, np.float32),
                                      float(z_target), float(m), hull_pad is not None, float(hull_pad or 0.0), False, np.ones(len(S), bool),
                                      P[0]["eq"], P[1]["eq"], P[2]["eq"], int(chunk), int(iters),
                                      PAD_X, FING_OUT, FING_Y, PALM_Z, TIP_Z, HAND_X, HAND_Y, HAND_Z0)
    tk = t + Rm[:, :, 0] * sx[:, None] + Rm[:, :, 2] * sz[:, None]
    return Rm[ok], tk[ok], {"anchor": ai[ok]}


def _pose_test_numpy(S, Rm, t, ai, z_target, m, hull_pad, chunk=128, iters=3):
    """The numpy original of kern.candidates_test, kept for reference and for checks: the pose test of `candidates`
    for start poses (Rm, t) with anchors ai -> the kept R, t and dict(anchor)."""
    K = len(ai); S32 = S.astype(np.float32)
    keepR, keept, keepa = [], [], []
    for s0 in range(0, K, chunk):
        Rk = Rm[s0:s0 + chunk]; R_ = Rk.astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32); k_ = len(R_)
        tl = np.einsum("ki,kij->kj", t_, R_)
        # (k, n): pose-major (c6), the same numbers as S32 @ R.T, so pairs come out ordered by pose
        ST = S32.T
        Lx = R_[:, :, 0] @ ST - tl[:, 0:1]; Ly = R_[:, :, 1] @ ST - tl[:, 1:2]; Lz = R_[:, :, 2] @ ST - tl[:, 2:3]
        # 1) centre on the material between the finger planes (only points with |y| < finger half-thickness + margin)
        kk, nn = np.nonzero(np.abs(Ly) < FING_Y + m); ly = Ly[kk, nn]; lx = Lx[kk, nn]; lz = Lz[kk, nn]
        bandy = np.abs(ly) < FING_Y
        sx = np.zeros(k_, np.float32); sz = np.zeros(k_, np.float32)
        for it in range(iters):
            x = lx - sx[kk]; zz = lz - sz[kk]
            band = bandy & (np.abs(x) < FING_OUT) & (zz > PALM_Z - 0.03) & (zz < TIP_Z)
            kb = kk[band]; has = np.bincount(kb, minlength=k_) > 0
            xmin = np.where(has, _segmin(x[band], kb, k_, np.float32(1)), 0); xmax = np.where(has, _segmax(x[band], kb, k_, np.float32(-1)), 0)
            zmin = _segmin(zz[band], kb, k_, np.float32(1.0))
            sx = sx + np.where(has, (xmin + xmax) / 2, 0); sz = sz + np.where(has, zmin - z_target, 0)
        x = lx - sx[kk]; zz = lz - sz[kk]; ax, ay = np.abs(x), np.abs(ly)
        fing = (ax > PAD_X - m) & (ax < FING_OUT + m) & (zz > 0.0585 - m) & (zz < TIP_Z + m)
        if hull_pad is not None:     # a3: points in the finger boxes are tested against the finger hulls (+hull_pad)
            fi = np.flatnonzero(fing); P_ = np.stack([x[fi], ly[fi], zz[fi]], 1); inh = np.zeros(len(fi), bool)
            for piece, s_ in ((1, P_[:, 0] < 0), (2, P_[:, 0] >= 0)):
                if s_.any(): eq = collide.PIECES[piece]["eq"]; inh[s_] = (P_[s_] @ eq[:, :3].T + eq[:, 3] <= hull_pad).all(1)
            fing = np.zeros_like(fing); fing[fi[inh]] = True
        between = (ax < PAD_X) & (ay < FING_Y) & (zz > PALM_Z) & (zz < TIP_Z)
        kb = kk[between]; nb = np.bincount(kb, minlength=k_)
        ok = (np.bincount(kk[fing], minlength=k_) == 0) & (nb >= 3)
        # 2) the hand, only for poses still alive
        alive = np.flatnonzero(ok)
        if len(alive):
            kh, nh = np.nonzero(np.abs(Ly[alive]) < HAND_Y + m); kh = alive[kh]
            hx = Lx[kh, nh] - sx[kh]; hz = Lz[kh, nh] - sz[kh]
            hand = (np.abs(hx) < HAND_X + m) & (hz > HAND_Z0 - m) & (hz < PALM_Z + m)
            if hull_pad is not None:  # a3: points in the hand box are tested against the hand hull (+hull_pad)
                hi_ = np.flatnonzero(hand); P_ = np.stack([hx[hi_], Ly[kh[hi_], nh[hi_]], hz[hi_]], 1); eq = collide.PIECES[0]["eq"]
                hand = np.zeros_like(hand); hand[hi_[(P_ @ eq[:, :3].T + eq[:, 3] <= hull_pad).all(1)]] = True
            ok &= np.bincount(kh[hand], minlength=k_) == 0
        tk = t[s0:s0 + chunk] + Rk[:, :, 0] * sx[:, None] + Rk[:, :, 2] * sz[:, None]
        keepR.append(Rk[ok]); keept.append(tk[ok]); keepa.append(ai[s0:s0 + chunk][ok])
    return np.concatenate(keepR), np.concatenate(keept), {"anchor": np.concatenate(keepa)}
