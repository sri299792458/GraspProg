"""Grasp candidates from parts (a2).  Sees only the parts.

surface(parts, rng)    -> points on the outer surface of the union of parts, with outward normals and the index of the
                          part each lies on, roughly area-uniform.
chord_width(S, N, idx) -> width of the material along -normal from the surface points idx (first opposite-facing point).
candidates(S, N, rng, .) -> antipodal gripper poses: closing axis = outward normal at an anchor point whose chord fits
                          the gripper, approaches evenly spread round it, centred on the material between the pads,
                          pushed in to a label-like depth, kept only if no surface point lies inside the convex hull of
                          a gripper piece (collide.PIECES) grown by hull_pad and at least 3 lie between the pads.
Gripper frame: base at the origin, approach +z, fingers close along x (hand.py: pads at x = +-PAD_X, z PAD_Z0 .. TIP_Z).
The gripper's dimensions are in hand.py; the `gripper` argument of the entry points is not read.
"""
import numpy as np
from scipy.spatial import cKDTree
import collide
import hand
from sqg4.contract import implicit_local

# the gripper's measurements are in hand.py (the hand switch); the names below are those this file always used
PAD_X, FING_OUT, FING_Y, PALM_Z, TIP_Z = hand.PAD_X, hand.FING_OUT, hand.FING_Y, hand.PAD_Z0, hand.TIP_Z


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
        for j, Q in enumerate(parts):
            if j != i: keep &= implicit_local(Q, (p - Q.t) @ Q.R) > 0.98
        S.append(p[keep]); N.append(nn[keep]); I.append(np.full(int(keep.sum()), i))
    S = np.concatenate(S) if S else np.zeros((0, 3)); N = np.concatenate(N) if N else np.zeros((0, 3)); I = np.concatenate(I) if I else np.zeros(0, int)
    if len(S) == 0: return S, N, I
    # voxel thinning: one point per cell
    key = np.floor(S / spacing).astype(np.int64); _, idx = np.unique(key, axis=0, return_index=True)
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


def chord_width(S, N, idx, r_cyl=0.004, max_w=hand.OPEN, cos_opp=-0.3, seg=0.008):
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



def _box_hits(X, Y, Z, box, m, rows):
    """points of the (poses, points) arrays inside a piece's preselection box grown by m, for the poses where rows is
    True -> (pose index, point index), ordered by pose"""
    lo, hi = box
    return np.nonzero((X > lo[0] - m) & (X < hi[0] + m) & (Y > lo[1] - m) & (Y < hi[1] + m) & (Z > lo[2] - m) & (Z < hi[2] + m) & rows[:, None])


def _closed_hits(P, step, C, pad, block=4096):
    """points P (n, 3) against a finger link closed to the per-point closing step `step` (hand.CLOSED entry C): inside its
    planes grown by pad"""
    out = np.zeros(len(P), bool); P = P.astype(np.float64)
    for b0 in range(0, len(P), block):
        E = C["EQ"][step[b0:b0 + block]]
        out[b0:b0 + block] = (np.einsum("nj,nmj->nm", P[b0:b0 + block], E[:, :, :3]) + E[:, :, 3] <= pad).all(1)
    return out


def _centre_numpy(Lx, Ly, Lz, z_target, m, pad, iters, adv):
    k_ = len(Lx)
    # 1) centre on the material between the finger planes (only points with |y| < finger half-thickness + margin)
    kk, nn = np.nonzero(np.abs(Ly) < FING_Y + m); ly = Ly[kk, nn]; lx = Lx[kk, nn]; lz = Lz[kk, nn]
    bandy = np.abs(ly) < FING_Y
    sx = np.zeros(k_, np.float32); sz = np.zeros(k_, np.float32); dzk = np.zeros(k_, np.float32)
    for it in range(iters):
        x = lx - sx[kk]; zz = lz - sz[kk]
        band = bandy & (np.abs(x) < FING_OUT) & (zz > hand.BAND_Z0 + dzk[kk] if adv else zz > hand.BAND_Z0) & (zz < TIP_Z + dzk[kk] if adv else zz < TIP_Z)
        kb = kk[band]; has = np.bincount(kb, minlength=k_) > 0
        xmin = np.where(has, _segmin(x[band], kb, k_, np.float32(1)), 0); xmax = np.where(has, _segmax(x[band], kb, k_, np.float32(-1)), 0)
        zmin = _segmin(zz[band], kb, k_, np.float32(1.0))
        if adv:      # the depth keeps its distance to the closed fingertips: z_target + dz(width of the material)
            dzk = np.where(has, hand.dz(np.maximum(xmax - xmin, 0)), 0).astype(np.float32)
            sx = sx + np.where(has, (xmin + xmax) / 2, 0); sz = sz + np.where(has, zmin - (np.float32(z_target) + dzk), 0)
        else:
            sx = sx + np.where(has, (xmin + xmax) / 2, 0); sz = sz + np.where(has, zmin - z_target, 0)
        if hand.CENTRE_TOL is not None:   # stop once no pose of the chunk moved by more than CENTRE_TOL in this pass
            mv = np.maximum(np.abs(np.where(has, (xmin + xmax) / 2, 0)), np.abs(np.where(has, zmin - (np.float32(z_target) + dzk if adv else z_target), 0)))
            if not len(mv) or float(mv.max()) <= hand.CENTRE_TOL: break
    x = lx - sx[kk]; zz = lz - sz[kk]; ax, ay = np.abs(x), np.abs(ly)
    between = (ax < PAD_X) & (ay < FING_Y) & (zz > PALM_Z) & (zz < TIP_Z)
    kb = kk[between]; nb = np.bincount(kb, minlength=k_)
    ok = nb >= 3
    half = None
    if adv:
        # the faces close until, grown by the pad, they meet the material: the widest material (largest |x| inside
        # the open faces) within the faces' y half width + pad and their closed z span (advanced by the pose's dz) + pad
        d_ = dzk[kk]
        sweep = (ax < PAD_X) & (ay < FING_Y + pad) & (zz > PALM_Z + d_ - pad) & (zz < TIP_Z + d_ + pad)
        ks = kk[sweep]; half = _segmax(ax[sweep], ks, k_, np.float32(0))
    return sx, sz, dzk, ok, half


def candidates(S, N, rng, n_total=12000, n_pool=3000, max_w=hand.MAX_W, z_target=hand.Z_TARGET, margin=0.002, chunk=128, iters=hand.CENTRE_ITERS, hull_pad=None, anchors=None, *, kernels=None):
    """Antipodal candidates -> R (K,3,3), t (K,3), dict(anchor = index into S of each kept pose's anchor, dz = per kept
    pose how far the fingertips advance when the hand closes on it (0 for a hand without linkage)).
    Anchors: n_pool random surface points, kept if the chord along -normal fits the gripper (chord_width < max_w);
    n_total candidates spread over the kept anchors.  Each candidate: closing axis x = outward normal at the anchor,
    approach z across x, the approaches of one anchor evenly spaced round it (random offset).  Start with the anchor
    at x = +1 cm, z = z_target, then repeat: centre the material between the finger planes in x, move along z so the
    nearest such material sits at z_target; hand.CENTRE_ITERS passes (Franka 3), stopping early once no pose of a chunk
    moves by more than hand.CENTRE_TOL (lab hand; None = always all passes) (a linkage hand, hand.ADVANCE: at z_target + dz(w), w = the x extent of that
    material, so that the depth keeps its distance to the fingertips of the CLOSED hand).  Kept if no surface point is
    inside a gripper piece and at least 3 points lie between the pads.  A piece is hit by a point inside its
    preselection box (hand.py, grown by margin) and, with hull_pad (a3; the grasp step always gives it), also inside its
    convex hull (collide.PIECES) grown by hull_pad [m].
    Linkage hand only: each finger link is tested once more where it is when the fingers have closed on the pose's
    material between the pads, stopped hull_pad before it (hand.closed_step; the tips advance and the links move).
    anchors (a1's second pass): surface point indices to use as anchors instead of n_pool random ones."""
    if len(S) < 10: return np.zeros((0, 3, 3)), np.zeros((0, 3)), {}
    pool = rng.permutation(len(S))[:n_pool] if anchors is None else np.asarray(anchors)       # anchors: a1's second pass
    good = pool[chord_width(S, N, pool) < max_w]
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
    test_candidates = getattr(kernels, "test_candidates", None)
    if test_candidates is not None:
        sx, sz, dz, ok = test_candidates(S, Rm, t, z_target, m, hull_pad, chunk, iters)
        shifted = t + Rm[:, :, 0] * sx[:, None] + Rm[:, :, 2] * sz[:, None]
        return Rm[ok], shifted[ok], {"anchor": ai[ok], "dz": dz[ok].astype(np.float64)}
    S32 = S.astype(np.float32)
    keepR, keept, keepa, keepd = [], [], [], []
    adv = hand.ADVANCE is not None
    for s0 in range(0, K, chunk):
        Rk = Rm[s0:s0 + chunk]; R_ = Rk.astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32); k_ = len(R_)
        tl = np.einsum("ki,kij->kj", t_, R_)
        # (k, n): pose-major (c6), the same numbers as S32 @ R.T, so pairs come out ordered by pose
        ST = S32.T
        Lx = R_[:, :, 0] @ ST - tl[:, 0:1]; Ly = R_[:, :, 1] @ ST - tl[:, 1:2]; Lz = R_[:, :, 2] @ ST - tl[:, 2:3]
        pad = m if hull_pad is None else hull_pad
        if kernels is None:
            sx, sz, dzk, ok, half = _centre_numpy(Lx, Ly, Lz, z_target, m, pad, iters, adv)
        else:
            sx, sz, dzk, ok, half = kernels.centre(Lx, Ly, Lz, z_target, m, pad, iters)
        # 2) the pieces of the open gripper (hand.PIECES: Franka hand, -x finger, +x finger; lab hand body, finger links),
        #    each only for poses still alive
        X = Lx - sx[:, None]; Y = Ly; Z = Lz - sz[:, None]         # gripper-frame coordinates of the shifted poses
        if kernels is not None:
            kernels.reject_open(X, Y, Z, ok, m, hull_pad)
        else:
            for p in collide.PIECES:
                if not ok.any(): break
                r, c = _box_hits(X, Y, Z, p["box"], m, ok)
                if hull_pad is not None and len(r):   # a3: points in the box are tested against the piece's hull (+hull_pad)
                    P_ = np.stack([X[r, c], Y[r, c], Z[r, c]], 1); eq = p["eq"]
                    r = r[(P_ @ eq[:, :3].T + eq[:, 3] <= hull_pad).all(1)]
                ok &= np.bincount(r, minlength=k_) == 0
        # 3) linkage hand: the finger links where they are once the fingers have closed on the material between the pads
        if adv:
            step = hand.closed_step(half.astype(np.float64) + pad)
            if kernels is not None:
                kernels.reject_closed(X, Y, Z, ok, m, pad, step)
            else:
                for C in hand.CLOSED:
                    if not ok.any(): break
                    r, c = _box_hits(X, Y, Z, (C["lo"], C["hi"]), m, ok)
                    if len(r):
                        r = r[_closed_hits(np.stack([X[r, c], Y[r, c], Z[r, c]], 1), step[r], C, pad)]
                    ok &= np.bincount(r, minlength=k_) == 0
        tk = t[s0:s0 + chunk] + Rk[:, :, 0] * sx[:, None] + Rk[:, :, 2] * sz[:, None]
        keepR.append(Rk[ok]); keept.append(tk[ok]); keepa.append(ai[s0:s0 + chunk][ok]); keepd.append(dzk[ok].astype(np.float64))
    return np.concatenate(keepR), np.concatenate(keept), {"anchor": np.concatenate(keepa), "dz": np.concatenate(keepd)}
