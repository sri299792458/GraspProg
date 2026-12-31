"""(n3) Plates around an empty middle -> one solid.

Why: lamp shades (square, pyramid, drum), hollow cabinets and speaker boxes are thin walls in the true object, so
every IoU-driven step (greedy, refine, prune) draws them as a ring of plates or petals around nothing; the network
draws one solid, which reads as the object.  This step runs after the last refine and judges by the surfaces only:
a group of plates is replaced by ONE (tapered) solid when that solid's surface lies on the given points about as well.

How:
  1. Cavities: free voxels of a 64^3 grid from which >= CAV_THR of the rays (98 directions) are stopped by the given
     points (enclose.score), in pieces of >= CAV_MIN voxels that the parts mostly leave empty (< CAV_FILLED inside).
  2. Group: the parts that touch the cavity (>= TOUCH of the cavity's grown voxels inside them) and lie mostly in the
     cavity's box grown by GROW (>= IN_BOX of their own volume).  At least 2 parts.
  3. Solid: given points near the group (F < NEAR for some group part) -> one part, frames: upright (local z = world y,
     x along the points' main horizontal axis) and the points' principal axes (z = each axis in turn); centre and
     half-lengths from the points' 1-99% range, taper along z from a line fitted to the half-widths of SLICES height
     slices; exponents from SHAPES.  The candidate with the smallest exact Chamfer distance of the whole object wins.
  4. Kept when the whole object's Chamfer distance (measures.surface, the grader's) rises by <= MAX_DCH and the solid
     holds >= COVER of the cavity.  No IoU test: the truth is the hollow shell, the picture is what counts.
"""
import numpy as np
from scipy import ndimage
from primitive import Primitive, implicit
import enclose, measures

CAV_THR, CAV_MIN, CAV_FILLED = 0.8, 20, 1.01
TOUCH, GROW, IN_BOX = 3, 3, 0.6
NEAR, SLICES = 1.5, 6
SHAPES = ((0.2, 0.2), (0.2, 1.0), (0.2, 0.5))   # flat ends; square, round or rounded-square outline
SWALLOWED = 0.6
POLISH, HOPELESS = 6, (0.04, 0.3)      # candidates polished; groups whose best plain candidate is this far off are skipped
LONG, OUT_MAX_LONG = 2.5, 0.03
AIR, DEEP, BURIED = 0.75, 0.04, 0.03
SIDE, OUT_D, ACC_SIDE, OUT_MAX, COVER, MIN_GROUP = 0.85, 0.03, 0.015, 0.05, 0.6, 3
DEBUG = False


def _interior(p, n, rng):
    """n points uniform in the part (rejection from its tapered bounding box)."""
    ext = np.asarray(p.size) * np.array([1 + abs(p.taper[0]), 1 + abs(p.taper[1]), 1.0])
    X = (rng.uniform(-1, 1, (n, 3)) * ext) @ np.asarray(p.R).T + p.t
    return X[implicit(p, X) < 1]


def _frames(Z):
    c = Z.mean(0)
    ev, V = np.linalg.eigh(np.cov((Z - c).T))
    out = []
    # upright: local z = world y, local x = main horizontal axis of the points
    H = Z[:, [0, 2]] - c[[0, 2]]
    e2, V2 = np.linalg.eigh(np.cov(H.T)); u = V2[:, 1]
    ex = np.array([u[0], 0.0, u[1]]); ez = np.array([0.0, 1.0, 0.0]); ey = np.cross(ez, ex)
    out.append(np.stack([ex, ey, ez], 1))
    for j in range(3):                                   # principal axes, each as local z
        z = V[:, j]; x = V[:, (j + 1) % 3]; y = np.cross(z, x)
        out.append(np.stack([x, y, z], 1))
    return out


def _fit(Z, R):
    """Tapered box-like part in frame R fitted to points Z: centre/half-lengths from 1-99% ranges, taper from slices."""
    L = Z @ R
    lo, hi = np.quantile(L, 0.01, 0), np.quantile(L, 0.99, 0)
    c = (lo + hi) / 2; a = np.maximum((hi - lo) / 2, 1e-3)
    zs = (L[:, 2] - c[2]) / a[2]
    k = np.zeros(2); w0 = a[:2].copy()
    edges = np.linspace(-1, 1, SLICES + 1)
    rows = []
    for i in range(SLICES):
        m = (zs >= edges[i]) & (zs <= edges[i + 1])
        if m.sum() < 8: continue
        q0, q1 = np.quantile(L[m, :2], 0.02, 0), np.quantile(L[m, :2], 0.98, 0)
        rows.append(((edges[i] + edges[i + 1]) / 2, (q1 - q0) / 2))
    if len(rows) >= 3:
        zz = np.array([r[0] for r in rows]); W = np.array([r[1] for r in rows])
        for d in range(2):
            s, b = np.polyfit(zz, W[:, d], 1)            # half-width = b + s * z (z in units of a3)
            if b > 1e-3:
                w0[d] = b; k[d] = np.clip(s / b, -0.9, 0.9)
    t = R @ c
    return np.array([w0[0], w0[1], a[2]]), k, t


def _rodrigues(w):
    th = float(np.sqrt(w @ w))
    if th < 1e-12: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _sr1(Z, t, R, a, e, k):
    """Signed radial distance of the points Z to ONE tapered part (same quantity as sqfit.signed_radial, without its
    per-row broadcasting; the un-tapered point, the taper factor held at >= 0.05 beyond the tip)."""
    xl = (Z - t) @ R
    zn = xl[:, 2] / a[2]
    xl = np.stack([xl[:, 0] / np.maximum(1 + k[0] * zn, 0.05), xl[:, 1] / np.maximum(1 + k[1] * zn, 0.05), xl[:, 2]], 1)
    u = np.maximum(np.abs(xl), 1e-9) / a; e1, e2 = e
    F = ((u[:, 0] ** (2 / e2) + u[:, 1] ** (2 / e2)) ** (e2 / e1) + u[:, 2] ** (2 / e1))
    return np.sqrt((xl * xl).sum(1)) * (1 - np.maximum(F, 1e-30) ** (-e1 / 2))


def _polish(q, Z, iters=300, n=800, seed=0):
    """Least squares on the radial distance of the points Z to the part's surface (Huber, scipy least_squares):
    centre, half-lengths, taper and a small turn.  Exponents kept."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    import sqfit
    rng = np.random.default_rng(seed); Zs = Z[rng.choice(len(Z), min(n, len(Z)), replace=False)]
    e = np.asarray(q.shape, float)[None]; R0 = np.asarray(q.R, float)
    x0 = np.concatenate([q.t, np.log(q.size), q.taper, np.zeros(3)])
    def unpack(x):
        R = _rodrigues(x[8:11]) @ R0
        return x[:3], R, np.exp(x[3:6]), np.clip(x[6:8], -0.9, 0.9)
    def res(x):
        t, R, a, k = unpack(x)
        return _sr1(Zs, t, R, a, e[0], k)
    try:
        r = least_squares(res, x0, loss="huber", f_scale=0.01, max_nfev=iters)
        t, R, a, k = unpack(r.x)
        return Primitive(size=a, shape=q.shape, R=R, t=t, taper=k, note=q.note)
    except Exception:
        return q


def _judge(q, Z, P, n=20000, seed=0):
    """-> (side accuracy, outside share): mean distance from the part's side surface (|local z| < SIDE x a3) to the
    nearest given point, and the share of the group's points Z lying farther than OUT_D outside the part."""
    from scipy.spatial import cKDTree
    import sqfit
    S = measures.surface_points(measures.as_dict([q]), n, np.random.default_rng(seed)).astype(float)
    zl = (S - q.t) @ np.asarray(q.R)[:, 2]
    S = S[np.abs(zl) < SIDE * q.size[2]]
    acc = float(cKDTree(P).query(S)[0].mean()) if len(S) else 1.0
    out = float((sqfit.signed_radial(Z, q.t[None], np.asarray(q.R)[None], q.size[None], np.asarray(q.shape)[None], np.asarray(q.taper)[None])[0] > OUT_D).mean())
    return acc, out


def _comp(q, Z, n=20000, seed=0):
    """mean distance from the points Z to the surface of part q (dense draw of its surface)."""
    from scipy.spatial import cKDTree
    S = measures.surface_points(measures.as_dict([q]), n, np.random.default_rng(seed)).astype(float)
    return float(np.median(cKDTree(S).query(Z)[0]))


def _comp_group(ps, Z, n=20000, seed=0):
    from scipy.spatial import cKDTree
    S = measures.surface_points(measures.as_dict(ps), n, np.random.default_rng(seed)).astype(float)
    return float(np.median(cKDTree(S).query(Z)[0]))


def solidify(prims, P, seed=0, skip=()):
    """-> (parts, number of groups replaced).  skip: indices of parts never touched."""
    prims = list(prims); P = np.asarray(P, float)
    if len(prims) < 2: return prims, 0
    rng = np.random.default_rng(seed)
    sc, occ, o, h = enclose.score(P)
    cav = (sc >= CAV_THR) & ~occ
    lab, nc = ndimage.label(cav)
    if nc == 0: return prims, 0
    cnt = np.bincount(lab.ravel())
    air = ndimage.binary_dilation(~occ & (sc < AIR), iterations=2)        # open air and the surfaces it touches
    ip = np.clip(np.rint((P - o) / h).astype(int), 0, air.shape[0] - 1)
    exposed = air[ip[:, 0], ip[:, 1], ip[:, 2]]
    groups = []                                        # (set of parts, cavity voxel centres)
    cavs = [c for c in np.argsort(-cnt) if c > 0 and cnt[c] >= CAV_MIN]
    if cavs:
        inner = [_interior(p, 3000, rng) for p in prims]     # each part's volume, sampled once
        near = ndimage.binary_dilation(np.isin(lab, cavs), iterations=2)
        gi = np.argwhere(near); Fg = np.array([implicit(p, o + h * gi) for p in prims]) < 1    # parts at the grown cavities
    for c in cavs:
        m = lab == c
        V = o + h * np.argwhere(m)
        mine = ndimage.binary_dilation(m, iterations=2)[gi[:, 0], gi[:, 1], gi[:, 2]]
        if (Fg[:, mine & m[gi[:, 0], gi[:, 1], gi[:, 2]]].any(0)).mean() >= CAV_FILLED: continue    # already (mostly) solid there
        lo, hi = V.min(0) - GROW * h, V.max(0) + GROW * h
        g = set()
        for i, p in enumerate(prims):
            if i in skip: continue
            if Fg[i, mine].sum() < TOUCH: continue
            Xi = inner[i]
            if len(Xi) >= 20 and np.all((Xi > lo) & (Xi < hi), 1).mean() >= IN_BOX: g.add(i)
        if g: groups.append((g, V))
    merged = []                                        # cavities that share parts are one group
    for g, V in groups:
        for mg in merged:
            if mg[0] & g: mg[0].update(g); mg[1].append(V); break
        else: merged.append([set(g), [V]])
    done = 0; drop = set(); add = []
    for g, Vs in merged:
        if len(g) < MIN_GROUP or g & drop: continue
        V = np.concatenate(Vs); gl = sorted(g)
        Fa = np.array([implicit(p, P) for p in prims])          # the points the group holds: nearest to a group part
        own = np.isin(Fa.argmin(0), gl) & (Fa.min(0) < NEAR)
        Z = P[own]
        if len(Z) < 30: continue
        cands = []                                     # unpolished candidates, judged cheaply
        for R in _frames(Z):
            a, k, t = _fit(Z, R)
            for e in SHAPES:
                q = Primitive(size=a, shape=np.array(e), R=R, t=t, taper=k, note="n3 shell -> solid")
                acc, out = _judge(q, Z, P, n=2000)
                cands.append((acc + 0.1 * out, acc, out, len(cands), q))
        cands.sort(key=lambda c: c[:4])
        if cands[0][1] > HOPELESS[0] or min(c[2] for c in cands) > HOPELESS[1]:
            if DEBUG: print("group", gl, "hopeless %.4f %.3f" % cands[0][1:3])
            continue
        best = None
        for _, _, _, _, q in cands[:POLISH]:
            q = _polish(q, Z)
            acc, out = _judge(q, Z, P, n=4000)
            v = acc + 0.1 * out
            if best is None or v < best[0]: best = (v, acc, out, q)
        _, acc, out, q = best
        acc, out = _judge(q, Z, P)                      # the winner judged on a dense draw
        cover = float((implicit(q, V) < 1).mean())
        import sqfit
        sr = sqfit.signed_radial(P, q.t[None], np.asarray(q.R)[None], q.size[None], np.asarray(q.shape)[None], np.asarray(q.taper)[None])[0]
        buried = float((exposed & (sr < -DEEP)).sum()) / max(len(Z), 1)      # surfaces seen from outside that the solid would hide
        sz = np.sort(q.size)
        ax = np.asarray(q.R)[:, int(np.argmax(q.size))]
        lying = sz[2] >= LONG * sz[1] and abs(ax[1]) < 0.7                     # a long body lying down (hull, fuselage, truck)
        out_max = OUT_MAX_LONG if lying else OUT_MAX
        ok = acc <= ACC_SIDE and out <= out_max and cover >= COVER and buried <= BURIED
        if DEBUG: print("group", gl, "pts", len(Z), "side acc %.4f out %.3f cover %.2f buried %.3f" % (acc, out, cover, buried), "OK" if ok else "no", np.round(q.size, 3), q.shape)
        if ok: drop |= g; add.append(q); done += 1
    if done:                                           # parts left mostly inside a new solid go too
        for i, p in enumerate(prims):
            if i in drop: continue
            Xi = _interior(p, 2000, rng)
            if len(Xi) >= 20 and max(float((implicit(q, Xi) < 1).mean()) for q in add) >= SWALLOWED: drop.add(i)
        prims = [p for i, p in enumerate(prims) if i not in drop] + add
    return prims, done
