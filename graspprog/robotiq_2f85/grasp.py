"""Step 2: parts -> scored grasps.  Poses come from the parts only; the given points only judge them (h4: points between
the pads; h5: contact patches; h3: clearance to the points; h6: on a single view the camera state of the gripper,
`hidden_term`, `pview.py`).  In this version the points only change scores: no pose is removed because of them.

Sampler (a2, sample.py): points on the outer surface of the parts (area-uniform, points inside other parts dropped);
antipodal candidates: closing axis = outward surface normal at an anchor point whose chord along -normal is < 7.8 cm,
approaches evenly spaced round it (N_TOTAL candidates over at most N_POOL anchors); centred on the material between
the pads, pushed in until the nearest such material sits at z = Z_TARGET (label median 0.082); kept if no
part-surface point lies in the convex hull of a gripper-mesh piece grown by HULL_PAD (a3; collide.PIECES; the
finger/hand boxes only preselect) and >= 3 points lie between the pads.  Then a refill pass near anchors that worked
(a1, `refill`) and, on large objects, a second pass at z = Z2 (c3, `second_depth`).
Selection (a4, rank.py): POOL candidates at random from the survivors -> rank.score from the parts' surface points
(antipodality, width, finger clearance, contact length, closing across the long axis, distance from the centroid,
density of free neighbours, contact patches; on a view also how much seen material is near) + the point terms + on a
view the camera term -> rank.spread (drops near-repeats: SPREAD_R 2 mm and SPREAD_A 2 deg) -> `widen` (the first HEAD
by score, then grasps far from those taken) -> on a view the last HID_N are replaced by grasps at depth HID_Z -> the
first 2,000; the returned score is the place in that order, since the grader sorts by score.
The gripper's dimensions (and its depths Z_TARGET, Z2, HID_Z) are in hand.py, the hand switch; the `gripper` argument is
not read.  A linkage hand (the lab hand): every pose carries dz, how far its fingertips advance when the hand closes on
it (sample.candidates); rank.py and hidden_term measure their depths from the closed fingertips with it.
"""
import numpy as np
from sqg4.contract import Grasp
from scipy.spatial import cKDTree
from sample import surface, candidates
import rank
import ptjudge
import ptcontact
import observe
import pview
import hand

Z_TARGET, MARGIN = hand.Z_TARGET, 0.002   # nearest material between the pads at this z (Franka: label median 0.082); box margin [m]
N_TOTAL, N_POOL = 12000, 3000        # candidates; anchors tried (those whose chord fits the gripper are used)
POOL = 9000                          # candidates ranked (drawn at random from the survivors); 6000 -> 9000 dev +0.0033 +- 0.0009 (c6)
REFILL_R = 0.015                     # a1: second pass, anchors within this distance of first-pass anchors that worked
HID_N, HID_R = 300, 0.02               # c4: view tail (last 300, > 2 cm from the rest and each other); its candidates are
                                       # blocked by all parts (h1; before h1 only by the most-seen parts)
HID_Z = hand.HID_Z                     # (Franka 0.102) h1: the tail's candidates are pushed in only until the nearest part material between the
                                       # pads is at z = 0.102 (1 cm from the fingertips), not 0.082: their bases sit 2 cm farther
                                       # out and reach labels on material the parts lack (coverage).  Dev views vs aa55413: tail
                                       # z 0.092 +0.0007, 0.102 +0.0050 +- 0.0006 (all parts block: +0.0053), 0.106 / 0.110 a bit
                                       # less; 500 instead of 300 the same.  Tail good 0.17 (c4's 0.37) but free 0.86: coverage.
HULL_PAD = 0.004                     # a3: collisions against the gripper-mesh hulls grown by 4 mm, not boxes + MARGIN


def refill(S, N, rng, R, t, anchor, dz, *, kernels=None):
    """a1: when the first pass leaves fewer than POOL free candidates (thin plates, rims: most uniformly drawn anchors
    sit where every approach hits), draw a second set of anchors among the surface points within REFILL_R of the
    anchors that produced free candidates and facing the same way, and add what survives."""
    ok = np.unique(anchor)
    near = cKDTree(S[ok]).query_ball_point(S, REFILL_R)
    cand = np.array([i for i, nb in enumerate(near) if nb and (N[ok[nb]] @ N[i]).max() > 0.7])
    if len(cand) == 0: return R, t, dz
    cand = rng.permutation(cand)[:N_POOL]
    R2, t2, f2 = candidates(S, N, rng, n_total=N_TOTAL, n_pool=N_POOL, z_target=Z_TARGET, margin=MARGIN, hull_pad=HULL_PAD, anchors=cand, kernels=kernels)
    if len(R2) == 0: return R, t, dz
    return np.concatenate([R, R2]), np.concatenate([t, t2]), np.concatenate([dz, f2["dz"]])


HEAD, WIDE_R, WIDE_A = 700, 0.0125, 180.0   # a1 wider tail; c3: position only (coverage counts position only)
SPREAD_R, SPREAD_A = 0.002, 2.0            # c3: since coverage counts FREE grasps only (13:00), the spread only drops repeats
                                           # (the grader's 2 mm / 2 deg); was 7 mm any rotation, head 500, widen 1.5 cm.
                                           # Pool lab, dev 400, new rule: +0.0097 +- 0.0013 (7 mm -> 5 / 3 / 2 mm: +0.003 / +0.005 / +0.006)


TAIL_MU, TAIL_D = 3.0, 0.03   # g3: views - a tail grasp far from every grasp taken so far covers more new labels


def widen(R, t, score, order, n_out=2000, mu=0.0, *, kernels=None):
    """a1: keep the first HEAD grasps of the spread order; then, by score, take grasps that are not within WIDE_R and
    WIDE_A (gripper symmetry counted) of any grasp taken so far; then the rest of the spread order.  The head keeps its
    precision; the tail covers more of the object (offline on the shared pool: +0.0025 +- 0.0004, coverage +0.005)."""
    order = np.asarray(order)
    if len(order) <= HEAD: return order
    if mu > 0: return widen_far(t, score, order, n_out, mu, kernels=kernels)
    pr = cKDTree(t).query_pairs(WIDE_R, output_type="ndarray")
    if len(pr):
        A, B = R[pr[:, 0]], R[pr[:, 1]]
        c = np.maximum(np.einsum("nij,nij->n", A, B), np.einsum("nij,nij->n", A, B @ np.diag([-1.0, -1.0, 1.0])))
        pr = pr[c >= 1 + 2 * np.cos(np.radians(WIDE_A))]
    a = np.concatenate([pr[:, 0], pr[:, 1]]) if len(pr) else np.zeros(0, np.int64); b = np.concatenate([pr[:, 1], pr[:, 0]]) if len(pr) else np.zeros(0, np.int64)
    o = np.argsort(a, kind="stable"); a, b = a[o], b[o]; ptr = np.searchsorted(a, np.arange(len(t) + 1))
    taken = np.zeros(len(t), bool); sup = np.zeros(len(t), bool); out = list(order[:HEAD])
    for i in out: taken[i] = True; sup[b[ptr[i]:ptr[i + 1]]] = True
    for i in np.argsort(-np.asarray(score, float), kind="stable"):
        if len(out) >= n_out: break
        if taken[i] or sup[i]: continue
        out.append(i); taken[i] = True; sup[b[ptr[i]:ptr[i + 1]]] = True
    out += [i for i in order[HEAD:] if not taken[i]][: n_out - len(out)]
    return np.array(out[:n_out])


def widen_far(t, score, order, n_out, mu, D=None, *, kernels=None):
    """g3 (views): widen's tail, but each next tail grasp maximises (standardised score) + mu min(d, D) / D, d = its
    distance to the nearest grasp taken so far (still only grasps with d > WIDE_R).  The tail exists for coverage (a
    successful label counts once a free grasp lies within 2 cm), so a far grasp is worth more than a near one.
    Pool lab, dev 400 --kind view seed 0 (shared 60ebfb0): mu 0.25 / 0.5 / 1 / 2 (D 3 cm) +0.0008 / +0.0014 / +0.0026
    / +0.0039 (+- 0.0004); mu 0 reproduces widen exactly."""
    D = TAIL_D if D is None else D
    s = np.asarray(score, float); s = (s - s.mean()) / (s.std() + 1e-9)
    out = list(order[:HEAD]); taken = np.zeros(len(t), bool); taken[out] = True
    dmin = cKDTree(t[out]).query(t)[0]
    if kernels is not None and np.isfinite(s).all() and np.isfinite(dmin).all() and len(out) < n_out:
        out.extend(kernels.widen_far(t, s, taken, dmin, n_out - len(out), mu, D, WIDE_R))
    else:
        while len(out) < n_out:
            v = np.where(~taken & (dmin > WIDE_R), s + mu * np.minimum(dmin, D) / D, -np.inf); i = int(np.argmax(v))
            if not np.isfinite(v[i]): break
            out.append(i); taken[i] = True; dmin = np.minimum(dmin, np.linalg.norm(t - t[i], axis=1))
    out += [i for i in order[HEAD:] if not taken[i]][: n_out - len(out)]
    return np.array(out[:n_out])


def part_weights(primitives, view):
    """c3/c2 convention: decompose lists the parts of a single view by their share of seen (not guessed) material,
    highest first.  -> per-part weight 1 .. 0 by place in the list for a view (the given flag) with at least 2 parts,
    else None.  (On a view whose back was revolved every part's share is 1, so there the place carries no information.)"""
    n = len(primitives)
    if not view or n < 2: return None
    return 1.0 - np.arange(n) / (n - 1)


Z2, Z2_FRAC, Z2_SEP, Z2_MIN_EXTENT = hand.Z2, 0.5, 0.01, 0.20    # Z2: Franka 0.092
# c3: on large objects (parts' longest PCA extent >= 20 cm) 11% of the successful labels had no candidate within 2 cm;
# those labels hold the object nearer the fingertips (nearest material z median 0.090 vs 0.083), where a pose pushed in
# to z = 0.082 makes the hand hit.  A second, smaller candidate pass at z = Z2 fills positions no first-pass grasp
# covers (none within Z2_SEP) and is ranked like the others.


def extent(S):
    c = S - S.mean(0); _, _, vt = np.linalg.svd(c, full_matrices=False); L = c @ vt.T
    return float((L.max(0) - L.min(0)).max())


def second_depth(S, N, rng, R, t, dz, *, kernels=None):
    R2, t2, f2 = candidates(S, N, rng, n_total=int(N_TOTAL * Z2_FRAC), n_pool=int(N_POOL * Z2_FRAC), z_target=Z2, margin=MARGIN, hull_pad=HULL_PAD, kernels=kernels)
    if len(R2) == 0: return R, t, dz
    if len(R) == 0: return R2, t2, f2["dz"]
    far = cKDTree(t).query(t2)[0] > Z2_SEP
    return np.concatenate([R, R2[far]]), np.concatenate([t, t2[far]]), np.concatenate([dz, f2["dz"][far]])


W_PATCH, W_PATCH_C = 1.5, 6.0   # h5: + W prank(given points at the two pads' contacts, summed); ptcontact.py.  A complete
                                 # cloud IS the true surface: its weight is larger (lab dev complete 1.5 / 4 / 6 / 10:
                                 # +0.014 / +0.020 / +0.023 / +0.024; views 1.5 / 2.5 / 4: +0.007 / +0.008 / +0.008)
W_BTW = 0.45  # h6: 0.6 -> 0.45 with hidden_term (pool lab dev / 800 other views); h4: + W_BTW log(1 + given points between the pads); pool lab dev views +0.012 AUC, +0.040 P10
OBS_WH, OBS_RH = 2.0, 0.01            # h3: + OBS_WH min(hand clearance to the given points, OBS_RH) / OBS_RH
OBS_WF, OBS_RF = 0.5, 0.005           # h3: + OBS_WF min(finger clearance to the given points, OBS_RF) / OBS_RF
                                      # (no candidate is DROPPED for holding a given point: with clean-only points a
                                      # drop threw away good grasps, h2 / h3)


def judge(X, R, t, *, kernels=None):
    """h3: the given points against the open gripper -> score bonus per pose (hand = the pieces tagged hand, fingers =
    those tagged finger, hand.py)."""
    clearance = observe.clearance if kernels is None else kernels.clearance
    c = clearance(X, R, t, max(OBS_RH, OBS_RF))
    return OBS_WH * np.clip(c[:, hand.HAND_IDX].min(1), 0, OBS_RH) / OBS_RH + OBS_WF * np.clip(c[:, hand.FINGER_IDX].min(1), 0, OBS_RF) / OBS_RF


def _given(points):
    """None stays None; an empty array of any shape becomes a (0, 3) array (no points to judge with: every point term
    is then the same for all poses); any other array is passed on untouched."""
    return np.zeros((0, 3)) if points is not None and np.size(points) == 0 else points


def pool(primitives, seed, points=None, scene=None, *, kernels=None):
    """The ranked candidate pool: -> dict(S, N, I, pw, R, t, dz, score, rng, X), or None if no candidate survives (no
    parts, or parts with too little surface).  (c3: split out of propose so that study scripts score exactly the
    program's pool; swarm4/work/c3.study/pool.py.)"""
    points = _given(points)
    rng = np.random.default_rng(seed)
    S, N, I = surface(primitives, rng)
    view = bool(scene is not None and scene.view)
    pw = part_weights(primitives, view)
    R, t, f = candidates(S, N, rng, n_total=N_TOTAL, n_pool=N_POOL, z_target=Z_TARGET, margin=MARGIN, hull_pad=HULL_PAD, kernels=kernels)
    dz = f.get("dz", np.zeros(0))
    if 0 < len(R) < POOL and REFILL_R:
        R, t, dz = refill(S, N, rng, R, t, f["anchor"], dz, kernels=kernels)
    if Z2 and len(S) >= 10 and extent(S) >= Z2_MIN_EXTENT:
        R, t, dz = second_depth(S, N, rng, R, t, dz, kernels=kernels)
    if len(R) == 0: return None
    if len(R) > POOL:
        keep = rng.choice(len(R), POOL, replace=False); R, t, dz = R[keep], t[keep], dz[keep]
    score = rank.score(rank.features(S, N, R, t, w=None if pw is None else pw[I], dz=dz, kernels=kernels), R, t)
    if points is not None and (W_BTW or W_PATCH):
        U = ptjudge.unique_points(points)
        if kernels is None:
            between = ptjudge.between(U, R, t) if W_BTW else None
            patches = ptcontact.patch(U, R, t) if W_PATCH else None
        else:
            between, patches = kernels.contacts(U, R, t, ptcontact.BAND)
        if W_BTW:     # h4: real material between the pads
            score = score + W_BTW * np.log1p(between)
        if W_PATCH:   # h5: contact patch size on the given points
            w = W_PATCH if view else W_PATCH_C
            score = score + w * rank._prank(patches.sum(1))
    X = None
    if points is not None:                  # h3: judge the pooled candidates with the given points
        X = observe.observed(points, view)
        score = score + judge(X, R, t, kernels=kernels)
    return dict(S=S, N=N, I=I, pw=pw, R=R, t=t, dz=dz, score=score, rng=rng, X=X)


W_HF, W_HH, W_CAM = 0.5, 1.0, 0.125  # h6: a view's candidates lose W_HF x (share of finger probes the camera calls hidden)
                                     # + W_HH x (same for the hand's front) and gain W_CAM x cos(approach, camera -> grasp);
                                     # with h4's W_BTW 0.6 -> 0.45 (the two overlap: pads sweeping seen material are not in hidden space)


def hidden_term(R, t, points, scene, dz=None):
    """h6: on a single view, the given camera says which space it saw empty and which is hidden behind the seen
    surface; a finger in hidden space may hit material nobody saw.  -> score change per pose, or None (no points, not a
    view, no usable camera, or under 20 distinct points)."""
    if points is None or not (W_HF or W_HH): return None
    s = pview.seen(points, scene)
    if not s["view"]: return None
    C, look, pixel = s["cam"]; C = np.asarray(C, float)
    g = pview.gripper_state(R, t, pview.Depth(s["X"], C, look, pixel))
    cz = hand.CENTRE_Z if hand.ADVANCE is None else (hand.CENTRE_Z + dz)[:, None]     # the grasp centre (Franka 0.09)
    c = C - (t + cz * R[:, :, 2]); c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-12
    return -W_HF * g[:, 0] - W_HH * g[:, 2] - W_CAM * (R[:, :, 2] * c).sum(1)


def propose(primitives, gripper, seed, points=None, scene=None, *, kernels=None):
    """parts, seed, the given points (n, 3) [m] and the scene (sqg4.contract.Scene) -> list of at most 2,000
    sqg4.contract.Grasp, best first ([] when there are no parts or no candidate survives).  `gripper` is not read."""
    if scene is None: raise ValueError("this program needs the scene input (sqg4.contract.Scene: view, camera, pixel_angle)")
    points = _given(points)
    p = pool(primitives, seed, points, scene, kernels=kernels)
    if p is None: return []
    S, N, I, pw, R, t, dz, score, rng = (p[k] for k in ("S", "N", "I", "pw", "R", "t", "dz", "score", "rng"))
    h = hidden_term(R, t, points, scene, dz)
    if h is not None: score = score + h
    order = widen(R, t, score, rank.spread(R, t, score, n_out=2000, r_pos=SPREAD_R, r_ang=SPREAD_A),
                  mu=0.0 if pw is None else TAIL_MU, kernels=kernels)
    if pw is not None and HID_N and len(order) > HID_N:     # c4: a view's tail; h1: at a retreated depth (HID_Z)
        R2, t2, _ = candidates(S, N, rng, n_total=N_TOTAL // 4, n_pool=N_POOL // 2, z_target=HID_Z, margin=MARGIN, hull_pad=HULL_PAD, kernels=kernels)
        if len(R2):
            head = order[:len(order) - HID_N]
            taken = list(t[head]); tree = cKDTree(np.array(taken)); new = []
            d0 = tree.query(t2)[0]; cand = np.flatnonzero(d0 > HID_R)
            for j in rng.permutation(cand):
                if len(new) >= HID_N: break
                if new and np.min(np.linalg.norm(t2[new] - t2[j], axis=1)) < HID_R: continue
                new.append(j)
            if new:
                rest = order[len(order) - HID_N:][: HID_N - len(new)]
                R = np.concatenate([R, R2[new]]); t = np.concatenate([t, t2[new]])
                order = np.concatenate([head, rest, len(R) - len(new) + np.arange(len(new))])
    out = []
    for k, i in enumerate(order):                       # the grader sorts by score: score = place in the spread order
        T = np.eye(4); T[:3, :3] = R[i]; T[:3, 3] = t[i]; out.append(Grasp(T, float(len(order) - k)))
    return out
