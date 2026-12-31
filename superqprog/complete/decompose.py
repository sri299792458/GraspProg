"""The shared program: points -> superquadric parts.

1. occupancy.labeller (b2): inside/outside estimate from the 4096 surface points (a distance field on a 160^3 grid,
   read by trilinear interpolation; within 0.75 point gaps of the points the oriented tangent planes decide).
   Every sample below is labelled by it (vs true labels on dev: 0.926).
2. 100,000 sample points, uniform in [-0.55, 0.55]^3 (the box the benchmark's query points fill), labelled by it.
3. parts.fit_parts (b1): greedy boxes (dataset axes, or the principal axes of the largest uncovered piece) that each
   most raise J = IoU - OVERLAP_COST * overlap; in the box search a sample already covered by another part costs
   OVERLAP_COST, so the boxes come out (nearly) disjoint; faces placed exactly on the samples; re-swap.
4. sqfit.refine (b6): all parts refined together (pose, size, exponents) by Adam ascent on
   soft IoU against a 24k sample near the grid (sqfit.sample_grid, labelled by the labeller; voxels within 2 voxels of
   the boundary drawn ~7x more often, weights undo that; samples within SKIN of an input point left out, the surface
   term decides there)
   - 8 x surface term (input points lie on the true surface: the union's signed radial distance there pulled to 0)
   - 0.2 x soft overlap (share of the union lying in >= 2 parts).  From the disjoint start this keeps parts apart.
   sqfit.refine_fast: the same objective on cached (part, sample) pairs in one vectorised pass, 150 steps.
5. complete.add_missing (b2): given points farther than 0.03 from every part's surface and outside all parts are
   grouped (links < 2 point gaps, >= 6 points); for the largest group a box along its principal axes (exponents tried:
   box, cylinder, ellipsoid) is added if the exact Chamfer distance (measures.surface, identical to the grader's) drops
   by more than 0.0005 net of 0.02 x the drop of the IoU estimated on the labelled samples; up to 4 added parts.
6. budget.prune (b4): parts removed one at a time while J = IoU - beta * Chamfer - lam * k rises (IoU on the refine's
   sample, expected Chamfer vs the given points from per-part surface samples; lam 0.024, beta 10).  Step 3 runs long
   (MIN_GAIN 0.003) so that the number of parts is chosen after the refine and the completeness parts.
7. If parts were added in 5 or removed in 6, all parts are refined together once more (80 steps, temperature 0.004 -> 0.002).
"""
import numpy as np
from primitive import Primitive
import occupancy, parts, sqfit, complete, budget, sym, taperaxis, trim, shell, panels, merge, gaps

N_SAMPLES = 100_000
MIN_GAIN = 0.003            # low on purpose: more proposals; budget.prune (step 6) keeps those worth their place (b4)
RESWAP = 1                  # rounds of re-swap after the greedy (3 -> 1: same IoU, -12% CPU; b4)
OVERLAP_COST = 1.0          # box search: a sample already covered costs this much; choice uses IoU - 1.0 * overlap
REFINE = dict(iters=100, tau0=0.01, tau1=0.002, surf_w=8.0, ov_w=0.2)   # sqfit's default learning rates
PRUNE = dict(lam=0.024, alpha=0.0, beta=20.0)   # b4: after completeness, drop parts while IoU - beta*Chamfer - lam*k rises; n2: beta 10 -> 20 (wing tips, tail fins, lamp arms were pruned)
POST_ITERS = 80            # refine again (from tau 0.004) when completeness parts were added
REFINE_N, SKIN = 24000, 0.01
MERGE = dict(lam=0.04, ch_max=0.006)   # n6: touching parts that form one compact body -> one part (merge.py): credit per part saved, largest local Chamfer rise
ISLANDS = True             # n1: a floating group of parts within 0.15 (mostly vertical gap) of the main group is joined to it (reference m5)
GAPS = dict(gap=0.12, cos=0.9, ratio=0.5, rod=3.0, over=0.005, share=0.5, fill=0.6)   # n1: close small vertical gaps (reference m2 close_gaps)
PANELS = True              # n1: several thin parts on one panel -> one slab (reference panels.py, m5 swarm12)
TAPER = dict(taper=True, k_max=0.6, lr=dict(k=0.01), long_cap=(0.25, 0.15, 0.5), no_lens=(3.0, 0.25))   # n2: parts are tapered along their local z (reference program, e1); n5: long_cap, no_lens (sqfit.refine_fast)
TAPER_AXIS = dict(iters=30, margin=0.002)   # n5: after the first refine each part may move its taper to another local axis (taperaxis.py); {} = off
VERTICAL_Z = True          # n2 (reference e1): before the first refine each box's local z is its axis nearest the vertical


def vertical_z(R, size, shape):
    """(reference program, e1) Re-label the axes of each box (cyclic, so R stays a rotation) so that local z is the
    axis nearest the vertical (y up): tapering acts along local z."""
    R = R.copy(); size = size.copy()
    for i in range(len(R)):
        if abs(shape[i][0] - shape[i][1]) > 1e-9: continue
        j = int(np.argmax(np.abs(R[i][1, :])))
        if j == 2: continue
        p = [1, 2, 0] if j == 0 else [2, 0, 1]
        R[i] = R[i][:, p]; size[i] = size[i][p]
    return R, size


SYM_ITERS = 40             # n2: refine after symmetrizing (the symmetry is then only approximate)
SYM = False                # n2: parts made mirror-symmetric about the points' own mirror planes (sym.py), last step
def _box_dist(P, ps):
    d = np.full(len(P), np.inf)
    for p in ps:
        q = np.maximum(np.abs((P - p["t"]) @ p["R"]) - p["size"], 0.0); d = np.minimum(d, np.linalg.norm(q, axis=1))
    return d


def keep_missed(P, plain, chosen, far=0.03, near=0.01, share=0.5, min_pts=20):
    """(n2) Boxes of the plain greedy that hold given points the chosen (precision-first) boxes leave far away (legs,
    barrels the second greedy dropped): those boxes are added back (the prune decides later)."""
    d = _box_dist(P, chosen); out = []
    for p in plain:
        on = _box_dist(P, [p]) <= near
        if on.sum() >= min_pts and (d[on] > far).mean() > share: out.append(p)
    return out


TRIM = True                # n2: parts cut back to their own points where they reach > 0.03 past them (trim.py)
SHELL_PREC = 0.9           # n2: the second greedy runs when some plain box has < 0.9 of its samples inside (all 22 of 240 wins had; saves ~0.17 s)
SHELL_R0 = 1.5             # n2 (reference d5): Dinkelbach lower bound of that greedy (outside samples cost more)
SHELL_MARGIN = 0.015       # n2 (reference d5): it must beat the plain greedy by this on IoU - SHELL_LAM * parts (labels)
SHELL_LAM = 0.05           # n2: the two are compared at a higher price per part than the prune's (0.024): at 0.024 hollow shells
                           # (phones, drum shades, a table top) became 7-10 walls where one solid looks right
SHELL = True               # n3: plates around an empty middle -> one solid when its surface lies on the points (shell.py)
COMPLETE = dict(far=0.03, min_gain=0.0005, iou_w=0.02, max_add=4)   # b2: parts for given points far from every part surface


def decompose(points):
    P = np.asarray(points, float)
    label = occupancy.labeller(P)
    ins, org, h = label.grid
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.55, 0.55, (N_SAMPLES, 3))
    y = label(X)
    if y.sum() < 10: return []
    ps, f = parts.fit_parts(X, y, max_parts=16, min_gain=MIN_GAIN, reswap=RESWAP, adaptive=True, mu=OVERLAP_COST, c=OVERLAP_COST)
    if SHELL_R0 and ps and min(float((f.w * (m & f.y)).sum() / max((f.w * m).sum(), 1e-12)) for m in f.masks) < SHELL_PREC:
        # n2 (reference d5): some box is mostly empty (one box over a tunnel, an open table): a second greedy whose boxes
        # pay more for outside samples; kept when better on the labels at the size the prune would leave
        ps2, f2 = parts.fit_parts(X, y, max_parts=16, min_gain=MIN_GAIN, reswap=RESWAP, adaptive=True, mu=OVERLAP_COST, c=OVERLAP_COST, r0=SHELL_R0)
        if ps2:
            J1, _ = parts.label_prune(f, SHELL_LAM); J2, _ = parts.label_prune(f2, SHELL_LAM)
            if J2 > J1 + SHELL_MARGIN:
                q1 = list(ps)
                ps = [ps2[k] for k in parts.label_prune(f2, PRUNE["lam"])[1]]
                ps = ps + keep_missed(P, q1, ps)
    if not ps: return []
    size = np.array([p["size"] for p in ps]); shape = np.array([p["shape"] for p in ps])
    R = np.array([p["R"] for p in ps]); t = np.array([p["t"] for p in ps])
    if VERTICAL_Z: R, size = vertical_z(R, size, shape)
    Xs, ys, wv = sqfit.sample_grid(ins, org, h, n=REFINE_N, label=label)
    ws = wv * sqfit.skin_weights(Xs, P, SKIN)
    S = sqfit.refine_fast(Xs, ys, ws, dict(t=t, R=R, a=np.maximum(size, 1e-3), e=shape, k=np.zeros((len(t), 2))), surf=P, w_ov=wv, **REFINE, **TAPER)
    axis_changed = []
    if TAPER_AXIS:                 # n5: per part, the taper axis chosen by a short fit with the others held
        S, axis_changed = taperaxis.choose(Xs, ys, ws, wv, S, P, dict(REFINE, **TAPER), **TAPER_AXIS)
    diag = np.linalg.norm(P.max(0) - P.min(0))
    a = np.clip(S["a"], 1e-3, 0.99 * diag)
    prims = [Primitive(size=a[i], shape=S["e"][i], R=S["R"][i], t=S["t"][i], taper=S["k"][i], note="b1 disjoint box + b6 refine") for i in range(len(a))]
    X40 = X[:40000]
    prims = complete.add_missing(P, prims, label=lambda Z: y[:40000].copy() if Z is X40 else label(Z), X=X40, **COMPLETE)
    Q = dict(t=np.array([p.t for p in prims]), R=np.array([p.R for p in prims]), a=np.array([p.size for p in prims]), e=np.array([p.shape for p in prims]), k=np.array([p.taper for p in prims]).reshape(-1, 2))
    n_ref, n_all = len(a), len(prims)
    Q, keep = budget.prune(Xs, ys, wv, Q, PRUNE["lam"], PRUNE["alpha"], PRUNE["beta"], P)
    # parts were added (step 5) or removed (step 6): refine all together once more.  (prog_5 tested
    # len(keep) != n_ref or max(keep) >= n_ref, which is false when the prune removes exactly the parts step 5 added;
    # the pruned parts were then returned anyway.  Coordinator fix 2026-11-18.)
    if n_all != n_ref or len(keep) != n_all or axis_changed:
        Q = sqfit.refine_fast(Xs, ys, ws, Q, surf=P, w_ov=wv, **dict(REFINE, iters=POST_ITERS, tau0=0.004), **TAPER)
        a = np.clip(Q["a"], 1e-3, 0.99 * diag)
        prims = [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note="refined after completeness/prune") for i in range(len(a))]
    if TRIM: prims = trim.trim_parts(P, prims)
    if SYM:
        def rf(ps):
            Q = dict(t=np.array([p.t for p in ps]), R=np.array([p.R for p in ps]), a=np.array([p.size for p in ps]), e=np.array([p.shape for p in ps]), k=np.array([p.taper for p in ps]).reshape(-1, 2))
            Q = sqfit.refine_fast(Xs, ys, ws, Q, surf=P, w_ov=wv, **dict(REFINE, iters=SYM_ITERS, tau0=0.004), **TAPER)
            a = np.clip(Q["a"], 1e-3, 0.99 * diag)
            return [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note=ps[i].note) for i in range(len(a))]
        prims = sym.apply(P, prims, label, X[:40000], y[:40000], refine=rf if SYM_ITERS else None)
    if SHELL: prims, _ = shell.solidify(prims, P)
    if MERGE and len(prims) > 1:
        Q = dict(t=np.array([p.t for p in prims]), R=np.array([p.R for p in prims]), a=np.array([p.size for p in prims]), e=np.array([p.shape for p in prims]), k=np.array([p.taper for p in prims]).reshape(-1, 2))
        n0 = len(prims); Q = merge.merge_parts(Q, Xs, ys, wv, ws, P, MERGE["lam"], PRUNE["beta"], taper=TAPER, ch_max=MERGE["ch_max"])
        if len(Q["t"]) != n0:
            a = np.clip(Q["a"], 1e-3, 0.99 * diag)
            prims = [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note="after merge (n6)") for i in range(len(a))]
    # n1: panels (which may bend slabs) after n6's merge, whose rebuild from Q would drop bends; then the gap steps
    if PANELS:
        prims, _ = panels.merge_panels(prims, P, X, y, np.ones(len(X)))   # judged on the uniform labelled samples: the refine sample does not reach far outside
    if GAPS:
        prims, _ = gaps.close_gaps(prims, P, X=X, y=y, **GAPS)
    if ISLANDS:
        prims, _ = gaps.join_islands(prims, P, X=X, y=y)
    return prims


# ---- n4: thin rods, the very last step (rods.py; they join the final parts).  Kept as a wrapper at the end of the
# file so that steps added inside decompose() above do not collide with it.  rods.ON switches it off.
import rods
_decompose_parts = decompose


def decompose(points):
    prims = _decompose_parts(points)
    return rods.add_rods(np.asarray(points, float), prims) if rods.ON and prims else prims
