"""The shared program: points -> superquadric parts.

1. visibility.labeller (d5, partial-cloud task): inside/outside estimate for an OPEN cloud.  Farther than 0.02 from
   every input point: inside when >= 80% of the rays (98 grid directions, solid-angle weighted) are stopped by the
   seen points (voxels of a 64^3 grid, grown 1 voxel) or by the floor (the lowest input point).  Closer: the side of
   the oriented tangent planes of the 4 nearest points.  Virtual walls (wall_mask) also stop rays behind the sides of
   the object that the camera did not see (few points face them).  Label IoU vs the true labels, dev 400: 0.518
   (the closed-surface occupancy.labeller of the earlier task: 0.054, it floods in through the holes).
   Every sample below is labelled by it.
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
from primitive import Primitive, implicit
import foot, freerods, raised, bulk, mirror, panels, legs, boards, merge, parts, sqfit, complete, budget, visibility, split, columns, sightline, lampshade, rings, potwall

N_SAMPLES = 100_000
MIN_GAIN = 0.003            # low on purpose: more proposals; budget.prune (step 6) keeps those worth their place (b4)
RESWAP = 1                  # rounds of re-swap after the greedy (3 -> 1: same IoU, -12% CPU; b4)
OVERLAP_COST = 0.25         # box search: a sample already covered costs this much (d1/d3: 1.0 -> 0.5; e1/e5: 0.5 -> 0.25, overlap has slack)
REFINE = dict(iters=100, tau0=0.01, tau1=0.002, surf_w=5.0, ov_w=0.05, lr=dict(k=0.01), k_max=0.3)   # m2: k_max 0.6 -> 0.3 (strong tapers made lens-shaped backs and wedge legs); sqfit's default learning rates; ov_w 0.2 -> 0.1 (d1/d3) -> 0.05 (e1/e5); surf_w 8 -> 5 (bundle, e6)
PRUNE = dict(lam=0.035, alpha=0.0, beta=20.0)   # bundle (e4): beta 10 -> 20, lam 0.028 -> 0.035; b4: after completeness, drop parts while IoU - beta*Chamfer - lam*k rises
BARS = 0.6                 # d1: visibility.labeller(bars=): thin-bar points do not close the horizontal gate
MARGIN_W, MARGIN_WMIN = 0.2, 0.1   # d1: fit weight = clip(|ray-decision margin| / MARGIN_W, MARGIN_WMIN, 1)
POST_ITERS = 80            # refine again (from tau 0.004) when completeness parts were added
REFINE_N, SKIN = 24000, 0.01
SHELL_PREC_FLAT = 0.75     # m1: SHELL_PREC for objects with one flat top (columns.stats flat share >= FLAT_FRAC): open tables were one box top-to-shelf
SHELL_PREC = 0.6           # d5: the second greedy runs only when some box of the first has less than this share of its samples labelled inside
SHELL_MARGIN = 0.01        # d5: the precision-first decomposition (pruned on the labels alone) must beat the plain one by this
SHELL_R0 = 1.5             # d5: a second greedy that makes boxes pay more for outside samples (walls of hollow shells); the better of the two by IoU - lam * parts
SPLIT, SPLIT_ITERS, SPLIT_SOLID_ONLY, SPLIT_OVW, SPLIT_MARGIN = 0, 0, True, 0.2, 0.1   # bundle (e4): SPLIT 1 -> 0 pays for parts; d2: split.py, solid_like objects only; no refine after (it loses IoU)
SHADE = True                # d3: lampshade.Shell for lamp-shaped objects (narrow waist, wide head)
THIN_SOLID = (0.12, 0.025)  # e4: solid_like objects with >= 12% bar points whose ray labels fill < 2.5% of the sample box use the rays
ENC_BARS = 0.25             # e4: objects with >= 25% bar points get no sightline.Enclosed additions (the bars' backs enclose empty space)
BOARDS = True               # e4: open shelving (>= 4 horizontal board layers seen) as thin board parts (boards.py)
BOARD_OTHERS = 6            # e4: other parts kept beside the boards
POT = True                  # e3: hollow round containers (vases, pots) as thin ring walls (potwall.py); their space is taken out of the labels
POT_SUPPORT = 20           # m6: other parts beside a pot need this many seen points (outside the pot zone) on or in them
POT_OTHERS = 4              # e3: other parts kept beside a pot (on the 52 pots of seed 0: 4 -> 0.4221, all (6.8) -> 0.4220)
RINGS = True                # e2: round lamp shades as bent slabs (rings.py); their space is taken out of the labels
DEDUPE = True               # d3: drop repeated input points (objects seen with fewer than 4096 camera points)
COMPLETE = dict(far=0.03, min_gain=0.0005, iou_w=0.02, max_add=4)   # b2: parts for given points far from every part surface
THIN = dict(elong=3.0, q=0.9, pad=1.05, floor=0.3)   # d3: rods (legs, poles): cross-section cut to the seen points' spread
LEGS = True                # m4: thin straight runs of seen points near the vertical become whole rods (legs.py)
TAPER = True               # e1: the joint refines also fit each part's taper along its local z axis (contract.py); taper lr 0.01, |k| <= 0.6 (REFINE)
ISLANDS = True             # m5: freerods.join_islands
FREE_RODS = True           # m5: freerods.py
RAISED = True              # m5: raised tops the parts leave out (sofa arms) -> upright boxes (raised.py)
BULK = True                # m3: space under the seen top that the camera could not have seen through is inside (bulk.py)
PANELS = True              # m5: several thin parts on one panel (seat, back, top) -> one slab (panels.py)
ONE_PART = 80              # m6: merge.one_part: iterations of the refine of a single-part candidate (0: off)
REFIT = None               # m6: merge.refit_prune: refine iterations after dropping a part, parts tried at most
STACK = dict()             # m6: merge.stack_posts (None: off)
REDUNDANT = dict(covered2=0.8, inside2=0.3)       # m6: merge.redundant (None: off)
ROUND = None               # m6: OFF (tried; see README). merge.round_parts: upright parts whose seen points lie on a circle arc become round
SLAB_TAPER = (0.35, 0.15, 0.6) # m6: merge.cap_slab_taper (thin share, largest taper of a wide axis)
MERGE = 1.5                # m6: merge.py, two touching parts replaced by one box while J = IoU - beta Chamfer - (MERGE x lam) parts does not fall
SYM = dict(score=0.7, asym=0.1, rect=(1.15, 1.3), align=5.0)   # m1: a vertical mirror plane of the seen points is used when its score >= score and it lies near the middle of the seen extent (|a - b| / (a + b) < asym)
SYM_LABELS = False         # m1: OFF. The labels made mirror-symmetric (OR, one-sided, not above the seen tops): label IoU +0.016 but the fits looked worse (boxes filled solid)
SYM_CONFLICT = 0.25        # m1: largest share of the mirrored inside that may lie above the seen tops (else no plane)
HULL_REACH = 5             # m1: the column fill's convex-hull footprint keeps only columns within 5 of the closed seen footprint (an L-sofa's notch stays open)
SYM2 = None                # m1: OFF. A second plane across the first (front-back): helped 1 of 9 objects it fired on (83078_54), made a 3-legged table 5-legged (83307_93)
SYMMETRIZE = dict()        # m1: parts made into mirror pairs / symmetric parts, mirror images added (mirror.symmetrize)
VERTICAL_Z = True          # e1: before the first refine each box's axes are turned so that its local z is the one nearest the vertical
E_MAX = 1.9                # m2: largest shape exponent the refines may reach (above 1 a part's cross-section is pinched: diamonds, stars)
sqfit.E_MAX = E_MAX


def vertical_z(R, size, shape):
    """(e1) Re-label the axes of each part (cyclic, so R stays a rotation) so that local z is the axis nearest the
    vertical (y up): tapering acts along local z.  Only parts with e1 == e2 (boxes), whose shape does not change."""
    R = R.copy(); size = size.copy()
    for i in range(len(R)):
        if abs(shape[i][0] - shape[i][1]) > 1e-9: continue
        j = int(np.argmax(np.abs(R[i][1, :])))
        if j == 2: continue
        p = [1, 2, 0] if j == 0 else [2, 0, 1]
        R[i] = R[i][:, p]; size[i] = size[i][p]
    return R, size


UPRIGHT = dict(tol=10.0, rod=3.0)   # m2: a part (not a rod) whose axis is within tol degrees of the vertical is set upright and turns only about the vertical in the refines


def snap_upright(R, a, tol=10.0, rod=3.0):
    """(m2) Furniture is made of upright pieces: a part whose local axis nearest the vertical is within `tol` degrees of
    it is turned (smallest turn) so that axis is exactly vertical.  Rods (longest half-length >= `rod` x the middle one:
    legs, which are often splayed) standing near the vertical are left as they are; lying rods (stretchers, rails)
    are set level like the other parts.  Returns (R, mask of upright parts)."""
    R = np.array(R, float).copy(); up = np.zeros(len(R), bool); c = np.cos(np.radians(tol))
    for i in range(len(R)):
        s = np.sort(a[i]); j = int(np.argmax(np.abs(R[i][1, :]))); v = R[i][:, j]
        if s[2] >= rod * s[1] and j == int(np.argmax(a[i])): continue
        if abs(v[1]) < c: continue
        tgt = np.array([0.0, np.sign(v[1]), 0.0]); ax = np.cross(v, tgt); sn = np.linalg.norm(ax); cs = float(v @ tgt)
        if sn > 1e-12:
            k = ax / sn; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Rot = np.eye(3) + sn * Kx + (1 - cs) * Kx @ Kx; R[i] = Rot @ R[i]
        up[i] = True
    return R, up


FLOAT = None   # m2 (off): dict(touch=0.015, floor=0.03, vol=0.05, pts=0.02): drop small groups of parts that touch nothing and stand on nothing


def part_groups(prims, touch=0.015, N=16):
    """(m2) Groups of parts that touch (mesh vertices within `touch`).  -> (group label per part, mesh vertices per part)."""
    from scipy.spatial import cKDTree
    import measures
    V = [measures.part_mesh(p.size, p.shape, p.R, p.t, N=N, taper=p.taper, bend=p.bend)[0] for p in prims]
    n = len(V); T = [cKDTree(v) for v in V]; lab = -np.ones(n, int); c = 0
    for i in range(n):
        if lab[i] >= 0: continue
        st = [i]; lab[i] = c
        while st:
            k = st.pop()
            for j in range(n):
                if lab[j] < 0 and np.isfinite(T[k].query(V[j], k=1, distance_upper_bound=touch)[0]).any(): lab[j] = c; st.append(j)
        c += 1
    return lab, V


def drop_floating(prims, P, touch=0.015, floor=0.03, vol=0.05, pts=0.02):
    """(m2) A group of touching parts that does not reach the floor (lowest seen point + `floor`), is not the largest
    group, holds < `vol` of the parts' volume and < `pts` of the seen points is a fragment hanging in the air: dropped."""
    if len(prims) < 2: return prims
    lab, V = part_groups(prims, touch)
    if lab.max() == 0: return prims
    y0 = P[:, 1].min(); v = np.array([float(np.prod(p.size)) for p in prims]); gv = np.bincount(lab, v); main = int(np.argmax(gv))
    keep = np.ones(len(prims), bool)
    for g in range(lab.max() + 1):
        idx = np.nonzero(lab == g)[0]
        if g == main or min(V[i][:, 1].min() for i in idx) <= y0 + floor: continue
        own = np.zeros(len(P), bool)
        for i in idx: own |= implicit(prims[i], P) < 1.2
        if gv[g] < vol * v.sum() and own.mean() < pts: keep[idx] = False
    return [p for p, k in zip(prims, keep) if k]


RODS = dict(elong=3.0, reach=0.35, free=0.04, hole=0.04, over=0.005)   # m2: dict(elong=3.0, reach=0.35, free=0.04, hole=0.04, over=0.005): rods stretched along their axis to meet the part they stop short of
GAPS = dict(gap=0.12, cos=0.9, ratio=0.5, rod=3.0, over=0.005, share=0.5)   # m2: dict(gap=0.12, cos=0.985, ratio=0.5, rod=3.0, over=0.005, share=0.5): close vertical gaps between a part and the part above/below it


def _vertical_axis(p, cos):
    """Index of the part's local axis that is within acos(cos) of the vertical, or -1."""
    j = int(np.argmax(np.abs(p.R[1, :])))
    return j if abs(p.R[1, j]) >= cos else -1


def close_gaps(prims, fixed=0, gap=0.12, cos=0.985, ratio=0.5, rod=3.0, over=0.005, share=0.5, N=16):
    """(m2) Pieces that are joined in the object often come out with a small vertical gap between them: a pole in two
    pieces, legs or posts that stop short of the top they carry, a back hovering over the seat.  For each pair of parts
    one above the other (the smaller footprint, seen from above, lies by >= `share` inside the larger's footprint) with a
    vertical gap in (0, `gap`), the part that carries less (footprint area < `ratio` x the other's, or a standing rod:
    vertical axis >= `rod` x its other half-lengths) is stretched along its vertical axis, its far end fixed, until it
    overlaps the other by `over`.  Only parts with an axis within acos(`cos`) of the vertical move.  The last `fixed`
    parts (rings, pots, boards) never move but may be met.  Repeated until nothing changes (at most 3 rounds)."""
    import measures
    prims = list(prims); n = len(prims)
    if n < 2: return prims
    for _ in range(3):
        V = [measures.part_mesh(p.size, p.shape, p.R, p.t, N=N, taper=p.taper, bend=p.bend)[0] for p in prims]
        lo = np.array([v.min(0) for v in V]); hi = np.array([v.max(0) for v in V])
        area = np.maximum((hi[:, 0] - lo[:, 0]) * (hi[:, 2] - lo[:, 2]), 1e-9)
        moved = False
        for i in range(n - fixed):
            p = prims[i]; j = _vertical_axis(p, cos)
            if j < 0: continue
            a = np.array(p.size, float); others = np.delete(a, j); is_rod = a[j] >= rod * others.max()
            best = None
            for k in range(n):
                if k == i: continue
                if not (is_rod or area[i] < ratio * area[k]): continue
                # footprint of i inside k's footprint
                ox = max(0.0, min(hi[i, 0], hi[k, 0]) - max(lo[i, 0], lo[k, 0])); oz = max(0.0, min(hi[i, 2], hi[k, 2]) - max(lo[i, 2], lo[k, 2]))
                if ox * oz < share * min(area[i], area[k]): continue
                # the vertices of k above (below) i's footprint
                inf = (V[k][:, 0] >= lo[i, 0]) & (V[k][:, 0] <= hi[i, 0]) & (V[k][:, 2] >= lo[i, 2]) & (V[k][:, 2] <= hi[i, 2])
                if inf.sum() < 3: inf = np.ones(len(V[k]), bool)
                up_gap = V[k][inf, 1].min() - hi[i, 1]; dn_gap = lo[i, 1] - V[k][inf, 1].max()
                for g, sgn in ((up_gap, 1.0), (dn_gap, -1.0)):
                    if 0 < g < gap and (best is None or g < best[0]): best = (g, sgn)
            if best is None: continue
            g, sgn = best; d = g + over
            u = p.R[:, j] * np.sign(p.R[1, j])          # the axis, pointing up
            a2 = a.copy(); a2[j] = a[j] + d / 2 / abs(p.R[1, j])
            t2 = np.asarray(p.t, float) + sgn * u * (d / 2 / abs(p.R[1, j]))
            prims[i] = Primitive(size=a2, shape=p.shape, R=p.R, t=t2, taper=p.taper, bend=p.bend, note=(p.note + " +m2 gap closed")[:200])
            moved = True
        if not moved: break
    return prims


def extend_rods(prims, P, fixed=0, elong=3.0, reach=0.35, free=0.04, hole=0.04, over=0.005, step=0.005, probe=0.03):
    """(m2) A rod (longest half-length >= `elong` x the middle one: pole, leg, post) often stops short of the part it
    joins.  From each end, along the rod's own axis, look for the first other part within `reach` (on the axis, or a
    surface vertex of it within max(rod radius, `probe`) of the axis: pieces of a pole are often a little offset); if the gap is longer
    than a touch, the rod is stretched (far end fixed) to overlap that part by `over`, provided the gap is at most
    `free` or the seen points run along the axis through it (points within the rod's radius + 0.01 of the axis, no
    stretch without points longer than `hole`).  The last `fixed` parts never move."""
    from scipy.spatial import cKDTree
    import measures
    prims = list(prims); n = len(prims)
    if n < 2: return prims
    V = [measures.part_mesh(q.size, q.shape, q.R, q.t, N=24, taper=q.taper, bend=q.bend)[0] for q in prims]
    for i in range(n - fixed):
        p = prims[i]; a = np.array(p.size, float); o = np.argsort(a); L = o[2]
        if a[L] < elong * a[o[1]]: continue
        u = p.R[:, L]; rad = a[o[1]] * 1.5 + 0.01
        D = P - p.t; s = D @ u; d = np.linalg.norm(D - s[:, None] * u, axis=1); near = d < rad
        others = [prims[k] for k in range(n) if k != i]
        T = cKDTree(np.concatenate([V[k] for k in range(n) if k != i]))
        for sgn in (1.0, -1.0):
            ks = np.arange(1, int(reach / step) + 1) * step; X = p.t + sgn * (a[L] + ks)[:, None] * u
            hit = np.zeros(len(ks), bool)
            for q in others: hit |= implicit(q, X) < 1.0
            hit |= np.isfinite(T.query(X, k=1, distance_upper_bound=max(rad, probe))[0])   # a part beside the axis, within the probe
            if not hit.any(): continue
            gap = ks[int(np.argmax(hit))]
            if gap <= 2 * step: continue
            if gap > free:
                ss = np.sort(sgn * s[near]); ss = ss[(ss > a[L]) & (ss < a[L] + gap)]
                ss = np.concatenate([[a[L]], ss, [a[L] + gap]])
                if np.diff(ss).max() > hole: continue
            dd = gap + over; a2 = a.copy(); a2[L] = a[L] + dd / 2
            p = Primitive(size=a2, shape=p.shape, R=p.R, t=p.t + sgn * u * dd / 2, taper=p.taper, bend=p.bend, note=(p.note + " +m2 rod extended")[:200])
            a = a2; D = P - p.t; s = D @ u
        prims[i] = p
    return prims


POSTS = dict(elong=3.0, flat=2.0, thick=0.05, e_end=0.2, k_max=0.3, shorten=0.15)   # m2: dict(elong=3.0, e_end=0.2, k_max=0.3): rods left by the fit become straight posts with flat ends


def straight_posts(prims, elong=3.0, flat=2.0, thick=0.05, e_end=0.2, k_max=0.3, shorten=0.15):
    """(m2) The fit leaves rods (longest half-length >= `elong` x the middle one: legs, bars, poles) with an ellipsoid
    or diamond profile along their length, so they look like cigars with pointed ends.  Each becomes a post: the long
    axis is put on local z (cyclic relabelling, R stays a rotation), the profile along it gets exponent `e_end` (flat
    ends), the cross-section exponent is kept (at most 1; round when the long axis was not z), and the taper along z
    is kept within +-`k_max` (dropped when the long axis was not z).  A rod's two short half-lengths must be within
    `flat` x each other and the middle one at most `thick` (a long slab or a cushion roll is not a rod).  The length is cut by `shorten` x the old
    profile exponent (an ellipsoid's tips were thin; extend_rods later re-joins a post to what it touches).  Rods made
    by legs.py are left as they are."""
    out = []
    for p in prims:
        a = np.array(p.size, float); o = np.argsort(a); L = int(o[2])
        if a[L] < elong * a[o[1]] or a[o[1]] > flat * a[o[0]] or a[o[1]] > thick or p.note.startswith("m4") or np.any(np.abs(p.bend[0::2]) >= 1e-3): out.append(p); continue
        e1, e2o = float(p.shape[0]), float(p.shape[1])
        if L == 2: perm, e2, k, ep = [0, 1, 2], min(e2o, 1.0), np.clip(p.taper, -k_max, k_max), e1
        else: perm, e2, k, ep = ([1, 2, 0] if L == 0 else [2, 0, 1]), min(e1, 1.0), np.zeros(2), max(e1, e2o)
        a2 = a[perm].copy(); a2[2] *= 1.0 - shorten * min(ep, 1.0)    # a pointed profile reached its tips thinly: the post ends a little short
        out.append(Primitive(size=a2, shape=np.array([e_end, e2]), R=np.asarray(p.R)[:, perm], t=p.t, taper=k, note=(p.note + " +m2 post")[:200]))
    return out


CLIP = dict(margin=0.03, floor=0.3)   # m2: dict(margin=0.03, floor=0.3): parts cut back to the seen points' bounding box grown by margin


def clip_to_box(prims, P, fixed=0, margin=0.03, floor=0.3, N=16):
    """(m2) A part that reaches far beyond every seen point (a slab poking out of a bowl, a star-base arm twice the
    base's width) is almost always wrong (dev 400: parts reaching > 0.05 beyond the seen points' box are on average 32%
    outside the true object and > 4 cm from it, others 5%).  Each end of each part along each of its local axes is cut
    back so that the part's mesh stays within the seen points' axis-aligned box (in the program's frame, which is the
    object's own yaw frame) grown by `margin`; the half-length never drops below `floor` of what it was.  The floor is
    not grown: parts never reach below the lowest seen point anyway.  The last `fixed` parts never move."""
    import measures
    lo = P.min(0) - margin; hi = P.max(0) + margin; C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    out = []
    for i, p in enumerate(prims):
        if i >= len(prims) - fixed or np.any(np.abs(p.bend[0::2]) >= 1e-3): out.append(p); continue
        V = measures.part_mesh(p.size, p.shape, p.R, p.t, N=N, taper=p.taper, bend=p.bend)[0]
        a = np.array(p.size, float); t = np.array(p.t, float); a0 = a.copy(); cut = False
        for k in range(3):
            u = p.R[:, k]
            for sg in (1.0, -1.0):
                ex = float((sg * (V @ u)).max() - (sg * (C @ u)).max())
                if ex <= 1e-4: continue
                d = min(ex, 2 * a[k] - 2 * floor * a0[k])
                if d <= 0: continue
                a[k] -= d / 2; t = t - sg * u * d / 2; cut = True
        out.append(Primitive(size=a, shape=p.shape, R=p.R, t=t, taper=p.taper, bend=p.bend, note=(p.note + " +m2 clipped")[:200]) if cut else p)
    return out


FOOT = True   # m2: foot.py, a flat round or square foot under a narrow stem as one part
LENS = dict(ratio=2.0, cap=0.5)   # m2:: upright long blocks get a flat-ended profile (no oval sofa backs)


def no_lens(prims, fixed=0, ratio=2.0, cap=0.5):
    """(m2) An upright part (local z within 15 deg of vertical) whose longer horizontal half-length is >= `ratio` x its
    vertical one, with profile exponent e1 above `cap`, is seen from the front as an oval or a lens (sofa backs, seats,
    headboards, table tops): e1 shapes the section through the vertical axis.  The object there is a long block with
    rounded corners, so e1 is capped at `cap`.  Sizes, pose, taper and e2 (the horizontal section) are kept.  The last
    `fixed` parts (rings, pots, boards) are kept."""
    out = []
    for i, p in enumerate(prims):
        if i >= len(prims) - fixed or abs(p.R[1, 2]) < 0.966 or np.any(np.abs(p.bend[0::2]) >= 1e-3) or p.shape[0] <= cap: out.append(p); continue
        a = np.asarray(p.size, float)
        if max(a[0], a[1]) < ratio * a[2]: out.append(p); continue
        out.append(Primitive(size=a, shape=np.array([cap, p.shape[1]]), R=p.R, t=p.t, taper=p.taper, bend=p.bend, note=(p.note + " +m2 no lens")[:200]))
    return out


def thin_rods(prims, P, elong=3.0, q=0.9, pad=1.05, floor=0.3):
    """(d3) A part whose longest half-length is >= `elong` x its middle one is a rod (leg, pole, stretcher).  Its two
    short half-lengths are cut to the `q` quantile of the |offsets| of the seen points it holds (F < 1.5) along those
    axes, x `pad`, never below `floor` x their size.  The labels' near band makes rods 2-3 cm too thick; the seen points
    on a rod show its real width.  Offline on the dev parts of 9e26cfe: IoU +0.0009 +- 0.0003, Chamfer -0.0001."""
    out = []
    for p in prims:
        a = np.array(p.size, float); o = np.argsort(a)
        if a[o[2]] >= elong * a[o[1]]:
            m = implicit(p, P) < 1.5
            if m.sum() >= 10:
                L = (P[m] - p.t) @ p.R
                for ax in o[:2]: a[ax] = min(a[ax], max(np.quantile(np.abs(L[:, ax]), q) * pad, floor * a[ax]))
                p = Primitive(size=a, shape=p.shape, R=p.R, t=p.t, taper=p.taper, note=p.note)
        out.append(p)
    return out


def _qdict(prims):
    return dict(t=np.array([p.t for p in prims]), R=np.array([p.R for p in prims]), a=np.array([p.size for p in prims]), e=np.array([p.shape for p in prims]),
                k=np.array([p.taper for p in prims]).reshape(-1, 2))


def _decompose(points, shapes=True, plane=None):
    P = np.asarray(points, float)
    if DEDUPE: P = np.unique(P, axis=0)            # d3: a camera that saw < 4096 points gives repeats; they break the kNN normals
    label = columns.labeller(P, hull_reach=HULL_REACH)   # d6: low objects with a stepped top (sofas, beds) are solid to the floor; m1: hull only near the footprint
    solid = columns.solid_like(label)
    col_label, thin_solid = label, False
    lin = visibility.linearity(P, 48)
    bar_share = float((lin >= BARS).mean()) if (THIN_SOLID or ENC_BARS) else 0.0   # e4: share of points on thin bars
    if solid and THIN_SOLID and bar_share >= THIN_SOLID[0]:
        solid, thin_solid = False, True              # e4: a low object made of bars (fans, low lamps, racks) may not be solid: try the rays
    wfun = None
    if not solid:
        vis = visibility.labeller(P, bars=BARS)
        label = enc = sightline.Enclosed(columns.Within(vis, P), P, b=2.0 if ENC_BARS and bar_share >= ENC_BARS else 0.5)   # d6: cut to the column envelope; d4: plus space enclosed by the backs of seen surfaces (e4: not for objects made of bars)
        if MARGIN_W:                                # d1: samples whose ray decision is near its thresholds weigh less in the fit
            def wfun(Y):
                w = np.clip(np.abs(vis.margin(Y)) / MARGIN_W, MARGIN_WMIN, 1.0)
                w[~enc.label.E(Y) | enc.extra(Y)] = 1.0
                return w
        shade = SHADE and lampshade.shade_like(P)
        if shade: label = lampshade.Shell(enc, P)   # d3: lamp shades are thin shells
        if thin_solid and label(np.random.default_rng(0).uniform(-0.55, 0.55, (100_000, 3))).mean() >= THIN_SOLID[1]:
            label, solid, wfun = col_label, True, None   # e4: the rays fill much: keep the column fill (sofas, beds)
        if BULK and not solid and not shade:          # m3: space under the seen top that the camera could not see through is inside (bulk.py)
            fill = bulk.Fill(P, lin, BARS)
            label = bulk.Union(label, fill)
            if wfun is not None:
                wfb = wfun
                def wfun(Y):
                    w = wfb(Y); w[fill(Y)] = 1.0; return w
    ring_parts, zone, Pall = [], None, P
    if RINGS and shapes and not solid:                         # e2: a round shade wall over a waist becomes one bent slab per height band
        try: ring_parts, wfit = rings.find_rings(P)
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): ring_parts = []   # a failed fit means no ring
        if ring_parts:
            zone = rings.Zone(ring_parts, wfit); label = rings.Without(label, zone); P = P[~zone(P)]
            if wfun is not None:
                wf0 = wfun
                def wfun(Y):
                    w = wf0(Y); w[zone(Y)] = 1.0; return w
            if len(P) < 10: return ring_parts
    if POT and shapes and not ring_parts:                      # e3: a round thin wall from the floor up (vase, pot): ring parts stand for it
        ring_parts, pinfo = potwall.find_pot(P)
        if ring_parts:
            zone = potwall.Zone(pinfo); label = potwall.Without(label, zone); P = P[~zone(P)]
            if wfun is not None:
                wf1 = wfun
                def wfun(Y):
                    w = wf1(Y); w[zone(Y)] = 1.0; return w
            if len(P) < 30: return ring_parts
    if BOARDS and shapes and not solid and not ring_parts:   # e4: open shelving: one thin box per board; the rest on thin-shell labels
        ring_parts, bzone = boards.find_boards(P)
        if ring_parts:
            zone = bzone; label = potwall.Without(lampshade.Shell(enc, P, start=0.0, r=lampshade.SHELL_R), bzone); P = P[~bzone(P)]
            if wfun is not None:
                wf2 = wfun
                def wfun(Y):
                    w = wf2(Y); w[bzone(Y)] = 1.0; return w
            if len(P) < 30: return ring_parts
    if SYM_LABELS and plane is not None and not ring_parts:
        sl = mirror.Sym(label, plane[1], Pall)            # (x = d only: SYM_LABELS is off)            # m1: the object's mirror image is inside too
        if sl.conflict <= SYM_CONFLICT: label = sl
        else: plane = None                                # the seen tops forbid much of the mirror image: not a mirror plane
    ins, org, h = label.grid
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.55, 0.55, (N_SAMPLES, 3))
    y = label(X)
    if y.sum() < 10: return ring_parts
    wX = None if wfun is None else wfun(X)
    ps, f = parts.fit_parts(X, y, w=wX, max_parts=16, min_gain=MIN_GAIN, reswap=RESWAP, adaptive=True, mu=OVERLAP_COST, c=OVERLAP_COST)
    shell_prec = SHELL_PREC_FLAT if (SHELL_PREC_FLAT and not solid and col_label.stats()[1] >= columns.FLAT_FRAC) else SHELL_PREC   # m1: one flat top (tables, stools): a box spanning top to shelf is caught
    if SHELL_R0 and ps and min(float((f.w * (m & f.y)).sum() / max((f.w * m).sum(), 1e-12)) for m in f.masks) < shell_prec:
        ps2, f2 = parts.fit_parts(X, y, w=wX, max_parts=12, min_gain=MIN_GAIN, reswap=0, adaptive=True, mu=OVERLAP_COST, c=OVERLAP_COST, r0=SHELL_R0)
        if ps2:
            J1, _ = parts.label_prune(f, PRUNE["lam"]); J2, k2 = parts.label_prune(f2, PRUNE["lam"])
            if J2 > J1 + SHELL_MARGIN: ps = [ps2[k] for k in k2]
    if not ps: return ring_parts
    size = np.array([p["size"] for p in ps]); shape = np.array([p["shape"] for p in ps])
    R = np.array([p["R"] for p in ps]); t = np.array([p["t"] for p in ps])
    if VERTICAL_Z: R, size = vertical_z(R, size, shape)
    up = None
    if UPRIGHT: R, up = snap_upright(R, size, **UPRIGHT)
    Xs, ys, wv = sqfit.sample_grid(ins, org, h, n=REFINE_N, label=label)
    ws = wv * sqfit.skin_weights(Xs, P, SKIN)
    if wfun is not None: ws = ws * wfun(Xs)
    S = sqfit.refine_fast(Xs, ys, ws, dict(t=t, R=R, a=np.maximum(size, 1e-3), e=shape, k=np.zeros((len(t), 2))), surf=P, w_ov=wv, taper=TAPER, upright=up, **REFINE)
    diag = np.linalg.norm(Pall.max(0) - Pall.min(0))
    a = np.clip(S["a"], 1e-3, 0.99 * diag)
    prims = [Primitive(size=a[i], shape=S["e"][i], R=S["R"][i], t=S["t"][i], taper=S["k"][i], note="b1 disjoint box + b6 refine") for i in range(len(a))]
    X40 = X[:40000]; y40 = y[:40000]                # (fast-shape) the labels of these samples are known: label is per point
    prims = complete.add_missing(P, prims, label=lambda Z: y40.copy() if Z is X40 else label(Z), X=X40, **COMPLETE)
    Q = _qdict(prims)
    n_ref, n_all = len(a), len(prims)
    Q, keep = budget.prune(Xs, ys, wv, Q, PRUNE["lam"], PRUNE["alpha"], PRUNE["beta"], P)
    n_merged = 0
    if MERGE:                                        # m6: touching parts -> one box when it pays (a failure keeps the parts)
        try: Q, n_merged = merge.merge(Xs, ys, wv, Q, PRUNE["lam"] * MERGE, PRUNE["beta"], P)
        except Exception: n_merged = 0
    if ONE_PART and len(Q["t"]) > 1:                 # m6: one cushion-like part for the whole object when it does as well
        rf1 = lambda S1: sqfit.refine_fast(Xs, ys, ws, S1, surf=P, w_ov=wv, taper=TAPER, **dict(REFINE, iters=ONE_PART))
        try:
            S1, J1, J0 = merge.one_part(Xs, ys, wv, Q, PRUNE["lam"] * MERGE, PRUNE["beta"], P, rf1)
            if S1 is not None and J1 > J0: Q, n_merged = S1, -1
        except Exception: pass
    # parts were added (step 5) or removed (step 6): refine all together once more.  (prog_5 tested
    # len(keep) != n_ref or max(keep) >= n_ref, which is false when the prune removes exactly the parts step 5 added;
    # the pruned parts were then returned anyway.  Coordinator fix 2026-11-18.)
    if n_all != n_ref or len(keep) != n_all or n_merged > 0:
        up = None
        if UPRIGHT: Q["R"], up = snap_upright(Q["R"], Q["a"], **UPRIGHT)
        Q = sqfit.refine_fast(Xs, ys, ws, Q, surf=P, w_ov=wv, taper=TAPER, upright=up, **dict(REFINE, iters=POST_ITERS, tau0=0.004))
        a = np.clip(Q["a"], 1e-3, 0.99 * diag)
        prims = [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note="refined after completeness/prune") for i in range(len(a))]
    if REFIT and len(prims) > 1:                     # m6: drop a part, refine the rest briefly, keep it when J says so
        def rf2(S2):
            up2 = None
            if UPRIGHT: S2["R"], up2 = snap_upright(S2["R"], S2["a"], **UPRIGHT)
            return sqfit.refine_fast(Xs, ys, ws, S2, surf=P, w_ov=wv, taper=TAPER, upright=up2, **dict(REFINE, iters=REFIT[0], tau0=0.004))
        Q, n_rm = merge.refit_prune(Xs, ys, wv, _qdict(prims), PRUNE["lam"] * MERGE, PRUNE["beta"], P, rf2, tries=REFIT[1])
        if n_rm:
            a = np.clip(Q["a"], 1e-3, 0.99 * diag)
            prims = [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note="m6 refit after dropping a part") for i in range(len(a))]
    if PANELS:
        try: prims, _ = panels.merge_panels(prims, P, Xs, ys, wv)
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): pass
    if RAISED:                                                 # m5: no refine after (it flattens the new blocks)
        try: prims, _ = raised.add_raised(prims, P, Xs, ys, wv, max_parts=16 - len(ring_parts))
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): pass   # a failure here must not send the object to decompose()'s fallback
    if SPLIT and (solid or not SPLIT_SOLID_ONLY):
        Q = _qdict(prims)
        js = []
        for _ in range(SPLIT):
            if len(Q["t"]) >= 16: break
            Q, j = split.split_largest(Q, margin=SPLIT_MARGIN)
            if j >= 0: js += [j, len(Q["t"]) - 1]
        if js:
            if SPLIT_ITERS: Q = sqfit.refine_fast(Xs, ys, ws, Q, surf=P, w_ov=wv, taper=TAPER, **dict(REFINE, iters=SPLIT_ITERS, tau0=0.004, ov_w=SPLIT_OVW))
            a = np.clip(Q["a"], 1e-3, 0.99 * diag)
            prims = [Primitive(size=a[i], shape=Q["e"][i], R=Q["R"][i], t=Q["t"][i], taper=Q["k"][i], note="d2 split of the largest part" if i in js else "") for i in range(len(a))]
    if THIN: prims = thin_rods(prims, P, **THIN)
    if LEGS:                                                   # m4: legs and posts as whole straight rods, floor to the part above
        try:
            kept, rd = legs.rods(P, prims)
            if rd:
                room = 16 - len(ring_parts) - len(kept)
                rd = sorted(rd, key=lambda p: -p.size[2])[:max(room, 0)]
                prims = kept + rd
        except Exception: pass                                 # m4: a failure of the rod step keeps the parts as they were
        if legs.FEET and not any(p.note == "m4 leg rod" for p in prims):   # m4: short feet under a raised body (sofas, ottomans, cabinets); not where legs were found
            try:
                fb, fh = legs.foot_height(P)
                if len(fb) >= legs.FOOT_RAISE and fh >= 0.03 * np.ptp(P[:, 1]):   # bodies standing on feet: their bottom up to the feet's top
                    prims = legs.raise_bodies(prims, P[:, 1].min() + fh, 3 * legs.FOOT_MAX_W)
                rods_now = [p for p in prims if p.note.startswith("m4 ")]
                ft = legs.feet(P, [p for p in prims if not p.note.startswith("m4 ")], rods_now)
                prims = prims + ft[:max(16 - len(ring_parts) - len(prims), 0)]
            except Exception: pass
        if legs.POSTS_UNDER:                                   # m4: posts under floating parts from the seen points in the gap
            try:
                pu = legs.posts_under(P, prims)
                prims = prims + pu[:max(16 - len(ring_parts) - len(prims), 0)]
            except Exception: pass
    if POSTS: prims = straight_posts(prims, **POSTS)
    if ring_parts and ring_parts[0].note.startswith("e3 pot"):   # e3: beside a pot only the POT_OTHERS largest other parts (foliage): more buy nothing
        prims = sorted(prims, key=lambda p: -float(np.prod(p.size)))[:POT_OTHERS]
        if POT_SUPPORT: prims = [p for p in prims if int((implicit(p, P) < 1.3).sum()) >= POT_SUPPORT or np.sort(p.size)[2] >= 3 * np.sort(p.size)[1]]   # rods (legs under a pot) stay: their points lie in the pot zone   # m6: beside a pot a part must hold seen points (foliage); slabs over the empty rim go
    if ring_parts and ring_parts[0].note.startswith("e4 board"):   # e4: beside the boards only the BOARD_OTHERS largest other parts (posts, panels)
        prims = sorted(prims, key=lambda p: -float(np.prod(p.size)))[:BOARD_OTHERS]
    if SYMMETRIZE is not None and plane is not None and not ring_parts:   # m1: mirror pairs, symmetric parts, missing mirror images
        prims = mirror.symmetrize(Pall, prims, plane[1], ax=plane[4], **SYMMETRIZE)
        if plane[3] is not None: prims = mirror.symmetrize(Pall, prims, plane[3], ax=2, **SYMMETRIZE)
    if ring_parts: prims = prims[:16 - len(ring_parts)] + ring_parts
    if LENS: prims = no_lens(prims, fixed=len(ring_parts), **LENS)
    if FOOT:
        try: prims, _ = foot.apply_foot(prims, Pall, fixed=len(ring_parts))
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): pass
    if CLIP: prims = clip_to_box(prims, Pall, fixed=len(ring_parts), **CLIP)
    if RODS: prims = extend_rods(prims, Pall, fixed=len(ring_parts), **RODS)
    if GAPS: prims = close_gaps(prims, fixed=len(ring_parts), **GAPS)
    if STACK is not None:                                      # m6: a stem in 2-3 thin pieces -> one upright post
        try: prims = merge.stack_posts(prims, Pall, fixed=len(ring_parts), **STACK)[0]
        except Exception: pass
    if REDUNDANT is not None:                                           # m6: parts whose seen points other parts now hold and whose volume is not inside
        try: prims = merge.redundant(prims, Pall, label, fixed=len(ring_parts), **REDUNDANT)
        except Exception: pass
    if ROUND is not None: prims = merge.round_parts(prims, Pall, **ROUND)   # m6: round bodies seen from one side made round
    if SLAB_TAPER:
        try: prims = merge.cap_slab_taper(prims, *SLAB_TAPER)
        except Exception: pass
    #   # m6: no roofs: a thin part's wide axis keeps a mild taper (last, after mirror and gap steps)
    if FLOAT: prims = drop_floating(prims, Pall, **FLOAT)
    if FREE_RODS:                                              # m5: rods touching no other part are joined to the nearest part along their axis, short ones dropped
        try: prims = freerods.fix_free_rods(prims, fixed=len(ring_parts))[0]
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): pass
    if ISLANDS:                                                # m5: floating groups of parts joined to the main body across gaps <= 0.15
        try: prims = freerods.join_islands(prims, Pall, fixed=len(ring_parts))[0]
        except (ValueError, IndexError, FloatingPointError, np.linalg.LinAlgError): pass
    return prims


def _valid(prims):
    """Parts the tools accept: finite numbers, at most 16."""
    ok = [p for p in prims if all(np.all(np.isfinite(np.asarray(v, float))) for v in (p.size, p.shape, p.R, p.t, p.taper, p.bend))]
    return ok[:16]


def _box(points):
    """Last resort: one box over the seen points."""
    P = np.asarray(points, float); lo, hi = P.min(0), P.max(0)
    return [Primitive(size=np.maximum((hi - lo) / 2, 1e-3), shape=np.array([0.1, 0.1]), R=np.eye(3), t=(lo + hi) / 2, note="e2 fallback box")]


YAW_FRAME = True           # m2: run the program in the object's own yaw frame (min-area rectangle seen from above)


def _Ry(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def yaw_angle(P, q=(1, 99)):
    """(m2) The turn about the vertical that puts the sides of the object's footprint along x and z: the minimum-area
    rectangle of the points seen from above (robust extents: 1-99% quantiles), 1-degree steps, then 0.1-degree steps."""
    xz = np.asarray(P, float)[:, [0, 2]]

    def rectangles(angles, need_distance=True):
        # Calculate the same two percentiles once per axis, in batches.
        c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
        u = xz[:, 0] * c - xz[:, 1] * s
        v = xz[:, 0] * s + xz[:, 1] * c
        lu, hu = np.percentile(u, q, axis=1)
        lv, hv = np.percentile(v, q, axis=1)
        area = (hu - lu) * (hv - lv)
        if not need_distance:
            return area, None
        du = np.minimum(np.abs(u - lu[:, None]), np.abs(u - hu[:, None]))
        dv = np.minimum(np.abs(v - lv[:, None]), np.abs(v - hv[:, None]))
        return area, np.minimum(du, dv).mean(1)

    ths = np.radians(np.arange(0.0, 90.0, 1.0))
    areas, distances = rectangles(ths)
    i = visibility.corner_pick(areas, distances)
    fine = ths[i] + np.radians(np.arange(-1.0, 1.01, 0.1))
    use_distance = i != np.argmin(areas)
    area, distance = rectangles(fine, use_distance)
    return float(fine[np.argmin(distance if use_distance else area)])


def _to_frame(points):
    """Points turned by -yaw about y (so the footprint's sides lie along x and z) and scaled so that the largest
    coordinate is 0.5 again.  Returns (points', M, s, plane) with points' = s * points @ M, M = Ry(yaw).
    (m1) When the seen points have a good vertical mirror plane (SYM), the yaw puts its normal on x instead, and
    plane = (normal, d, score) of the plane x = d in the new frame; else plane is None."""
    P = np.asarray(points, float); plane = None
    if SYM:
        U = np.unique(P, axis=0); n, d, sc = mirror.find_plane(U)
        if n is not None and sc >= SYM["score"]:
            th = np.arctan2(n[2], n[0]); M = _Ry(th).T            # n @ M = (1, 0, 0)
            x = (U @ M)[:, 0]; lo, hi = np.quantile(x, [0.01, 0.99]); a, b = hi - d, d - lo
            if a > 0 and b > 0 and abs(a - b) / (a + b) < SYM["asym"]: plane = (np.array([1.0, 0.0, 0.0]), d, sc, None)
    ax = 0
    if plane is None: M = _Ry(yaw_angle(P))
    elif SYM.get("align") is not None:                              # m1: plane along a side of the min-area rectangle: keep m2's frame exactly
        M0 = _Ry(yaw_angle(P)); n0 = n @ M0                         # (the fit is sensitive to a fraction of a degree; this way only symmetrize differs)
        k = int(np.argmax(np.abs(n0)))
        if k != 1 and abs(n0[k]) >= np.cos(np.radians(SYM["align"])):
            ax, M = k, M0; plane = (np.eye(3)[k], d * float(np.sign(n0[k])), sc, None)
    if plane is not None and ax == 0 and SYM.get("rect"):                                           # m1 (m2's finding): a plane along a diagonal of a clear rectangle is not taken
        M0 = _Ry(yaw_angle(P)); Ar = lambda Z: float(np.prod(np.diff(np.quantile(Z[:, [0, 2]], [0.01, 0.99], axis=0), axis=0)))
        a_pl, a_min = Ar(U @ M), Ar(U @ M0)
        a_max = max(Ar(U @ _Ry(t)) for t in np.radians(np.arange(0.0, 90.0, 5.0)))
        if a_pl > SYM["rect"][0] * a_min and a_max > SYM["rect"][1] * a_min: plane, M = None, M0
    Q = P @ M; s = 0.5 / max(np.abs(Q).max(), 1e-9)
    if plane is not None:
        plane = (plane[0], plane[1] * s, plane[2], None, ax)
        if SYM2 and ax == 0:                                                   # m1: a second mirror plane across the first (front-back: tables, stools)
            d2, sc2, as2 = mirror.axis_plane(np.unique(Q * s, axis=0), 2)
            if sc2 >= SYM2["score"] and as2 < SYM2["asym"]: plane = plane[:3] + (d2, ax)
    return Q * s, M, s, plane


def _from_frame(prims, M, s):
    """Parts found in the turned frame -> the input frame: x = (x' / s) @ M.T."""
    out = []
    for p in prims:
        b = np.array(p.bend, float).copy(); b[0::2] = b[0::2] * s
        out.append(Primitive(size=np.asarray(p.size) / s, shape=p.shape, R=M @ p.R, t=(np.asarray(p.t) / s) @ M.T, taper=p.taper, bend=b, note=p.note))
    return out


def decompose(points):
    """(e2) The program above, guarded: if it raises (an input no training object had), the same program without the
    round-wall steps (rings.py, potwall.py), then one box over the points.  On every training object tried the first
    call answers, so the results are those of _decompose.
    (m2) With YAW_FRAME the program runs on the points turned into the object's own yaw frame."""
    if YAW_FRAME:
        try:
            Q, M, s, plane = _to_frame(points)
            return _valid(_from_frame(_decompose(Q, shapes=True, plane=plane), M, s))
        except Exception:
            # In an explicitly requested GPU run, surface backend errors.
            if sqfit.USE_CUDA:
                raise
    for shapes in (True, False):
        try:
            return _valid(_decompose(points, shapes=shapes))
        except Exception:
            if sqfit.USE_CUDA:
                raise
            continue
    try: return _box(points)
    except Exception: return []
