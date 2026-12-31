"""Panels (m5, swarm12): one flat or gently curved panel (a seat, a back, a table top) that the fit covered with several
thin parts -> one slab part.

The joint refine often covers one panel with 2-4 thin sheets that overlap, tilt against each other and taper into
wedges; seen side by side with a network that gives one clean slab, that looks broken.  After the fit:

1. A part is a sheet when its smallest half-length is at most SHEET x its middle one and it is not a rod (its largest
   half-length is less than ROD x its middle one).  Its normal is its local axis of the smallest half-length.
2. Each seen point is held by the part in whose implicit function it is lowest (F < HOLD).
3. Two sheets lie on one panel when their normals are within ANGLE degrees, each one's centre is within PLANE of the
   other's mid-plane (along that one's normal), and the seen points they hold come within TOUCH of each other.
   Groups are the connected sets of this relation.
4. A group of >= 2 sheets becomes one slab: normal = the least-variance axis of the seen points the group holds; its
   in-plane axes are those of the smallest-area rectangle around those points (projected on the plane), half-lengths
   the 1..99% quantile spans; thickness and mid-plane = the span, along the normal, of the group's own parts (so a seat
   the half-thickness of the group's thickest part, mid-plane at the group's centres (volume-weighted mean offset).
   The seen points of the panel are grown from those the group holds: points within max(2 x thickness, GROW) of the
   plane linked by gaps < TOUCH.  Footprint round (e2 = 1) when the convex hull of the points has a higher IoU with
   the ellipse inscribed in their rectangle than with the rectangle.
"""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from primitive import Primitive, implicit, max_bend
import measures

SHEET, ROD, HOLD, ANGLE, PLANE, TOUCH, GROW = 0.35, 3.0, 1.5, 25.0, 0.04, 0.03, 0.03
NEAR, FIT, DROP = 3.0, 0.8, 0.03   # growth only where some group part's F < NEAR; footprint fit; largest IoU loss
ELL_GROW, ELL_TOL, ELL_RATIO = (2.2, 1.15), 0.06, 0.6   # how far an ellipse footprint may reach past the seen points (level panels: tops
# and seats, seen from above, are often half hidden; other panels: their outline is seen); its boundary fit tolerance;
# its median boundary distance must be below ELL_RATIO x the rectangle's
COVER, COVER_R = (0.4, 0.8), 0.03   # share of the slab's footprint within COVER_R of its seen points: (ellipse, rectangle)
SNAP = 12.0                 # degrees: a panel this close to level (upright) is made exactly level (upright)
E_SLAB = (0.15, 0.15)
PTS_THICK = True
BEND = True                # n1: a panel group refused as a flat slab is tried as one slab with a circular bend
BEND_PAIRS = True          # n1: two touching sheet-like parts at an angle (<= BEND_ANGLE) may become one bent slab
BEND_ANGLE, BEND_SHEET = 50.0, 0.45
PAIRS = True               # n1: a group refused as a whole is tried pair by pair
LAST = {}
CH_UP = 0.0003             # n1: a merge may raise the exact Chamfer distance (vs the given points) by at most this


def _sheet(p):
    a = np.sort(np.asarray(p.size, float))
    return a[0] <= SHEET * a[1] and a[2] < ROD * a[1]


def _normal(p):
    return np.asarray(p.R, float)[:, int(np.argmin(p.size))]


def _rect(Q):
    """Smallest-area rectangle of 2-D points Q: (unit axis u, unit axis v)."""
    try: H = Q[ConvexHull(Q).vertices]
    except Exception: H = Q
    best = None
    for k in range(len(H)):
        d = H[(k + 1) % len(H)] - H[k]; n = np.linalg.norm(d)
        if n < 1e-9: continue
        u = d / n; v = np.array([-u[1], u[0]])
        A = np.ptp(H @ u) * np.ptp(H @ v)
        if best is None or A < best[0]: best = (A, u, v)
    if best is None: return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    return best[1], best[2]


def _round(pu, pv, lu, hu, lv, hv, m=48):
    """Is the footprint (convex hull of the 2-D points) closer to the ellipse inscribed in its rectangle than to the
    rectangle?  IoU of the hull with each, on an m x m raster of the rectangle."""
    try: Eq = ConvexHull(np.stack([pu, pv], 1)).equations
    except Exception: return False
    gu, gv = np.meshgrid(lu + (np.arange(m) + 0.5) * (hu - lu) / m, lv + (np.arange(m) + 0.5) * (hv - lv) / m)
    G = np.stack([gu.ravel(), gv.ravel()], 1); inh = (G @ Eq[:, :2].T + Eq[:, 2] <= 1e-9).all(1)
    ell = (((G[:, 0] - (hu + lu) / 2) / ((hu - lu) / 2)) ** 2 + ((G[:, 1] - (hv + lv) / 2) / ((hv - lv) / 2)) ** 2) <= 1
    iou_e = (inh & ell).sum() / max((inh | ell).sum(), 1); iou_r = inh.mean()
    LAST.update(iou_e=float(iou_e), iou_r=float(iou_r))
    return iou_e > iou_r, max(iou_e, iou_r)


def _boundary(pu, pv, step=0.005):
    """Points spaced `step` along the convex hull of the 2-D points."""
    Z = np.stack([pu, pv], 1); H = Z[ConvexHull(Z).vertices]; out = []
    for k in range(len(H)):
        A, B = H[k], H[(k + 1) % len(H)]; m = max(int(np.linalg.norm(B - A) / step), 1)
        out.append(A + (B - A) * (np.arange(m)[:, None] / m))
    return np.concatenate(out)


def _ellipse(pu, pv, lu, hu, lv, hv, grow):
    """(centre u, centre v, half u, half v) of an axis-aligned ellipse (in the rectangle's axes) fitted to the hull
    boundary, when it fits the boundary better than the rectangle does (median distance); else None.  An ellipse may
    reach beyond the seen points (a disk seen from one side) by at most `grow` x the rectangle's half-lengths."""
    try: B = _boundary(pu, pv)
    except Exception: return None
    u, v = B[:, 0], B[:, 1]; keep = np.ones(len(B), bool); sol = None
    for _ in range(3):                                         # A u^2 + C v^2 + D u + E v = 1, refit on the closer half
        M = np.stack([u * u, v * v, u, v], 1)[keep]
        try: sol = np.linalg.lstsq(M, np.ones(len(M)), rcond=None)[0]
        except np.linalg.LinAlgError: return None
        A, C, D, E = sol
        if A <= 0 or C <= 0: return None
        cu, cv = -D / (2 * A), -E / (2 * C); g = 1 + A * cu * cu + C * cv * cv
        if g <= 0: return None
        au, av = np.sqrt(g / A), np.sqrt(g / C)
        dev = np.abs(np.sqrt(((u - cu) / au) ** 2 + ((v - cv) / av) ** 2) - 1) * min(au, av)
        keep = dev <= np.quantile(dev, 0.75)
    ru, rv = (hu - lu) / 2, (hv - lv) / 2
    if au > grow * ru or av > grow * rv: return None
    drect = np.minimum.reduce([np.abs(u - lu), np.abs(u - hu), np.abs(v - lv), np.abs(v - hv)])
    de, dr = float(np.median(dev)), float(np.median(drect))
    LAST.update(dev_e=de, dev_r=dr)
    if de < ELL_RATIO * dr and de < ELL_TOL * min(au, av): return float(cu), float(cv), float(au), float(av)
    return None


def _grow(Q, P, n, c, half, steps=6):
    """Seen points of the same panel: within `half` of the plane (c, n) and linked to Q by gaps < TOUCH."""
    cand = P[np.abs((P - c) @ n) <= half]
    if len(cand) == 0: return Q
    tr = cKDTree(cand); sel = np.zeros(len(cand), bool)
    sel[np.unique(np.concatenate([np.array(x, int) for x in tr.query_ball_point(Q, TOUCH)] + [np.zeros(0, int)]))] = True
    for _ in range(steps):
        nb = tr.query_ball_point(cand[sel], TOUCH)
        new = np.zeros(len(cand), bool); new[np.unique(np.concatenate([np.array(x, int) for x in nb] + [np.zeros(0, int)]))] = True
        if not (new & ~sel).any(): break
        sel |= new
    return np.concatenate([Q, cand[sel]])


def _slab(parts, Q, P, bend=False):
    """One slab for the parts `parts` that hold the seen points Q (P: all seen points); None when the footprint is
    neither a rectangle nor an ellipse (IoU of its hull with the better one below FIT: a triangle, an L)."""
    c = Q.mean(0); _, _, Vt = np.linalg.svd(Q - c, full_matrices=False); n = Vt[2]
    th0 = max(float(np.asarray(p.size, float).min()) for p in parts)
    near = np.min(np.stack([implicit(p, P) for p in parts]), 0) < NEAR      # growth stays near the group's own parts
    Q = _grow(Q, P[near], n, c, max(2 * th0, GROW))
    c = Q.mean(0); _, _, Vt = np.linalg.svd(Q - c, full_matrices=False)
    n = Vt[2]
    if bend: pass                                              # n1: a bent panel keeps its own plane (a reclined back snapped upright missed its ends)
    elif abs(n[1]) >= np.cos(np.radians(SNAP)): n = np.array([0.0, 1.0, 0.0])           # near-horizontal panel: level it
    elif abs(n[1]) <= np.sin(np.radians(SNAP)): n = np.array([n[0], 0.0, n[2]]) / np.linalg.norm([n[0], n[2]])   # near-vertical: upright
    e1 = np.cross(n, [0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    L = np.stack([(Q - c) @ e1, (Q - c) @ e2], 1)
    u2, v2 = _rect(L)
    ax_u = u2[0] * e1 + u2[1] * e2; ax_v = v2[0] * e1 + v2[1] * e2
    pu, pv = (Q - c) @ ax_u, (Q - c) @ ax_v
    lu, hu = np.quantile(pu, [0.01, 0.99]); lv, hv = np.quantile(pv, [0.01, 0.99])
    th, mid, wsum = 0.0, 0.0, 0.0                              # thickness: the thickest part's; mid-plane: their mean, by volume
    for p in parts:
        a = np.asarray(p.size, float); v = float(np.prod(a))
        th = max(th, float(a.min())); mid += v * float((np.asarray(p.t) - c) @ n); wsum += v
    th = max(th, 0.004); mid /= max(wsum, 1e-12)
    if PTS_THICK:                                              # n1: thickness and mid-plane from the panel's seen points
        dn = (Q - c) @ n; lo_n, hi_n = np.quantile(dn, [0.02, 0.98])
        th = float(np.clip((hi_n - lo_n) / 2, 0.004, th)); mid = float((hi_n + lo_n) / 2)
    ell = _ellipse(pu, pv, lu, hu, lv, hv, ELL_GROW[0] if abs(n[1]) > 0.99 else ELL_GROW[1])
    if ell is not None:                                        # round: the fitted ellipse (completes a half-seen disk)
        e = (E_SLAB[0], 1.0); cu, cv, au, av = ell; lu, hu, lv, hv = cu - au, cu + au, cv - av, cv + av
    else:
        rnd, fit = _round(pu, pv, lu, hu, lv, hv)
        if fit < FIT: return None
        e = (E_SLAB[0], E_SLAB[1])
    m = 24; gu, gv = np.meshgrid(lu + (np.arange(m) + 0.5) * (hu - lu) / m, lv + (np.arange(m) + 0.5) * (hv - lv) / m)
    G = np.stack([gu.ravel(), gv.ravel()], 1)
    if e[1] == 1.0: G = G[(((G[:, 0] - (hu + lu) / 2) / ((hu - lu) / 2)) ** 2 + ((G[:, 1] - (hv + lv) / 2) / ((hv - lv) / 2)) ** 2) <= 1]
    cover = float((cKDTree(np.stack([pu, pv], 1)).query(G, k=1)[0] <= COVER_R).mean()) if len(G) else 0.0
    LAST.update(cover=cover)
    if cover < COVER[0 if e[1] == 1.0 else 1]: return None       # the slab would mostly span space no seen point is near
    t = c + ax_u * (hu + lu) / 2 + ax_v * (hv + lv) / 2 + n * mid
    R = np.stack([ax_u, ax_v, n], 1)
    if np.linalg.det(R) < 0: R[:, 1] = -R[:, 1]
    size = np.array([max((hu - lu) / 2, 0.005), max((hv - lv) / 2, 0.005), th])
    if bend:                                                   # n1: one circular bend where the panel curves (a back of two halves at an angle)
        uc, vc = pu - (hu + lu) / 2, pv - (hv + lv) / 2; dn = (Q - c) @ n - mid
        fits = [np.polyfit(w, dn, 2) for w in (uc, vc)]        # dn ~ q w^2 + b w + a
        sag = [abs(f[0]) * size[i] ** 2 for i, f in enumerate(fits)]
        ax = int(np.argmax(sag)); q, b_, a_ = fits[ax]
        if sag[ax] < 0.5 * th: return None                     # flat enough: the flat slab stands
        res = dn - np.polyval(fits[ax], (uc, vc)[ax])
        r0, r1 = np.quantile(res, [0.02, 0.98]); th_b = float(np.clip((r1 - r0) / 2, 0.004, th))
        size = np.array([size[0], size[1], th_b])
        kb = min(2 * abs(q), 0.95 * float(max_bend(size, np.zeros(2))[1 + ax]))
        b = np.zeros(6)
        if ax == 0: b[2] = kb; b[3] = np.pi / 2 if q > 0 else -np.pi / 2
        else: b[4] = kb; b[5] = 0.0 if q > 0 else np.pi
        if R[:, 2] @ n < 0: b[3 if ax == 0 else 5] += np.pi    # (R keeps n as its z; kept for safety)
        return Primitive(size=size, shape=np.array(e), R=R, t=t + n * (a_ + (r0 + r1) / 2), bend=b, note="n1 panel slab (bent)")
    return Primitive(size=size, shape=np.array(e), R=R, t=t, note="m5 panel slab")


def _iou(prims, X, y, w):
    if not prims: return 0.0
    ins = np.min(np.stack([implicit(p, X) for p in prims]), 0) < 1.0; y = np.asarray(y) > 0.5
    return float((w * (ins & y)).sum() / max((w * (ins | y)).sum(), 1e-12))


def _sheetish(p, ratio):
    """A part thin along one axis (taper-aware widths): smallest half-length <= ratio x middle, not a rod."""
    a = np.asarray(p.size, float).copy(); k = np.asarray(p.taper, float)
    a[0] *= 1 + abs(k[0]); a[1] *= 1 + abs(k[1]); a = np.sort(a)
    return a[0] <= ratio * a[1] and a[2] < ROD * a[1]


def merge_panels(prims, P, X=None, y=None, w=None):
    """-> (new prims, number of groups merged).  With labelled samples (X, y, w), a group is replaced only when the
    IoU of all parts with the labels falls by at most DROP and the exact Chamfer distance rises by at most CH_UP.
    1. Groups of sheets on one plane (normals within ANGLE, centres on each other's mid-plane, held points touching):
       one flat slab; if refused, one bent slab (BEND); if refused, pair by pair (PAIRS).
    2. (n1) BEND_PAIRS: two touching sheet-like parts at an angle up to BEND_ANGLE (a back in two halves forming a V,
       a seat curving into its back) -> one bent slab, best pair first."""
    if len(prims) < 2 or len(P) < 20: return prims, 0
    F = np.stack([implicit(p, P) for p in prims])              # (K, n)
    own = np.argmin(F, 0); held = F[own, np.arange(len(P))] < HOLD
    cand = [i for i, p in enumerate(prims) if (held & (own == i)).sum() >= 10 and (_sheet(p) or (BEND_PAIRS and _sheetish(p, BEND_SHEET)))]
    if len(cand) < 2: return prims, 0
    pts = {i: P[held & (own == i)] for i in cand}; trees = {i: cKDTree(pts[i]) for i in cand}
    sh = [i for i in cand if _sheet(prims[i])]
    par = {i: i for i in sh}
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    cosA = np.cos(np.radians(ANGLE)); cosB = np.cos(np.radians(BEND_ANGLE)); edges, bedges = [], []
    for xa in range(len(cand)):
        for ya in range(xa + 1, len(cand)):
            i, j = cand[xa], cand[ya]; ni, nj = _normal(prims[i]), _normal(prims[j]); c = abs(ni @ nj)
            if c < cosB: continue
            if np.min(trees[i].query(pts[j], k=1)[0]) > TOUCH: continue
            d = np.asarray(prims[j].t) - np.asarray(prims[i].t)
            if i in par and j in par and c >= cosA and abs(d @ ni) <= PLANE and abs(d @ nj) <= PLANE:
                par[find(i)] = find(j); edges.append((i, j))
            else: bedges.append((i, j))
    groups = {}
    for i in sh: groups.setdefault(find(i), []).append(i)
    groups = [g for g in groups.values() if len(g) >= 2]
    if not groups and not (BEND_PAIRS and bedges): return prims, 0
    out, k = list(prims), 0
    base = _iou(out, X, y, w) if X is not None else 0.0
    ch0 = measures.surface(measures.as_dict(out), P)["chamfer"]
    gone = set()
    def attempt(g, bends=(False, True)):
        """-> (new parts list, IoU, Chamfer) if replacing the parts g by one slab (flat, or bent when BEND and the flat
        one is refused) passes the guards, else None."""
        for bend in bends:
            if bend and not BEND: continue
            s = _slab([prims[i] for i in g], np.concatenate([pts[i] for i in g]), P, bend=bend)
            if s is None: continue
            ids = set(id(prims[i]) for i in g)
            new = [p for p in out if id(p) not in ids] + [s]
            j = _iou(new, X, y, w) if X is not None else 0.0
            if X is not None and j < base - DROP: continue
            ch = measures.surface(measures.as_dict(new), P)["chamfer"]
            if ch > ch0 + CH_UP: continue
            return new, j, ch
        return None
    def best_pairs(pairs, bends):
        nonlocal out, base, ch0, k
        while True:
            best = None
            for (i, j) in pairs:
                if i in gone or j in gone: continue
                r = attempt([i, j], bends)
                if r is not None and (best is None or r[1] - 10 * r[2] > best[1][1] - 10 * best[1][2]): best = ((i, j), r)
            if best is None: return
            (i, j), (out, base, ch0) = best; gone.update((i, j)); k += 1
    for g in groups:
        r = attempt(g)
        if r is not None:
            out, base, ch0 = r; k += 1; gone.update(g); continue
        if len(g) > 2 and PAIRS:                     # the whole group failed: its touching pairs instead, best first
            best_pairs([(i, j) for (i, j) in edges if i in g and j in g], (False, True))
    if BEND_PAIRS and BEND:
        best_pairs(bedges, (True,))
    return out, k
