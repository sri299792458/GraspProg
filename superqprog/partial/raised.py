"""Raised tops the parts leave out (m5, swarm12): sofa and armchair arms, and other blocks seen from above.

The prune prices a part at about 0.035 of IoU, so a sofa's arms (small next to the body) are dropped or never fitted,
although the camera saw their tops clearly and the network always draws them.  After the fit:

1. Seen top map: the input is binned into vertical columns of width G; a column's seen top is its highest point.
2. Parts top: per column, the highest height (steps of DY) at which the column's centre lies inside some part.
3. A column is uncovered-raised when its seen top stands more than GAP above the parts top there (or no part is
   under it at all while a part is within NEAR columns), and the seen points near its top are a flat top (their
   heights within FLAT of the seen top hold >= MIN_TOP points).
4. Connected sets of such columns (4-neighbours) of at least MIN_AREA columns that form a strip along one side of the
   footprint (within EDGE columns of it, at least SPAN of the footprint long: an arm, not a cushion lying on the seat)
   become one upright box each: footprint
   = their min-area rectangle (2-98% quantiles of the top points), top = median seen top, bottom = median parts top
   under the set (the floor of the seen points when nothing is under it), shape (0.2, 0.2).
5. A box is kept only if the IoU of all parts with the labelled refine sample does not fall by more than DROP.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
from primitive import Primitive, implicit

G, DY, GAP, FLAT, MIN_TOP, MIN_AREA, NEAR, DROP, MAX_ADD = 0.02, 0.01, 0.04, 0.02, 3, 10, 2, 0.003, 4
HB, PLATEAU, EDGE, SPAN, ASPECT = 0.02, 0.25, 7, 0.4, 1.3
BANDS = True                # m5: candidates are side bands, not connected pieces
SHAPE = (0.2, 0.2)


def _rect(Q):
    try: H = Q[ConvexHull(Q).vertices]
    except Exception: H = Q
    best = None
    for k in range(len(H)):
        d = H[(k + 1) % len(H)] - H[k]; n = np.linalg.norm(d)
        if n < 1e-9: continue
        u = d / n; v = np.array([-u[1], u[0]]); A = np.ptp(H @ u) * np.ptp(H @ v)
        if best is None or A < best[0]: best = (A, u, v)
    return (np.array([1.0, 0.0]), np.array([0.0, 1.0])) if best is None else (best[1], best[2])


def _side_strip(cs, fp):
    """An arm: a strip of columns along one side of the footprint (the program runs in the object's yaw frame, so the
    sides lie along the grid axes), within EDGE columns of that side, and at least SPAN of the footprint long."""
    lo, hi = fp; ext = hi - lo + 1
    for ax in (0, 1):
        o = 1 - ax                                             # the strip runs along axis o, at a side of axis ax
        near_lo = cs[:, ax].max() <= lo[ax] + EDGE; near_hi = cs[:, ax].min() >= hi[ax] - EDGE
        if ext[ax] * ASPECT < ext[o]: continue                 # a long footprint: arms are at its ends, a strip along a long side is a back
        if (near_lo or near_hi) and np.ptp(cs[:, o]) + 1 >= SPAN * ext[o]: return True
    return False


def _iou(prims, X, y, w):
    ins = np.min(np.stack([implicit(p, X) for p in prims]), 0) < 1.0; y = np.asarray(y) > 0.5
    return float((w * (ins & y)).sum() / max((w * (ins | y)).sum(), 1e-12))


def add_raised(prims, P, X=None, y=None, w=None, max_parts=16):
    """-> (prims with the added boxes, number added)."""
    if not prims or len(prims) >= max_parts: return prims, 0
    P = np.asarray(P, float); floor = float(np.quantile(P[:, 1], 0.002)); ytop = float(P[:, 1].max())
    lo = P[:, [0, 2]].min(0) - G; n = np.ceil((P[:, [0, 2]].max(0) + G - lo) / G).astype(int) + 1
    ij = np.clip(((P[:, [0, 2]] - lo) / G).astype(int), 0, n - 1); k = ij[:, 0] * n[1] + ij[:, 1]
    top = np.full(n[0] * n[1], -np.inf); np.maximum.at(top, k, P[:, 1])
    ntop = np.bincount(k[P[:, 1] >= top[k] - FLAT], minlength=n[0] * n[1])
    seen = np.isfinite(top) & (ntop >= MIN_TOP)
    cols = np.argwhere(seen.reshape(n)); cx = lo + (cols + 0.5) * G
    if len(cols) < MIN_AREA: return prims, 0
    ys = np.arange(floor, ytop + DY, DY)
    Y = np.stack([np.repeat(cx[:, 0], len(ys)), np.tile(ys, len(cx)), np.repeat(cx[:, 1], len(ys))], 1)
    ins = (np.min(np.stack([implicit(p, Y) for p in prims]), 0) < 1.0).reshape(len(cx), len(ys))
    ptop = np.where(ins.any(1), ys[np.argmax(np.where(ins, np.arange(len(ys)), -1), 1)], -np.inf)
    T = top.reshape(n)[cols[:, 0], cols[:, 1]]
    PT = np.full(n, -np.inf); PT[cols[:, 0], cols[:, 1]] = ptop
    hist, edges = np.histogram(T, bins=np.arange(floor, ytop + 2 * HB, HB))   # the plateau: the most common seen top
    pk = int(np.argmax(hist)); plateau = float(np.median(T[(T >= edges[pk]) & (T < edges[pk + 1])]))
    if hist[pk] < PLATEAU * len(T): return prims, 0
    raised = np.zeros(n, bool)
    raised[cols[:, 0], cols[:, 1]] = (T > plateau + GAP) & (ptop < plateau + GAP / 2)   # above the plateau where the parts stop at it
    fp = np.argwhere(seen.reshape(n)); fp = (fp.min(0), fp.max(0))       # footprint bounds in columns (yaw frame: sides along the axes)
    if BANDS:                                                  # candidates: all raised columns in the band along each side (sparse arm tops come in pieces)
        R0 = np.argwhere(raised); lo_, hi_ = fp; cands = []
        for ax in (0, 1):
            for near in (R0[:, ax] <= lo_[ax] + EDGE, R0[:, ax] >= hi_[ax] - EDGE):
                cs = R0[near]
                if len(cs) < MIN_AREA: continue
                M = np.zeros(n, bool); M[cs[:, 0], cs[:, 1]] = True; lb, mb = ndimage.label(M)
                big = np.argwhere(lb == 1 + int(np.argmax(ndimage.sum(M, lb, np.arange(1, mb + 1)))))
                cands.append([cs] + ([big] if MIN_AREA <= len(big) < len(cs) else []))   # the whole band, else its largest piece
        cands = sorted(cands, key=lambda c: len(c[0]), reverse=True)[:MAX_ADD]
    else:
        lab, m = ndimage.label(raised)
        if m == 0: return prims, 0
        sizes = ndimage.sum(raised, lab, np.arange(1, m + 1))
        cands = [[np.argwhere(lab == int(i) + 1)] for i in np.argsort(-sizes) if sizes[i] >= MIN_AREA][:MAX_ADD]
    out, added = list(prims), 0
    base = _iou(out, X, y, w) if X is not None else 0.0
    for alts in cands:
      for cs in alts:
        if len(out) >= max_parts: break
        kk = cs[:, 0] * n[1] + cs[:, 1]
        if not _side_strip(cs, fp): continue
        sel = np.isin(k, kk) & (P[:, 1] >= top[k] - FLAT)            # the top points of these columns
        Q = P[sel]
        if len(Q) < 10: continue
        t_hi = float(np.median(top[kk])); b = plateau - GAP / 2          # from just under the plateau (seat) to the seen top
        if t_hi - b < GAP: continue
        Z = Q[:, [0, 2]]; u, v = _rect(Z); c0 = Z.mean(0)
        pu, pv = (Z - c0) @ u, (Z - c0) @ v
        lu, hu = np.quantile(pu, [0.02, 0.98]); lv, hv = np.quantile(pv, [0.02, 0.98])
        hu, lu = hu + G / 2, lu - G / 2; hv, lv = hv + G / 2, lv - G / 2
        cxz = c0 + u * (hu + lu) / 2 + v * (hv + lv) / 2
        R = np.zeros((3, 3)); R[[0, 2], 0] = u; R[[0, 2], 1] = v; R[1, 2] = 1.0     # local x, y horizontal; local z up
        if np.linalg.det(R) < 0: R[:, 1] = -R[:, 1]
        box = Primitive(size=np.array([(hu - lu) / 2, (hv - lv) / 2, (t_hi - b) / 2 + DY]), shape=np.array(SHAPE), R=R,
                        t=np.array([cxz[0], (t_hi + b) / 2, cxz[1]]), note="m5 raised top")
        new = out + [box]
        if X is not None:
            j = _iou(new, X, y, w)
            if j < base - DROP: continue
            base = j
        out, added = new, added + 1
        break
    return out, added
