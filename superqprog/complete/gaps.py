"""Gaps (n1, swarm13; the reference program's m2 close_gaps): pieces that are joined in the object often come out with a
small vertical gap between them -- a back hovering over its seat, posts or a pole stopping short of the top they
carry, a pole in two pieces.  Seen next to the network, whose pieces touch, that looks broken.

For each pair of parts one above the other (the smaller footprint, seen from above, lies by >= `share` inside the
other's footprint) with a vertical gap in (0, `gap`), the part that carries less (footprint area < `ratio` x the
other's, or a standing rod: vertical half-length >= `rod` x its other half-lengths) is stretched along its near-vertical
axis, its far end fixed, until it overlaps the other by `over`.  Only parts with an axis within acos(`cos`) of the
vertical move.  Repeated until nothing changes (at most 3 rounds).  The dataset's frame has y up.
"""
import numpy as np
from primitive import Primitive
import measures
from primitive import implicit
HELD = 1.3                   # n1: a given point is explained by a part when its F < HELD


def _vertical_axis(p, cos):
    j = int(np.argmax(np.abs(p.R[1, :])))
    return j if abs(p.R[1, j]) >= cos else -1


def _axis_ok(a, j):
    """n1: may a part of half-lengths a be stretched along its axis j?  Never along its thinnest axis (a shelf grew into
    a wall), and a rod (longest >= 2 x the middle) only along its length (an arm rail grew into a plate)."""
    o = np.argsort(a)
    if j == o[0] and a[o[0]] <= 0.5 * a[o[1]]: return False      # across a sheet's thickness: no (a block's short axis may grow: a cabin over its deck)
    return not (a[o[2]] >= 2 * a[o[1]] and j != o[2])


def _filled(P, lo_xz, hi_xz, y0, y1, fill, binh=0.01):
    """Do the seen points fill the column over the box lo_xz..hi_xz (x, z) between heights y0 < y1?  Share of 1-cm
    height bins holding a point >= fill.  With complete clouds a real joint has surface points in its gap."""
    if P is None: return True
    m = (P[:, 0] >= lo_xz[0]) & (P[:, 0] <= hi_xz[0]) & (P[:, 2] >= lo_xz[1]) & (P[:, 2] <= hi_xz[1]) & (P[:, 1] > y0) & (P[:, 1] < y1)
    nb = max(int(np.ceil((y1 - y0) / binh)), 1)
    if m.sum() == 0: return False
    b = np.clip(((P[m, 1] - y0) / (y1 - y0) * nb).astype(int), 0, nb - 1)
    return len(np.unique(b)) >= fill * nb


class _Guard:
    """n1: label-IoU guard for single stretches: IoU of the parts with the labelled uniform samples (X, y) may fall by
    at most `drop` per stretch (a display's screen pushed through its base lost 0.08 true IoU)."""
    def __init__(self, prims, X, y, drop):
        self.X, self.y, self.drop = X, (None if y is None else np.asarray(y) > 0.5), drop
        self.F = None if X is None else np.stack([implicit(q, X) < 1.0 for q in prims])

    def ok(self, i, q):
        if self.X is None: return True
        old = self.F.any(0); Fi = implicit(q, self.X) < 1.0; F2 = self.F.copy(); F2[i] = Fi; new = F2.any(0)
        iou = lambda m: (m & self.y).sum() / max((m | self.y).sum(), 1)
        if iou(new) < iou(old) - self.drop: return False
        self.F = F2; return True


def close_gaps(prims, P=None, gap=0.12, cos=0.9, ratio=0.5, rod=3.0, over=0.005, share=0.5, fill=0.6, N=16, X=None, y=None, drop=0.005):
    prims = list(prims); n = len(prims)
    if n < 2: return prims, 0
    nmoved = 0; guard = _Guard(prims, X, y, drop)
    Fh = np.stack([implicit(q, P) < HELD for q in prims]) if P is not None else None   # (n, points): held by part
    for _ in range(3):
        V = [measures.part_mesh(p.size, p.shape, p.R, p.t, N=N, taper=p.taper, bend=p.bend)[0] for p in prims]
        lo = np.array([v.min(0) for v in V]); hi = np.array([v.max(0) for v in V])
        area = np.maximum((hi[:, 0] - lo[:, 0]) * (hi[:, 2] - lo[:, 2]), 1e-9)
        moved = False
        for i in range(n):
            p = prims[i]; j = _vertical_axis(p, cos)
            if j < 0: continue
            a = np.array(p.size, float); others = np.delete(a, j); is_rod = a[j] >= rod * others.max()
            if not _axis_ok(a, j): continue
            best = None
            for k in range(n):
                if k == i: continue
                if not (is_rod or area[i] < ratio * area[k]): continue
                ox = max(0.0, min(hi[i, 0], hi[k, 0]) - max(lo[i, 0], lo[k, 0])); oz = max(0.0, min(hi[i, 2], hi[k, 2]) - max(lo[i, 2], lo[k, 2]))
                if ox * oz < share * min(area[i], area[k]): continue
                inf = (V[k][:, 0] >= lo[i, 0]) & (V[k][:, 0] <= hi[i, 0]) & (V[k][:, 2] >= lo[i, 2]) & (V[k][:, 2] <= hi[i, 2])
                if inf.sum() < 3: inf = np.ones(len(V[k]), bool)
                up_gap = V[k][inf, 1].min() - hi[i, 1]; dn_gap = lo[i, 1] - V[k][inf, 1].max()
                for g, sgn in ((up_gap, 1.0), (dn_gap, -1.0)):
                    if 0 < g < gap and (best is None or g < best[0]):
                        y0, y1 = (hi[i, 1], hi[i, 1] + g) if sgn > 0 else (lo[i, 1] - g, lo[i, 1])
                        free = None if Fh is None else P[~np.delete(Fh, [i, k], axis=0).any(0)]   # points no third part explains (a display's neck under its screen)
                        if _filled(free, lo[i, [0, 2]], hi[i, [0, 2]], y0, y1, fill): best = (g, sgn)   # n1: only where seen points span the gap
            if best is None: continue
            g, sgn = best; d = g + over
            u = p.R[:, j] * np.sign(p.R[1, j])
            a2 = a.copy(); a2[j] = a[j] + d / 2 / abs(p.R[1, j])
            t2 = np.asarray(p.t, float) + sgn * u * (d / 2 / abs(p.R[1, j]))
            q = Primitive(size=a2, shape=p.shape, R=p.R, t=t2, taper=p.taper, bend=p.bend, note=(p.note + " +n1 gap closed")[:200])
            if not guard.ok(i, q): continue
            prims[i] = q; moved = True; nmoved += 1
        if not moved: break
    return prims, nmoved


# ---- floating groups (the reference program's m5 freerods.join_islands) ----
from scipy.spatial import cKDTree
from primitive import implicit
TOUCH = 1.15                 # a part touches another when a mesh vertex of it has F < TOUCH in the other
ISLAND_GAP, ISLAND_FLOOR, ISLAND_OVER, ISLAND_VERT = 0.15, 0.03, 0.01, 0.5
ISLAND_ALIGN = 0.8
ISLAND_FILL, ISLAND_NEAR = 0.6, 0.02


def join_islands(prims, P, fixed=0, X=None, y=None, drop=0.005):
    """(m5) Groups of parts that touch neither the main group (the one holding the largest part) nor the floor (lowest
    seen point + ISLAND_FLOOR) float: a chair back hovering over the seat, a shade over its stem.  If the shortest gap
    between a floating group's surface and the main group's is at most ISLAND_GAP, the part of the group nearest to the
    main group is stretched across it: along its local axis best aligned with the gap (that half-length grows by half
    the gap plus ISLAND_OVER, the centre moves by the same towards the main group; the far side stays where the seen
    points put it).  Only gaps that are mostly vertical (|gap direction . up| >= ISLAND_VERT: a back over its seat, a
    bar hanging under its pole) and only when that axis is not the part's thinnest one; nothing is moved sideways
    (moving shelves onto posts lost IoU 0.1 and looked no better, 81483_94).
    The last `fixed` parts never move.  -> (prims, number joined)"""
    prims = list(prims); n = len(prims)
    if n < 2: return prims, 0
    floor = float(np.min(np.asarray(P, float)[:, 1])) + ISLAND_FLOOR; PT = cKDTree(np.asarray(P, float))
    joined = 0
    for _ in range(3):
        V = [measures.part_mesh(q.size, q.shape, q.R, q.t, N=16, taper=q.taper, bend=q.bend)[0] for q in prims]
        adj = np.eye(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and (implicit(prims[j], V[i]) < TOUCH).any(): adj[i, j] = adj[j, i] = True
        comp = -np.ones(n, int); c = 0
        for s in range(n):
            if comp[s] >= 0: continue
            st = [s]; comp[s] = c
            while st:
                k = st.pop()
                for j in np.nonzero(adj[k])[0]:
                    if comp[j] < 0: comp[j] = c; st.append(j)
            c += 1
        main = comp[int(np.argmax([np.prod(q.size) for q in prims]))]
        Mi = [k for k in range(n) if comp[k] == main]
        if len(Mi) == n: break
        T = cKDTree(np.concatenate([V[k] for k in Mi])); changed = False
        for g in set(comp) - {main}:
            G = [k for k in range(n) if comp[k] == g]
            if any(V[k][:, 1].min() <= floor for k in G): continue          # stands on the floor
            movable = [k for k in G if k < n - fixed]
            if not movable: continue
            best = None
            for k in movable:
                d, idx = T.query(V[k], k=1); a = int(np.argmin(d))
                if best is None or d[a] < best[0]: best = (d[a], k, V[k][a], T.data[idx[a]])
            dist, k, va, vb = best
            if dist > ISLAND_GAP or dist < 1e-6: continue
            # n1: the part across the gap on the main side, when it is a rod pointing across the gap (a stem under a
            # floating head), is the one stretched: a head stretched down to its stem grew into a blob (lamp-9b34aba7)
            Mv = np.concatenate([[m] * len(V[m]) for m in Mi]); mo = int(Mv[int(T.query(vb[None], k=1)[1][0])]); pair = (k, mo)
            if mo < n - fixed:
                q = prims[mo]; aq = np.array(q.size, float); Rq = np.asarray(q.R, float); gq = (va - vb) / dist
                Lq = int(np.argmax(np.abs(Rq.T @ gq))); oq = np.argsort(aq)
                if Lq == oq[2] and aq[oq[2]] >= 2 * aq[oq[1]] and abs(Rq[:, Lq] @ gq) >= ISLAND_ALIGN: k, va, vb = mo, vb, va
            p = prims[k]; R = np.asarray(p.R, float); a = np.array(p.size, float)
            gv = (vb - va) / dist; L = int(np.argmax(np.abs(R.T @ gv))); s = float(np.sign(R[:, L] @ gv))
            step = dist + ISLAND_OVER
            if abs(gv[1]) < ISLAND_VERT or not _axis_ok(a, L): continue   # only vertical gaps; never across a slab's thickness, a rod only along its length
            if abs(R[:, L] @ gv) < ISLAND_ALIGN: continue                    # the stretch axis must point across the gap (else a wing grows sideways, 8938_27)
            if ISLAND_FILL:                                                  # n1: seen points must lie along the gap (complete clouds: a real joint is seen)
                seg = va[None] + (vb - va)[None] * np.linspace(0.1, 0.9, 9)[:, None]
                Fo = np.stack([implicit(q, P) < HELD for j2, q in enumerate(prims) if j2 not in pair]) if n > 2 else np.zeros((1, len(P)), bool)
                Pf = P[~Fo.any(0)]
                if len(Pf) == 0 or (cKDTree(Pf).query(seg, k=1)[0] <= ISLAND_NEAR).mean() < ISLAND_FILL: continue
            along = step / abs(R[:, L] @ gv)
            a2 = a.copy(); a2[L] = a[L] + along / 2; t = np.asarray(p.t) + s * R[:, L] * along / 2
            q = Primitive(size=a2, shape=p.shape, R=p.R, t=t, taper=p.taper, bend=p.bend, note=(p.note + " +n1 island joined (m5)")[:200])
            if not _Guard(prims, X, y, drop).ok(k, q): continue
            prims[k] = q; joined += 1; changed = True
        if not changed: break
    return prims, joined
