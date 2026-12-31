"""(m5, swarm12) Free-standing rods: a rod that touches no other part.

Legs, posts and stretchers made by legs.py, straight_posts and the fit sometimes end in the air: the 4th leg of a stool
seen only near the floor stops well below the seat, a stretcher floats between the legs, a 5 cm stub stands on the
floor beside a leg.  In a picture each one is a loose stick.  extend_rods (m2) closes such gaps only where seen points
run through them; here the rule is for rods that touch nothing at all:

1. A rod is a part whose longest half-length is >= ELONG x its middle one.  It touches another part when a vertex of
   its surface mesh lies inside that part grown a little (F < TOUCH).
2. From each end, along the rod's axis, the first point inside another part (or within PROBE of its surface) within
   REACH is found.  The rod is stretched to it (overlap OVER), the far end fixed; both ends may be stretched.
3. A free rod that meets nothing in either direction is dropped when it is short (length < DROP_LEN), else kept.
No seen points are needed for the stretch: a rod hanging free is a worse picture than one that runs through space the
camera did not see.
"""
import numpy as np
from scipy.spatial import cKDTree
from primitive import Primitive, implicit
import measures

ELONG, TOUCH, REACH, PROBE, OVER, DROP_LEN, STEP = 3.0, 1.15, 0.45, 0.015, 0.005, 0.12, 0.005


def _rod(p):
    a = np.sort(np.asarray(p.size, float)); return a[2] >= ELONG * a[1]


def fix_free_rods(prims, fixed=0):
    """-> (prims, number stretched, number dropped).  The last `fixed` parts are neither moved nor dropped."""
    prims = list(prims); n = len(prims)
    if n < 2: return prims, 0, 0
    V = [measures.part_mesh(q.size, q.shape, q.R, q.t, N=16, taper=q.taper, bend=q.bend)[0] for q in prims]
    def touches(i, Vi):
        return any((implicit(prims[j], Vi) < TOUCH).any() for j in range(n) if j != i)
    drop, ns = set(), 0
    for i in range(n - fixed):
        p = prims[i]
        if not _rod(p) or touches(i, V[i]): continue
        a = np.array(p.size, float); L = int(np.argmax(a)); u = np.asarray(p.R, float)[:, L]
        others = [j for j in range(n) if j != i and j not in drop]
        if not others: continue
        T = cKDTree(np.concatenate([V[j] for j in others]))
        ks = np.arange(1, int(REACH / STEP) + 1) * STEP; moved = False
        for sgn in (1.0, -1.0):
            X = p.t + sgn * (a[L] + ks)[:, None] * u
            hit = np.isfinite(T.query(X, k=1, distance_upper_bound=PROBE)[0])
            for j in others: hit |= implicit(prims[j], X) < 1.0
            if not hit.any(): continue
            dd = ks[int(np.argmax(hit))] + OVER; a2 = a.copy(); a2[L] = a[L] + dd / 2
            p = Primitive(size=a2, shape=p.shape, R=p.R, t=np.asarray(p.t) + sgn * u * dd / 2, taper=p.taper, bend=p.bend,
                          note=(p.note + " +m5 free rod joined")[:200])
            a = a2; moved = True
        if moved: prims[i] = p; V[i] = measures.part_mesh(p.size, p.shape, p.R, p.t, N=16, taper=p.taper, bend=p.bend)[0]; ns += 1
        elif 2 * a[L] < DROP_LEN: drop.add(i)
    return [q for k, q in enumerate(prims) if k not in drop], ns, len(drop)


ISLAND_GAP, ISLAND_FLOOR, ISLAND_OVER, ISLAND_VERT = 0.15, 0.03, 0.01, 0.5
ISLAND_ALIGN = 0.8


def join_islands(prims, P, fixed=0):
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
    floor = float(np.min(np.asarray(P, float)[:, 1])) + ISLAND_FLOOR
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
            p = prims[k]; R = np.asarray(p.R, float); a = np.array(p.size, float)
            gv = (vb - va) / dist; L = int(np.argmax(np.abs(R.T @ gv))); s = float(np.sign(R[:, L] @ gv))
            step = dist + ISLAND_OVER
            if abs(gv[1]) < ISLAND_VERT or L == int(np.argmin(a)): continue   # only vertical gaps, never across a slab's thickness
            if abs(R[:, L] @ gv) < ISLAND_ALIGN: continue                    # the stretch axis must point across the gap (else a wing grows sideways, 8938_27)
            along = step / abs(R[:, L] @ gv)
            a2 = a.copy(); a2[L] = a[L] + along / 2; t = np.asarray(p.t) + s * R[:, L] * along / 2
            prims[k] = Primitive(size=a2, shape=p.shape, R=p.R, t=t, taper=p.taper, bend=p.bend, note=(p.note + " +m5 island joined")[:200])
            joined += 1; changed = True
        if not changed: break
    return prims, joined
