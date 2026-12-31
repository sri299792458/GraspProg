"""(m2) A flat foot under a narrow stem as ONE part.

Lamps, pedestal tables and stools often stand on a flat round or square foot under a much narrower stem.  The fit
covers the foot with several small flat shards at odd angles, where a person sees one disc.  This step looks at the
seen points only:

1. Height profile from the floor (lowest seen point) up, in bins of `BIN` of the object's height: the horizontal
   spread of each bin (90% quantile of the distance of its points from their own median).
2. A foot: the bottom bins up to height h_f (at most `HMAX` of the height: a flat plate, not a cone or bell base) are
   wide (spread r_f), and the bins just above them are narrow (spread <= `NECK` x r_f) for at least `NECK_H` of the
   height: a stem stands on a plate.
3. Its outline from the foot points seen from above: the 5-95% quantile rectangle in the program's frame (its sides
   within `ASPECT` of each other, else no foot: a cord or rail lies on the floor too).  A disc when its width along the two diagonals
   is below `CORNER` x its width along the axes (a disc: ~1.0, a square: ~1.3-1.4);
   sizes from the quantiles of a uniform disc (+-0.8 r) or square (+-0.9 of the half-side).  The
   foot points must fill it (>= `FILL` of a 6 x 6 grid of cells over it hold a point: a disc, not a ring of legs).
4. Every part whose mesh lies at least `INSIDE` inside the foot zone (outline grown 15%, up to 1.5 h_f) is replaced by
   one upright part: a cylinder (exponents 0.2, 1) or a box (0.2, 0.2) over the outline, from the floor to h_f.
Parts given as `fixed` (rings, pots, boards) are never touched.  If no part lies in the zone nothing is added.
"""
import numpy as np
from primitive import Primitive

BIN, HMAX, NECK, NECK_H, FILL, INSIDE, MIN_PTS, ASPECT, CORNER = 0.02, 0.08, 0.5, 0.08, 0.6, 0.7, 30, 1.6, 1.15


def find_foot(P):
    """-> dict(kind, c, r, half, ang, y0, h) or None.  P: seen points, program frame (y up)."""
    P = np.asarray(P, float); y = P[:, 1]; y0, y1 = y.min(), y.max(); H = y1 - y0
    if H <= 1e-6: return None
    nb = int(np.ceil(HMAX / BIN)) + int(np.ceil(NECK_H / BIN)) + 1
    b = np.floor((y - y0) / (BIN * H)).astype(int)
    base = P[b == 0]
    if len(base) < MIN_PTS: return None
    c0 = np.median(base[:, [0, 2]], axis=0)
    spread = []
    for k in range(nb):                                       # each bin's own width (the stem need not stand over c0)
        Q = P[b == k]
        spread.append(np.quantile(np.linalg.norm(Q[:, [0, 2]] - np.median(Q[:, [0, 2]], axis=0), axis=1), 0.9) if len(Q) >= 5 else np.nan)
    spread = np.array(spread)
    r0 = spread[0]
    if not np.isfinite(r0) or r0 <= 0: return None
    kf = 0                                                    # last wide bin
    while kf + 1 < int(np.ceil(HMAX / BIN)) and np.isfinite(spread[kf + 1]) and spread[kf + 1] > NECK * r0: kf += 1
    nk = int(np.ceil(NECK_H / BIN)); neck = spread[kf + 1: kf + 1 + nk]
    if len(neck) < nk or not np.all(np.isfinite(neck)) or np.any(neck > NECK * r0): return None
    h = (kf + 1) * BIN * H
    F = P[(y - y0) < h][:, [0, 2]]
    if len(F) < MIN_PTS: return None
    th = np.radians(np.arange(0.0, 180.0, 3.0)); D = np.c_[np.cos(th), np.sin(th)]
    W = np.quantile(F @ D.T, 0.95, axis=0) - np.quantile(F @ D.T, 0.05, axis=0)      # 5-95% width along each direction
    k = int(np.argmin([W[i] * W[(i + 30) % 60] for i in range(30)]))                   # min-area rectangle (directions i, i + 90 deg)
    ext = np.array([W[k], W[(k + 30) % 60]]); ang = float(th[k])
    if ext.max() > ASPECT * max(ext.min(), 1e-9): return None      # a foot is compact (a cord or a rail on the floor is not)
    Rf = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])            # columns: the rectangle's axes in (x, z)
    L = F @ Rf; c = Rf @ ((np.quantile(L, 0.95, axis=0) + np.quantile(L, 0.05, axis=0)) / 2); half = ext / 2
    circle = W.max() / W.min() < CORNER                        # a disc is equally wide in every direction (~1.0); a square ~1.3
    if circle:
        rc = float(half.mean() / 0.8)                          # the 5-95% quantiles of a uniform disc lie at +-0.8 r
        Lc = (F - c) @ Rf; glo, ghi = -np.array([rc, rc]), np.array([rc, rc])
    else:
        rc = float(half.max()); half = half / 0.9             # ... of a uniform square at +-0.9 of its half-side
        Lc = (F - c) @ Rf; glo, ghi = -half, half
    F = Lc
    cell = np.floor((F - glo) / np.maximum(ghi - glo, 1e-9) * 6).astype(int)
    ok = (cell >= 0).all(1) & (cell < 6).all(1)
    if circle:
        g = (np.stack(np.meshgrid(np.arange(6), np.arange(6)), -1).reshape(-1, 2) + 0.5) / 6 * 2 - 1   # cell centres in [-1, 1]
        inside_cells = set(map(tuple, np.argwhere((np.linalg.norm(g.reshape(6, 6, 2), axis=2) <= 1.0))))
        held = set(map(tuple, cell[ok][:, ::-1])) & inside_cells
        fill = len(held) / max(len(inside_cells), 1)
    else:
        fill = len(set(map(tuple, cell[ok]))) / 36.0
    if fill < FILL: return None
    return dict(kind="circle" if circle else "box", c=c, r=rc, half=-glo, ang=ang, y0=y0, h=h)


def apply_foot(prims, P, fixed=0, N=12):
    """-> (parts, foot or None).  Parts lying in the foot zone are replaced by one foot part."""
    import measures
    f = find_foot(P)
    if f is None: return prims, None
    def in_zone(V):
        xz = V[:, [0, 2]]
        if f["kind"] == "circle": hor = np.linalg.norm(xz - f["c"], axis=1) <= 1.15 * f["r"]
        else:
            ca, sa = np.cos(f["ang"]), np.sin(f["ang"]); L = (xz - f["c"]) @ np.array([[ca, -sa], [sa, ca]])
            hor = (np.abs(L) <= 1.15 * f["half"]).all(1)
        return hor & (V[:, 1] <= f["y0"] + 1.5 * f["h"])
    keep, drop = [], 0
    for i, p in enumerate(prims):
        if i >= len(prims) - fixed: keep.append(p); continue
        V = measures.part_mesh(p.size, p.shape, p.R, p.t, N=N, taper=p.taper, bend=p.bend)[0]
        if in_zone(V).mean() >= INSIDE: drop += 1
        else: keep.append(p)
    if drop == 0: return prims, None
    hh = f["h"] / 2; ty = f["y0"] + hh
    if f["kind"] == "circle":
        q = Primitive(size=np.array([f["r"], f["r"], hh]), shape=np.array([0.2, 1.0]), R=np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]),
                      t=np.array([f["c"][0], ty, f["c"][1]]), note="m2 foot (disc)")
    else:
        ca, sa = np.cos(f["ang"]), np.sin(f["ang"]); a = f["half"]
        R = np.array([[ca, sa, 0.0], [0.0, 0.0, 1.0], [sa, -ca, 0.0]])       # columns: rectangle axis 1, its normal, up
        q = Primitive(size=np.array([a[0], a[1], hh]), shape=np.array([0.2, 0.2]), R=R, t=np.array([f["c"][0], ty, f["c"][1]]), note="m2 foot (box)")
    nfix = fixed
    return keep[:len(keep) - nfix] + [q] + keep[len(keep) - nfix:], f
