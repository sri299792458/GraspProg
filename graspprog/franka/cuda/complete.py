"""Single views: guess the hidden back of the object before decompose (c2, extrusion).

A single view (one depth camera; the flag is given, sqg4.contract.Scene.view) only shows the side facing the camera.
Parts fitted to that shell leave the back open and the gripper's fingers run through it.  Here each seen pixel's ray
is continued behind the seen surface (a column), the resulting solid is voxelised, and virtual points are put on its
boundary where no seen point is.  decompose then runs on seen + virtual points (it fits the parts to the seen ones).

View axis: the line from the mean of the seen points to the GIVEN camera position.  Rays are taken parallel to that
axis (the object spans ~10-20 deg of the camera's field of view).  Only when a view comes without a usable camera is
the axis guessed from the points: the direction along which they form a single layer (a depth image has one point per
ray; view_axis), pointing to the side where the points are densest across it (a pixel's footprint grows with distance;
camera_side).
c6: a surface of revolution (revolve.py) is revolved instead of extruded when the seen points fit one well; the
revolved points then count as seen points.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import geom
import kern
import revolve

BETA = 0.15            # back plane: this share of the seen depth range behind the deepest seen point
K_DT = 1.4             # a column is at most K_DT x twice its pixel's distance to the outline deep
# The extrusion axis is the line to the given camera (coordinator 2026-11-21).  The other choice tried, the direction in
# which the seen points form one layer (view_axis) with its sign from the given camera, was worse on 800 training views
# (dev + a second set: AUC -0.0110 +- 0.0038) and is now used only when no camera is given.
MAX_VIRT = 4000        # virtual points kept at most (random subset, fixed seed)
REV_EMPTY = 0.06       # c6: a surface of revolution is used when at most this share of the revolved points lands in seen-empty space
REV_LRES, REV_PROF = 2.2, 0.15   # c6: normal lines within 2.2 spacings of the axis (median); radius spread per height <= 15%
REV_K = 12             # c6: the seen points are turned about the axis in steps of 360 / REV_K degrees (REV_K - 1 copies)
REV_CAM_D = 0.3        # [m] a tuned constant, equal to the nearest camera distance of the round's training renderer
                       # (0.30-0.60 m).  It sets how far outside the seen outline a revolved point may lie: the
                       # extrusion's rays are parallel, a real camera's diverge, so the camera's outline of the back
                       # is up to about r^2 / (camera distance) wider than the seen outline


def fib(n):
    i = np.arange(n) + 0.5; phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def basis(u):
    """(numpy original: a = x or y axis; e1 = np.cross(u, a) / its norm; e2 = np.cross(u, e1); geom.basis3 gives the same numbers)"""
    return geom.basis3(float(u[0]), float(u[1]), float(u[2]), 0 if abs(u[0]) < 0.9 else 1)


def layering(U, dirs, cell, gap):
    """For each direction: number of points more than gap behind the front point of their cell (parallel rays).
    Compiled (kern.layering), the numbers of the numpy loop:
        e1, e2 = basis(u); ij = floor(U @ [e1 e2] / cell); h = U @ u; front = max h per ij; count h < front - gap."""
    return kern.layering(np.ascontiguousarray(U, np.float64), np.ascontiguousarray(dirs, np.float64), float(cell), float(gap))


def view_axis(U, sp):
    D = fib(1000); D = D[D[:, 2] >= 0]
    s = layering(U, D, 2.0 * sp, max(0.006, 3 * sp)); u = D[np.argmin(s)]
    loc = fib(4000); loc = loc[np.abs(loc @ u) > np.cos(np.radians(8))]; loc = loc * np.sign(loc @ u)[:, None]
    s2 = layering(U, loc, 1.5 * sp, max(0.005, 3 * sp))
    return loc[np.argmin(s2)]


def camera_side(U, u):
    """u or -u: the one pointing to the camera (where the across-axis point spacing is smallest)."""
    m = U.mean(0); h = (U - m) @ u; e1, e2 = basis(u); X = (U - m) @ np.c_[e1, e2]
    d = cKDTree(X).query(X, 2)[0][:, 1]; ok = d > 0
    if ok.sum() < 10: return u
    a = np.polyfit(h[ok], np.log(d[ok]), 1)[0]
    return u if a <= 0 else -u


def complete(X, view, cam=None):
    """-> (points for decompose, info dict or None if not a view or under 20 distinct points).  view: the cloud is a
    single camera view (given).  cam: the given camera (camera.given: C, look, pixel), or None when a view comes
    without a usable one.  The points returned are the distinct seen points followed by the invented ones; info
    ["n_seen"] = how many of them count as seen (revolved points do)."""
    X = np.asarray(X, float); U = geom.unique_rows(X)
    if not view or len(U) < 20: return X, None
    sp = float(np.median(cKDTree(U).query(U, 2)[0][:, 1]))
    if cam is not None:
        u = cam[0] - U.mean(0); u = u / np.linalg.norm(u)                         # the line to the given camera
    else:
        u = camera_side(U, view_axis(U, sp))                                      # no camera given: axis and side from the points
    e1, e2 = basis(u); m = U.mean(0); A = (U - m) @ np.c_[e1, e2, u]          # (a, b, h): h grows toward the camera
    ext = np.ptp(A, 0); g = max(sp, ext.max() / 120, 0.0015)
    lo = A[:, :2].min(0) - 3 * g; ij = np.floor((A[:, :2] - lo) / g).astype(int)
    shp = tuple(ij.max(0) + 4)
    front = np.full(shp, -np.inf); np.maximum.at(front, (ij[:, 0], ij[:, 1]), A[:, 2])
    occ = np.isfinite(front)
    occ2 = ndimage.binary_closing(occ, iterations=2) | occ                       # small gaps between sampled pixels
    if (occ2 & ~occ).any():                                                      # gap cells take the nearest seen depth
        _, (ii, jj) = ndimage.distance_transform_edt(~occ, return_indices=True)
        front = np.where(occ, front, front[ii, jj]); occ = occ2
    # c6: a surface of revolution?  Revolve the seen points about the axis their normals meet; keep it if the camera saw
    # almost none of the revolved points' places as empty (in front of the seen surface, or outside the outline)
    if REV_EMPTY > 0 and len(U) >= 50:
        Nu = revolve.normals(U); a, d = revolve.axis(U, Nu)
        lres, gshare, prof = revolve.quality(U, Nu, a, d, sp)
    if REV_EMPTY > 0 and len(U) >= 50 and lres <= REV_LRES and gshare >= 0.5 and prof <= REV_PROF:
        Q = revolve.revolve(U, a, d, REV_K); QA = (Q - m) @ np.c_[e1, e2, u]
        # rays are parallel here, the camera's diverge: its outline of the back is up to ~r^2/D wider (D >= REV_CAM_D)
        mg = (ext[:2].max() / 2) ** 2 / REV_CAM_D
        cells = lo + (np.argwhere(occ) + 0.5) * g
        out = cKDTree(cells).query(QA[:, :2])[0] > mg + g                              # outside the outline
        qij = np.floor((QA[:, :2] - lo) / g).astype(int)
        inside = (qij >= 0).all(1) & (qij[:, 0] < shp[0]) & (qij[:, 1] < shp[1])
        qc = np.clip(qij, 0, np.array(shp) - 1); seen = inside & occ[qc[:, 0], qc[:, 1]]
        # or in front of the seen surface.  The camera side (u) may be wrong when it was guessed from the points (no
        # camera given); a surface of revolution passes this test on the true side only, so both sides are tried, with
        # or without a camera (one point per pixel: the seen depth is both the nearest and the farthest point of its pixel)
        seen1 = np.full(shp, np.inf); np.minimum.at(seen1, (ij[:, 0], ij[:, 1]), A[:, 2])
        own = np.isfinite(seen1)
        if (~own).any():
            _, (ii, jj) = ndimage.distance_transform_edt(~own, return_indices=True); seen1 = seen1[ii, jj]
        tol = max(0.003, 1.5 * g); fz = front[qc[:, 0], qc[:, 1]]; bz = seen1[qc[:, 0], qc[:, 1]]
        e_pos = out | (seen & (QA[:, 2] > fz + tol)); e_neg = out | (seen & (QA[:, 2] < bz - tol))
        flip = e_neg.mean() < e_pos.mean(); empty = e_neg if flip else e_pos
        if empty.mean() <= REV_EMPTY:
            Q = Q[~empty]; key = np.floor(Q / sp).astype(np.int64); Q = Q[geom.unique_rows(key, return_index=True)[1]]
            Q = Q[cKDTree(U).query(Q)[0] > sp]                                       # not where a seen point is
            if len(Q) > MAX_VIRT: Q = Q[np.random.default_rng(0).choice(len(Q), MAX_VIRT, replace=False)]
            # revolved points are as good as seen ones (median 97% within 5 mm of the true surface): parts are fitted to them
            return np.concatenate([U, Q]), dict(u=u, n_seen=len(U) + len(Q), n_virtual=0, g=g, revolved=True, axis=(a, d), empty=float(empty.mean()), flip=bool(flip))
    # every seen pixel's column runs from its seen depth down to a common back plane BETA x (seen depth range) behind
    # the deepest seen point, but no deeper than K_DT x twice the pixel's distance to the outline (a rounded section)
    dh = ext[2]; B = A[:, 2].min() - BETA * dh
    dt = ndimage.distance_transform_edt(np.pad(occ, 1))[1:-1, 1:-1] * g
    bottom = np.maximum(B, front - K_DT * 2 * dt)
    hlo = B - 3 * g; nk = int(np.ceil((A[:, 2].max() + 3 * g - hlo) / g)) + 1
    hk = hlo + (np.arange(nk) + 0.5) * g
    fr = np.where(occ, front, -np.inf)[:, :, None]
    solid = (hk[None, None, :] <= fr + 0.5 * g) & (hk[None, None, :] >= bottom[:, :, None] - 0.5 * g)
    bnd = solid & ~ndimage.binary_erosion(solid, border_value=0)
    idx = np.argwhere(bnd)
    Vl = np.c_[lo + (idx[:, :2] + 0.5) * g, hk[idx[:, 2]]]
    Vl = Vl[cKDTree(A).query(Vl)[0] > 1.5 * g]                                   # not where a seen point is
    if len(Vl) > MAX_VIRT: Vl = Vl[np.random.default_rng(0).choice(len(Vl), MAX_VIRT, replace=False)]
    V = m + Vl @ np.c_[e1, e2, u].T
    return np.concatenate([U, V]), dict(u=u, depth=float(dh * (1 + BETA)), n_seen=len(U), n_virtual=len(V), g=g)
