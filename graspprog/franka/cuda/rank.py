"""Ranking of candidate grasps (a4).  Sees only the parts' surface points (S, N), the poses, and for a view the
per-part weights of grasp.part_weights.

score = 3 antipodality - 1.5 width/8cm + 1.5 min(finger clearance, 2cm)/2cm + 0.75 ylen/10cm - 0.25 x_major
        - 0.25 c_dist
        + 0.3 log(1 + number of other candidates within 2 cm and 30 deg)
        + 0.15 log(1 + number of other candidates within 2 cm at any rotation)
        + 0.75 prank(cnt) + 0.5 prank(zext)       (a1; prank = within-object percentile rank, ties shared)
        + 1.0 prank(seen)                          (only when part weights are given: a view with at least 2 parts)
        (+ W_AMIN anti_min, weight 0 now)
  antipodality : mean |n . x| of the part surface points at the two extreme contacts between the fingers
  width        : x-extent of the material between the finger pads (narrower succeeds more often)
  finger clear.: distance from the finger boxes to the nearest surface point (room = fewer real collisions, more successes)
  ylen         : extent along y (across the fingers) of the part surface between the fingers' x-planes and between palm
                 and fingertips in z, with no limit in y (long contact line)
  x_major      : |closing axis . the part surface's longest principal axis|
  c_dist       : distance of the grasp centre (9 cm along the approach from the base) from the centroid of the parts'
                 surface, over the surface's rms radius
  density      : candidates are collision-free poses, so many neighbours = room around the grasp (robust to pose error)
  cnt, zext    : contact patch size: part-surface points in the 3 mm slab at each extreme contact (min of the two sides),
                 and the patch's extent along the approach (min of the two); within-object ROC for 'good' 0.70 / 0.71,
                 the strongest single features measured (board 1117-102115-382); dev +0.0088 +- 0.0013
  seen         : mean part weight of the part-surface points near the gripper (c3; a view's parts are listed
                 seen-first, so a high value = mostly seen material near the gripper)
  anti_min     : min over the two contacts instead of the mean (a5)
Weights (a4): first set by hand from within-object success rates (board 1117-091858-088), then a coordinate search of
the weights directly on AUC (train half of a 399-object dev pool) moved antipodality 1 -> 3, ylen 1 -> 0.75,
x_major 0.5 -> 0, added c_dist 0.25 (dev +0.007 +- 0.001, measured without the patch terms).  Logistic-regression
weights did worse on AUC than hand-set ones.  c3 retuned them for position-only coverage (width 1 -> 1.5, clearance
1 -> 1.5, x_major 0 -> 0.25, cnt 0.5 -> 0.75, + the any-rotation neighbour term).
spread(): greedy; a grasp within r_pos and r_ang (gripper symmetry counted) of a better one is moved behind all others.
grasp.py calls it with 2 mm and 2 deg (the grader's repeat test), so it only moves near-repeats back; the defaults
1 cm / 15 deg are those of an earlier round.
"""
import numpy as np
from scipy.spatial import cKDTree
import kern
import kgpu
from scipy.stats import rankdata                 # imported here, not in _prank: a first import inside a call costs ~1.5 s CPU per object

HX, HY, HZ0, PZ, FX0, FX1, FY, FZ0, TZ = 0.104, 0.0316, -0.026, 0.066, 0.040, 0.0664, 0.0105, 0.0585, 0.1122
FLIP = np.diag([-1.0, -1.0, 1.0])
NAMES = ("fing_d", "width", "ylen", "anti", "x_major", "cnt", "zext", "anti_min", "c_dist")


def features(S, N, R, t, chunk=256, w=None):
    """-> (K, 9) array, columns NAMES.  S, N (n, 3) part surface points and outward normals; R (K, 3, 3), t (K, 3).
    The per-pose loop is compiled (kern.features_raw) and gives the numpy loop's numbers (features_numpy, kept for checks)."""
    cen = S.mean(0); rad = np.sqrt(((S - cen) ** 2).sum(1).mean()) + 1e-9; _, evec = np.linalg.eigh(np.cov((S - cen).T)); major = evec[:, 2]
    K = len(R); out = np.zeros((K, len(NAMES) + (w is not None)))
    if K == 0: return out
    S32, N32 = np.ascontiguousarray(S, np.float32), np.ascontiguousarray(N, np.float32)
    w32 = np.zeros(1, np.float32) if w is None else np.ascontiguousarray(w, np.float32)
    BIG = np.float32(9.0)
    fing, xmin, xmax, ymin, ymax, slo, shi, clo, chi, zext, sw, cw = (kgpu.features_raw if kgpu.OK else kern.features_raw)(
        S32, N32, np.ascontiguousarray(R, np.float32), np.ascontiguousarray(t, np.float32), w is not None, w32, FX0, FX1, FY, FZ0, TZ, PZ, float(BIG))
    a_lo = slo / np.maximum(clo, 1); a_hi = shi / np.maximum(chi, 1)
    has = clo > 0
    cnt = np.minimum(clo, chi)
    if w is not None: out[:, -1] = sw / np.maximum(cw, 1)
    out[:, :len(NAMES)] = np.c_[fing, np.where(has, xmax - xmin, 0.08), np.clip(np.where(has, ymax - ymin, 0), 0, 0.2),
                               np.where(has, (a_lo + a_hi) / 2, 0), np.abs(R[:, :, 0] @ major),
                               np.where(has, cnt, 0), np.where(has, np.clip(zext, 0, 0.05), 0),
                               np.where(has, np.minimum(a_lo, a_hi), 0),
                               np.linalg.norm(t + 0.09 * R[:, :, 2] - cen, axis=1) / rad]
    return out


def features_numpy(S, N, R, t, chunk=256, w=None):
    """-> (K, 9) array, columns NAMES.  S, N (n, 3) part surface points and outward normals; R (K, 3, 3), t (K, 3)."""
    cen = S.mean(0); rad = np.sqrt(((S - cen) ** 2).sum(1).mean()) + 1e-9; _, evec = np.linalg.eigh(np.cov((S - cen).T)); major = evec[:, 2]
    S32, N32 = S.astype(np.float32), N.astype(np.float32); K = len(R); out = np.zeros((K, len(NAMES) + (w is not None)))
    w32 = None if w is None else np.asarray(w, np.float32)
    BIG = np.float32(9.0)
    for s0 in range(0, K, chunk):
        Rk = R[s0:s0 + chunk].astype(np.float32); tk = t[s0:s0 + chunk].astype(np.float32)
        L = np.matmul(S32[None], Rk) - np.einsum("kj,kji->ki", tk, Rk)[:, None]          # (k, n, 3) gripper frame
        ax, ay, z = np.abs(L[..., 0]), np.abs(L[..., 1]), L[..., 2]
        fing = np.sqrt(np.maximum(np.maximum(FX0 - ax, ax - FX1), 0) ** 2 + np.maximum(ay - FY, 0) ** 2
                       + np.maximum(np.maximum(FZ0 - z, z - TZ), 0) ** 2).min(1)
        btw = (ax < FX0) & (z > PZ) & (z < TZ); slab = btw & (ay < FY)
        x = L[..., 0]
        xmin = np.where(slab, x, BIG).min(1); xmax = np.where(slab, x, -BIG).max(1)
        ymin = np.where(btw, L[..., 1], BIG).min(1); ymax = np.where(btw, L[..., 1], -BIG).max(1)
        anx = np.abs(np.matmul(N32[None], Rk[:, :, 0:1])[..., 0])                          # |n . x| per point
        lo = slab & (x < xmin[:, None] + 0.003); hi = slab & (x > xmax[:, None] - 0.003)
        a_lo = (anx * lo).sum(1) / np.maximum(lo.sum(1), 1); a_hi = (anx * hi).sum(1) / np.maximum(hi.sum(1), 1)
        has = slab.any(1)
        cnt = np.minimum(lo.sum(1), hi.sum(1))                                              # contact patch size (points)
        zext = np.minimum(np.where(lo, z, -BIG).max(1) - np.where(lo, z, BIG).min(1), np.where(hi, z, -BIG).max(1) - np.where(hi, z, BIG).min(1))
        if w32 is not None:      # c3: mean part weight (seen-first order) of the surface near the gripper
            near = (ax < 0.08) & (ay < 0.03) & (z > 0.03) & (z < 0.13)
            out[s0:s0 + chunk, -1] = (near * w32).sum(1) / np.maximum(near.sum(1), 1)
        out[s0:s0 + chunk, :len(NAMES)] = np.c_[fing, np.where(has, xmax - xmin, 0.08), np.clip(np.where(has, ymax - ymin, 0), 0, 0.2),
                                   np.where(has, (a_lo + a_hi) / 2, 0), np.abs(R[s0:s0 + chunk, :, 0] @ major),
                                   np.where(has, cnt, 0), np.where(has, np.clip(zext, 0, 0.05), 0),
                                   np.where(has, np.minimum(a_lo, a_hi), 0),
                                   np.linalg.norm(t[s0:s0 + chunk] + 0.09 * R[s0:s0 + chunk, :, 2] - cen, axis=1) / rad]
    return out


W_DENS = 0.3
W_ANTI, W_YLEN, W_MAJOR, W_CDIST, W_AMIN = 3.0, 0.75, 0.25, 0.25, 0.0
W_CNT, W_ZEXT = 0.75, 0.5         # contact patch terms (a1), as within-object percentile ranks (c3: cnt 0.5 -> 0.75)
W_SEEN = 1.0                      # c3: parts listed seen-first (views): grasps near early parts (seen material) first
W_WIDTH, W_CLEAR, W_PDENS = 1.5, 1.5, 0.15   # c3: weights retuned for position-only coverage (width 1 -> 1.5, clearance 1 -> 1.5,
                                             # x_major 0 -> 0.25, + 0.15 log(1 + candidates within 2 cm at any rotation))


def _prank(v):
    return (rankdata(v) - 1) / max(len(v) - 1, 1)                                        # ties share a rank


def density(R, t, r_pos=0.02, r_ang=30.0):
    """Number of other candidates within r_pos and r_ang (gripper symmetry counted): many free neighbours = a robust grasp."""
    return densities(R, t, r_pos, (r_ang,))[0]


def densities(R, t, r_pos, angles):
    """density() for several angles from one pair search (the same numbers)."""
    K = len(t); pr = cKDTree(t).query_pairs(r_pos, output_type="ndarray")
    if not len(pr): return [np.zeros(K) for _ in angles]
    c = kern.rot_c(np.ascontiguousarray(R, np.float64), pr)
    return [kern.count_pairs(K, pr, c >= 1 + 2 * np.cos(np.radians(a))) for a in angles]


def score(Fe, R=None, t=None):
    s = (W_ANTI * Fe[:, 3] + W_AMIN * Fe[:, 7] - W_WIDTH * Fe[:, 1] / 0.08 + W_CLEAR * np.minimum(Fe[:, 0], 0.02) / 0.02 + W_YLEN * Fe[:, 2] / 0.1
         - W_MAJOR * Fe[:, 4] - W_CDIST * Fe[:, 8])
    if R is not None and W_DENS and W_PDENS:
        d30, d180 = densities(R, t, 0.02, (30.0, 180.0))
        s = s + W_DENS * np.log1p(d30); s = s + W_PDENS * np.log1p(d180)
    else:
        if R is not None and W_DENS: s = s + W_DENS * np.log1p(density(R, t))
        if R is not None and W_PDENS: s = s + W_PDENS * np.log1p(density(R, t, 0.02, 180.0))
    if Fe.shape[1] > 5 and (W_CNT or W_ZEXT): s = s + W_CNT * _prank(Fe[:, 5]) + W_ZEXT * _prank(Fe[:, 6])
    if Fe.shape[1] > len(NAMES) and W_SEEN: s = s + W_SEEN * _prank(Fe[:, len(NAMES)])
    return s


def spread(R, t, score, n_out=2000, r_pos=0.01, r_ang=15.0):
    """Indices, best first, at most n_out: greedy non-maximum suppression (a5's vectorised version).  Take the
    best-scored candidate, skip every later one within r_pos metres and r_ang degrees of a taken one (the gripper's
    180-degree turn about its approach axis counted as the same grasp); when the candidates run out before n_out are
    taken, the skipped ones follow in score order."""
    K = len(t); s = np.asarray(score, float)
    if K == 0: return np.zeros(0, np.int64)
    srt = np.argsort(-s, kind="stable")
    pr = cKDTree(t).query_pairs(r_pos, output_type="ndarray")
    if len(pr): keep = kern.rot_c(np.ascontiguousarray(R, np.float64), pr) >= 1 + 2 * np.cos(np.radians(r_ang))
    else: pr = np.zeros((0, 2), np.int64); keep = np.zeros(0, bool)
    return kern.spread_loop(K, pr.astype(np.int64), keep, srt.astype(np.int64), int(n_out))
