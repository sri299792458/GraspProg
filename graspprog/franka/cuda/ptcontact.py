"""Contact patches on the GIVEN points (h5, 2026-11-21).  Poses come only from the parts; this only counts.

patch(X, R, t) -> (K, 2) per pad side the number of given points within 3 mm of that side's extreme contact
  (gripper frame: points in the pad slab |x| < 0.04, |y| < 0.0105, 0.066 < z < 0.1122; on each side the points within
  3 mm of the outermost one in x).  The point version of rank.py's cnt (a1), which counts PART surface points.
  X: the DISTINCT given points (ptjudge.unique_points; not cleaned of stray points).  Why: contact patch size is the
  best single predictor of label success even on the true mesh (round 2: a5 ROC 0.72, a2); on a complete cloud the
  given points ARE the true surface.  Pool lab, dev 400: complete clouds AUC +0.013 +- 0.002 (prank of the min of the
  two sides, weight 1.5).  grasp.py uses the SUM of the two sides (a view often shows only one side, so the min is
  often 0): views +0.007 +- 0.002 on top of h4 + h6's terms; weight W_PATCH for a view, W_PATCH_C for a complete cloud.
"""
import numpy as np
import kern
import kgpu

PAD_X, FING_Y, PALM_Z, TIP_Z, BAND = 0.040, 0.0105, 0.066, 0.1122, 0.003


def patch(X, R, t, chunk=256):
    """Compiled (kern.patch_k): the numbers of patch_numpy below, which is kept for checks."""
    K = len(R)
    if K == 0 or len(X) == 0: return np.zeros((K, 2), np.int32)
    if kgpu.OK: return kgpu.between_patch(X, R, t, FING_Y, PAD_X, PALM_Z, TIP_Z, BAND)[1]     # gpu version
    return kern.patch_k(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(R, np.float32), np.ascontiguousarray(t, np.float32), FING_Y, PAD_X, PALM_Z, TIP_Z, BAND)


def patch_numpy(X, R, t, chunk=256):
    K = len(R); out = np.zeros((K, 2), np.int32)
    if K == 0 or len(X) == 0: return out
    X32 = X.astype(np.float32).T; BIG = np.float32(9.0)
    for s0 in range(0, K, chunk):
        R_ = R[s0:s0 + chunk].astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32)
        tl = np.einsum("ki,kij->kj", t_, R_)
        x = R_[:, :, 0] @ X32 - tl[:, 0:1]
        b = (np.abs(R_[:, :, 1] @ X32 - tl[:, 1:2]) < FING_Y) & (np.abs(x) < PAD_X)
        z = R_[:, :, 2] @ X32 - tl[:, 2:3]; b &= (z > PALM_Z) & (z < TIP_Z)
        xmin = np.where(b, x, BIG).min(1, keepdims=True); xmax = np.where(b, x, -BIG).max(1, keepdims=True)
        lo = (b & (x < xmin + BAND)).sum(1); hi = (b & (x > xmax - BAND)).sum(1)
        out[s0:s0 + len(R_)] = np.c_[lo, hi]
    return out
