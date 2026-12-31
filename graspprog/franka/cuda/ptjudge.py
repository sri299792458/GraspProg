"""Judging candidate poses with the GIVEN points (h4, 2026-11-21).  Poses come only from the parts; this only counts.

between(X, R, t) -> (K,) number of given points in the volume the finger pads sweep when they close
  (gripper frame: |x| < 0.04, |y| < 0.0105, 0.066 < z < 0.1122).
  X: the DISTINCT given points (unique_points; not cleaned of stray points); R (K, 3, 3), t (K, 3) poses (approach +z,
  closing x).
  Why: on a single view the parts carry a guessed back; a pose whose pads sweep much SEEN material closes on real
  material.  First 100 grasps of the shared program (dev views): good 0.26 with 0 such points, 0.35-0.41 with 1-10,
  0.54 with 10-20, 0.65 with 20-40, 0.73 with >= 40.
"""
import numpy as np
import geom
import kern
import kgpu

PAD_X, FING_Y, PALM_Z, TIP_Z = 0.040, 0.0105, 0.066, 0.1122


def unique_points(points):
    X = np.asarray(points, float).reshape(-1, 3)
    X = X[np.isfinite(X).all(1)]
    return geom.unique_rows(X) if len(X) else X


def between(X, R, t, chunk=512):
    """Compiled (kern.between_k): the numbers of between_numpy below, which is kept for checks."""
    K = len(R)
    if K == 0 or len(X) == 0: return np.zeros(K, np.int32)
    if kgpu.OK: return kgpu.between_patch(X, R, t, FING_Y, PAD_X, PALM_Z, TIP_Z, 0.003)[0]     # gpu version
    return kern.between_k(np.ascontiguousarray(X, np.float32), np.ascontiguousarray(R, np.float32), np.ascontiguousarray(t, np.float32), FING_Y, PAD_X, PALM_Z, TIP_Z)


def between_numpy(X, R, t, chunk=512):
    K = len(R); out = np.zeros(K, np.int32)
    if K == 0 or len(X) == 0: return out
    X32 = X.astype(np.float32).T
    for s0 in range(0, K, chunk):
        R_ = R[s0:s0 + chunk].astype(np.float32); t_ = t[s0:s0 + chunk].astype(np.float32)
        tl = np.einsum("ki,kij->kj", t_, R_)
        b = np.abs(R_[:, :, 1] @ X32 - tl[:, 1:2]) < FING_Y
        b &= np.abs(R_[:, :, 0] @ X32 - tl[:, 0:1]) < PAD_X
        z = R_[:, :, 2] @ X32 - tl[:, 2:3]; b &= (z > PALM_Z) & (z < TIP_Z)
        out[s0:s0 + len(R_)] = b.sum(1)
    return out
