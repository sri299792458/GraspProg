"""Grasp step (h6): what the given POINTS say about a candidate pose.  The points only judge poses the parts produced.

seen(points, scene) -> dict(view, X, cam): the points cleaned exactly as decompose cleans them (clean.clean; for a
    view with a usable given camera also tablestrip.strip) and the camera as camera.given makes it from the scene, so
    the grasp step sees the same seen points and camera as decompose.  view is False when the cloud is not a view, when
    no usable camera is given, or when under 20 distinct points are left.
Depth(X, C, look, pixel): the camera's depth image of the seen points on a grid of cells about one point spacing wide
    (in pixels of angular size `pixel`, at least one pixel); state(Q) per 3D point: -1 known empty (in front of the
    measured depth by more than tol, outside the silhouette, i.e. more than 2 cells from every cell with a point, or
    behind the camera), 0 on the measured surface (within tol of the depth range of its cell and the 8 cells round it),
    1 hidden behind it (also a silhouette cell with no depth nearby).  By table lookup (fast enough for every probe of
    every candidate), with cells scaled to the view's point spacing (a sparse view leaves pixels unseen; a fixed
    2-pixel silhouette margin would then call the object's own interior 'empty').
gripper_state(R, t, D) -> (K, 3) share of finger probe points hidden / empty, share of hand-front probes hidden
    (grasp.hidden_term uses the first and the third).
"""
import numpy as np
import geom
from scipy import ndimage
from scipy.spatial import cKDTree
import camera, clean, tablestrip, collide
import kgpu
import kern

MAX_TAN = 1.809954751131222   # image points are kept when each of their two image coordinates, as the tangent of the angle
                              # off the camera -> look-point line, is below this: about 61 degrees.  A tuned constant
                              # (a guard against a wrong camera), independent of any image size.  Its value is
                              # 400 / 221 = 400 pixels of the camera of the round's training renderer (focal length
                              # 221 pixels, pixel_angle 1 / 221 = 0.004524886877828055), for which MAX_TAN / pixel_angle
                              # is exactly 400.0, the bound used when the program was scored


def seen(points, scene):
    """The seen points and the camera of a view, as decompose has them (scene: the given view flag and camera)."""
    view = bool(scene is not None and scene.view)
    X = np.asarray(points, float); X = X[clean.clean(X, view)]
    cam = camera.given(X, scene) if view else None
    if cam is None or len(geom.unique_rows(X)) < 20: return dict(view=False, X=X, cam=None)
    drop = tablestrip.strip(X, cam)
    return dict(view=True, X=X[~drop], cam=cam)


class Depth:
    def __init__(self, X, C, look, pixel, tol=0.004):
        P = camera.core(X); self.C = np.asarray(C, float); self.tol = tol; self.pixel = float(pixel)
        I, z, self.frame = camera.image(P, self.C, look, self.pixel)
        max_px = MAX_TAN / self.pixel                               # the bound on the viewing direction, in pixels of this camera
        ok = (z > 0.01) & (np.abs(I) < max_px).all(1)               # a wrong camera can put a point millions of pixels out
        if ok.sum() < 3: ok = np.ones(len(z), bool); I = np.clip(np.nan_to_num(I), -max_px, max_px)
        I, z = I[ok], z[ok]
        nn = cKDTree(I).query(I, 2)[0][:, 1]
        self.cell = max(1.0, float(np.median(nn)))                       # pixels per cell
        g = np.floor(I / self.cell).astype(np.int64); self.lo = g.min(0) - 3; g -= self.lo
        sh = g.max(0) + 4
        zmin = np.full(sh, np.inf); zmax = np.full(sh, -np.inf)
        np.minimum.at(zmin, (g[:, 0], g[:, 1]), z); np.maximum.at(zmax, (g[:, 0], g[:, 1]), z)
        occ = np.isfinite(zmin)
        fp = np.ones((3, 3), bool)
        self.zmin = ndimage.minimum_filter(zmin, footprint=fp, mode="constant", cval=np.inf)
        self.zmax = ndimage.maximum_filter(zmax, footprint=fp, mode="constant", cval=-np.inf)
        disc = np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2) <= 4
        self.sil = ndimage.binary_dilation(occ, structure=disc)
        self.shape = sh

    def state(self, Q):
        a, e1, e2 = self.frame; D = np.asarray(Q, float) - self.C; z = D @ a
        zz = np.maximum(z, 1e-6)
        g = np.floor(np.stack([D @ e1 / zz, D @ e2 / zz], -1) / self.pixel / self.cell).astype(np.int64) - self.lo
        ins = (g >= 0).all(-1) & (g < self.shape).all(-1) & (z > 0)
        gi, gj = np.where(ins, g[..., 0], 0), np.where(ins, g[..., 1], 0)
        sil = ins & self.sil[gi, gj]; zmin = np.where(ins, self.zmin[gi, gj], np.inf); zmax = np.where(ins, self.zmax[gi, gj], -np.inf)
        out = np.ones(z.shape, np.int8)
        near = np.isfinite(zmin)
        out[near & (z >= zmin - self.tol) & (z <= zmax + self.tol)] = 0
        out[near & (z < zmin - self.tol)] = -1
        out[~sil] = -1
        return out


def _probes(fs=0.005, hs=0.01):
    """grid points inside each gripper piece (collide.PIECES: 0 hand, 1 / 2 fingers): fingers on an fs grid, the
    hand's front slab (z >= 2 cm) on an hs grid"""
    F, H = [], []
    for k, p in enumerate(collide.PIECES):
        lo, hi = p["lo"], p["hi"]
        if k == 0: g = [np.arange(lo[0] + hs / 2, hi[0], hs), np.arange(lo[1] + 0.004, hi[1], 0.008 * hs / 0.01), np.arange(max(lo[2], 0.02) + 0.004, hi[2], 0.008 * hs / 0.01)]
        else: g = [np.arange(lo[i] + fs / 2, hi[i], fs) for i in range(3)]
        X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        X = X[(X @ p["eq"][:, :3].T + p["eq"][:, 3] <= 0).all(1)]
        (H if k == 0 else F).append(X)
    return np.concatenate(F), np.concatenate(H)


FPROBE, HPROBE = _probes(0.01, 0.02)      # lab (dev views): 5 mm / 1 cm grids score the same, 4x slower


def gripper_state(R, t, D, chunk=512, FPROBE=FPROBE, HPROBE=HPROBE):
    """gpu version: on the GPU when one is visible (kgpu.gripper_state); else compiled (kern.gripper_state_k, the numbers
    of gripper_state_numpy below, which is kept for checks)."""
    if len(R) == 0: return np.zeros((0, 3))
    if kgpu.OK:
        return kgpu.gripper_state(R, t, D.C, D.frame, D.pixel, D.cell, D.lo, D.zmin, D.zmax, D.sil, D.tol, FPROBE, HPROBE)
    a, e1, e2 = D.frame; f = lambda x: np.ascontiguousarray(x, np.float64)
    return kern.gripper_state_k(f(R), f(t), f(FPROBE), f(HPROBE), f(D.C), f(a), f(e1), f(e2), float(D.pixel), float(D.cell), int(D.lo[0]), int(D.lo[1]),
                                f(D.zmin), f(D.zmax), np.ascontiguousarray(D.sil, np.bool_), float(D.tol))


def gripper_state_numpy(R, t, D, chunk=512, FPROBE=FPROBE, HPROBE=HPROBE):
    """-> (K, 3): share of finger probes hidden, share of finger probes known empty, share of hand-front probes hidden"""
    K = len(R); out = np.zeros((K, 3))
    for s0 in range(0, K, chunk):
        Rk, tk = R[s0:s0 + chunk], t[s0:s0 + chunk]
        sf = D.state(np.einsum("kij,nj->kni", Rk, FPROBE) + tk[:, None])
        sh = D.state(np.einsum("kij,nj->kni", Rk, HPROBE) + tk[:, None])
        out[s0:s0 + chunk] = np.c_[(sf == 1).mean(1), (sf == -1).mean(1), (sh == 1).mean(1)]
    return out
