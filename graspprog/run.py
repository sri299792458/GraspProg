"""Predict grasp poses from one segmented object cloud in metres."""
import argparse
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sqg4.contract import FRANKA, Primitive, Scene

HERE = Path(__file__).resolve().parent
HARD_PARTS = 16


def _tidy_and_check(parts, points):
    """what the sandbox did between the two steps: single precision, then the checks (harness.check_primitives)"""
    k = len(parts)
    S = np.array([p.size for p in parts], float).reshape(k, 3).astype(np.float32).astype(float)
    E = np.array([p.shape for p in parts], float).reshape(k, 2).astype(np.float32).astype(float)
    R = np.array([p.R for p in parts], float).reshape(k, 3, 3).astype(np.float32).astype(float)
    t = np.array([p.t for p in parts], float).reshape(k, 3).astype(np.float32).astype(float)
    if k > HARD_PARTS: return None, f"{k} parts (limit {HARD_PARTS})"
    if k == 0: return (S, E, R, t), ""
    lo, hi = points.min(0), points.max(0); diag = float(np.linalg.norm(hi - lo))
    if not (np.isfinite(S).all() and np.isfinite(E).all() and np.isfinite(R).all() and np.isfinite(t).all()): return None, "non-finite part"
    if (S < 1e-6).any(): return None, "a size below one micrometre"
    if np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max() > 1e-4 or (np.linalg.det(R) < 0).any(): return None, "R is not a rotation"
    if (S > diag).any() or (t < lo - 0.25 * diag).any() or (t > hi + 0.25 * diag).any(): return None, "part larger than the object or far outside it"
    return (S, E, R, t), ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path, help="N x 3 .npy array of XYZ positions in metres")
    parser.add_argument("output", type=Path, help="output .npz file")
    parser.add_argument("--gripper", choices=["franka", "2f85"], default="franka")
    parser.add_argument("--backend", choices=["cpu", "cuda", "reference"], default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="single-view camera position, in the same frame as the points")
    parser.add_argument("--pixel-angle", type=float, default=0.0, help="pixel width at unit depth")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("Expected a .npz output path")
    xyz = np.load(args.cloud, allow_pickle=False)
    if not isinstance(xyz, np.ndarray) or xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        parser.error("Expected a nonempty N x 3 .npy array")
    xyz = np.asarray(xyz, dtype=float)
    if not np.isfinite(xyz).all():
        parser.error("Point coordinates must be finite")
    if not np.isfinite(args.pixel_angle) or args.pixel_angle < 0 or (args.pixel_angle and args.camera is None):
        parser.error("A nonnegative pixel angle requires a camera position")
    if args.camera is not None and not np.isfinite(args.camera).all():
        parser.error("Camera coordinates must be finite")

    origin = xyz.mean(axis=0)
    points = xyz - origin
    camera = None if args.camera is None else np.array(args.camera) - origin
    scene = Scene(view=camera is not None, camera=camera, pixel_angle=args.pixel_angle)
    lab = args.gripper == "2f85"
    source = HERE / "robotiq_2f85" if lab else HERE / "franka" / args.backend
    sys.path.insert(0, str(source))
    import decompose
    import grasp

    kwargs = {}
    if lab and args.backend != "reference":
        import hand
        if args.backend == "cpu":
            from robotiq_2f85._program_cpu import CpuKernels
            kwargs["kernels"] = CpuKernels(hand)
        else:
            from robotiq_2f85._program_cuda import CudaKernels
            kwargs["kernels"] = CudaKernels(hand, "cuda:0")
    if not lab and args.backend == "cuda":
        import kgpu
        if not kgpu.OK:
            parser.error("The CUDA backend requires a CUDA-enabled PyTorch installation and an available GPU")

    # The lab implementation reads its geometry from hand.py. Both versions
    # accept the same legacy gripper argument and pass parts at single precision.
    fitted = list(decompose.decompose(points, FRANKA, scene))
    values, error = _tidy_and_check(fitted, points)
    if error:
        raise ValueError(error)
    parts = [Primitive(*args_) for args_ in zip(*values)]
    proposals = list(grasp.propose(parts, FRANKA, args.seed, points, scene, **kwargs))[:2000] if parts else []
    poses = np.asarray([g.T for g in proposals], float).reshape(-1, 4, 4)
    poses[:, :3, 3] += origin
    scores = np.asarray([g.score for g in proposals], float)
    size, shape, rotation, center = values
    np.savez(args.output, poses=poses, scores=scores, size=size, shape=shape,
             R=rotation, t=center + origin)
    print(f"{len(points)} points -> {len(parts)} parts -> {len(poses)} grasps in {args.output}")


if __name__ == "__main__":
    main()
