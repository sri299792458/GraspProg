"""Run a single prepared SuperQProg point cloud. See README.md for coordinates."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["complete", "partial"])
    parser.add_argument("cloud", type=Path, help="(N, 3) .npy array in the program input frame")
    parser.add_argument("output", type=Path, help="output parts (.npz)")
    parser.add_argument("--gpu", action="store_true", help="use CUDA for joint refinement")
    args = parser.parse_args()
    points = np.load(args.cloud, allow_pickle=False)
    if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 3 or not len(points):
        parser.error("Expected a nonempty N by 3 .npy array.")
    if not np.isfinite(points).all():
        parser.error("Coordinates must be finite.")
    if args.output.suffix != ".npz":
        parser.error("Use .npz for the output file.")
    sys.path.insert(0, str(Path(__file__).resolve().parent / args.task))
    import sqfit
    from decompose import decompose
    sqfit.USE_CUDA = args.gpu
    parts = list(decompose(points.astype(float, copy=False)))
    fields = dict(size=(3,), shape=(2,), R=(3, 3), t=(3,), taper=(2,), bend=(6,))
    values = {key: np.asarray([getattr(p, key) for p in parts], float).reshape(len(parts), *shape)
              for key, shape in fields.items()}
    np.savez(args.output, **values)
    print(f"{len(points)} points -> {len(parts)} parts in {args.output}")
