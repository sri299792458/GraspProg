# SuperQProg

A point cloud goes in. A list of superquadrics comes out. The source for each task starts at
[complete/decompose.py](complete/decompose.py) or [partial/decompose.py](partial/decompose.py).
Both programs define `decompose(points)`. Run the tasks in separate processes because
the two programs use the same module names for different routines.

## Run on one object

The runtime is this folder, including both subdirectories.
Tested on x86-64 Linux with Python 3.10.20, NumPy 1.26.4, SciPy 1.15.3, Numba 0.68.1 and llvmlite 0.50.0.
From this folder run one of the following commands.

```sh
python run.py complete whole.npy whole_parts.npz
python run.py partial view.npy view_parts.npz
```

Use a floating point array of XYZ coordinates for one object, with vertical axis Y.
The experiments used 4,096 points. The program assumes its input is already prepared.

- For **complete**, use the ShapeNet object frame. The box around the object is centered on
  the origin and the object spans about one unit. The experiments used the supplied points unchanged.
- For **partial**, center the observed points by subtracting their mean and scale them so the
  largest absolute coordinate is 0.5. The program estimates the missing side of an object from a view.
  Results stay in this normalized frame.

Each output array has one row per part, in the original program order. `size` holds half-lengths,
`shape` the two exponents, `R` the local-to-input rotation, `t` the center, `taper` two taper coefficients,
and `bend` the three curvature and angle pairs. [primitive.py](primitive.py) gives the geometry and units.

Use the default CPU path to reproduce the fits. Numba compiles numerical loops on first use and caches them
on disk. Allow extra time on the first object. For a sequence of clouds, load the module once per process.

```python
# Run in this directory with the task directory first on the import path.
import sys
sys.path.insert(0, "complete")
import numpy as np
from decompose import decompose

parts = decompose(np.load("whole.npy").astype(float))
```

Append `--gpu` to either command for optional CUDA acceleration on a compatible NVIDIA GPU.
It offloads joint fitting. Single-part and fixed-background fits stay on the CPU.
The GPU sums terms in a different order. Small numerical changes can alter later discrete decisions,
including the parts that get merged. Use the CPU version for comparisons with the recorded outputs.

## What changed

The starting points were the final complete-cloud program `c490399` and the final single-view
program `6a00daa`. We ported the earlier compiled box search, point queries, surface scoring and fitting
loops. The complete-cloud fit preserves the original grouping of sums by part, the rules for the taper of
long parts and the contribution of neighboring parts held still. For single views, a spatial grid speeds up
the mirror-plane search. The same sampled points, candidate planes, thresholds and tie-breaking rules apply.

## Measurements on training objects

Mean wall time per object on a shared Linux machine after warm-up. Each task used 400 training inputs.
Every part and all six numeric fields matched the original program exactly on both runs of the accelerated CPU code.

| Input | Original CPU | Optimized CPU | Speedup | Matching outputs |
| --- | ---: | ---: | ---: | ---: |
| Complete | 7.03 s | 3.95 s | 1.78× | 400/400 |
| Single view | 5.58 s | 2.05 s | 2.72× | 400/400 |

A separate check used one object at a time and two training objects per category. IoU measures
the volume shared by the reconstruction and the object divided by the volume of their union.

| Input | Objects | CPU | RTX A6000 | Mean CPU IoU | Mean GPU IoU | Part counts changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete | 26 | 3.58 s | 2.42 s | 0.85190 | 0.85705 | 2 |
| Single view | 24 | 1.98 s | 1.29 s | 0.58976 | 0.58979 | 0 |

On one cabinet the CPU returned one part and CUDA returned three, changing IoU from 0.729 to 0.849.
The largest absolute change in single-view IoU was 0.00061. These small samples check implementation
differences. They do not establish a quality advantage for either backend. The paper's scores still
come from the original programs.

A first CPU run with empty compiler caches, including Python startup and one decomposition, took
about 32 seconds for a complete cloud and 40 seconds for a single view. Timings depend on hardware
and load. Each of those checks used a separate copy of this folder without the research workspace.
