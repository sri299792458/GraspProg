# GraspProg

**Old Ideas, New Authors: Agent-Tuned Grasp Programs Rival Learned Models**

Srinivas Kantha Reddy, Avinash Siravuru, Karthik Desingh

[Interactive project page](https://rpm-lab-umn.github.io/graspprog/) · [Paper (PDF)](https://rpm-lab-umn.github.io/graspprog/paper.pdf) · [Robot videos](https://rpm-lab-umn.github.io/graspprog/#robot) · arXiv coming soon

Given a point cloud of an object, where could a robot put its fingers?
GraspProg fits simple shapes to the points, samples grasps on those shapes and
uses the observed points to rank the candidates. SuperQProg tackles a related
task, reconstructing an object with a small set of shapes.

Both programs use geometric rules written and tuned by coding agents. Inference
requires no model weights. This repository contains the programs, gripper geometry
and synthetic examples. The scripts stop at predicting poses or fitting shapes.

## Try a grasp

The CPU path was tested on Linux x86-64 with Python 3.10. From the repository root, run

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python examples/make_cloud.py
python graspprog/run.py outputs/whole_m.npy outputs/grasps.npz
```

The example samples 4,096 points on an ellipsoid. It also generates a single view
by retaining points that face a camera. These inputs illustrate the file formats.
The first run can take tens of seconds while Numba compiles and caches numerical routines.

```python
import numpy as np

with np.load("outputs/grasps.npz") as result:
    print(len(result["poses"]), "proposals")
    if len(result["poses"]):
        print(result["poses"][0])
        print(result["scores"][0])
```

For a single view and the lab gripper, provide the camera position in the same
frame as the points. The synthetic example uses the position below.

```sh
python graspprog/run.py outputs/view_m.npy outputs/lab.npz \
  --gripper 2f85 --camera 0.22 0.18 0.55
```

### Inputs and outputs

- The input is a finite N × 3 NumPy array of XYZ coordinates for **one segmented object in metres**.
  The script centers the cloud internally and returns all poses and part centers in the original frame.
  Supply `--camera X Y Z` for one view. If known, pass the width of one pixel at unit depth as `--pixel-angle`.
- `poses` contains up to 2,000 transforms of shape 4 × 4, best first. Each maps the grasp frame
  into the input cloud frame. The hand approaches along local +Z and the fingers close along X.
  `scores` are relative ranking scores. An empty list is possible.
- The fitted shapes are in `size` (half-lengths), `shape` (exponents), `R` (rotation)
  and `t` (center). The runner preserves the original single-precision handoff between fitting and grasping.
- Proposals still need scene collision checking, reachability tests and motion planning.
  The 2F-85 example uses the lab's extended fingertips. The grasp frame and dimensions are in
  [hand.py](graspprog/robotiq_2f85/hand.py).

### Read the code

| Implementation | Shape fitting | Grasp generation |
| --- | --- | --- |
| Franka, optimized CPU (default) | [decompose.py](graspprog/franka/cpu/decompose.py) | [grasp.py](graspprog/franka/cpu/grasp.py) |
| Franka, CUDA | [decompose.py](graspprog/franka/cuda/decompose.py) | [grasp.py](graspprog/franka/cuda/grasp.py) |
| Franka, reference | [decompose.py](graspprog/franka/reference/decompose.py) | [grasp.py](graspprog/franka/reference/grasp.py) |
| Robotiq 2F-85 with UMI fingertips | [decompose.py](graspprog/robotiq_2f85/decompose.py) | [grasp.py](graspprog/robotiq_2f85/grasp.py) |

Use `--backend reference` for the readable NumPy implementation, `--backend cpu` for
compiled CPU loops or `--backend cuda` with a CUDA-enabled build of PyTorch.
The GPU paths can produce different individual grasps. The robot study used
the [accelerated 2F-85 implementation](graspprog/robotiq_2f85/_program_cuda.py).

## Try shape decomposition

SuperQProg uses **normalized** coordinates. Its fitting procedure has a different
objective from the fitting step inside GraspProg. See the [shape program guide](superqprog/README.md)
for coordinate conventions, optional CUDA acceleration and timing checks.

```sh
python superqprog/run.py complete outputs/whole_unit.npy outputs/whole_parts.npz
python superqprog/run.py partial outputs/view_unit.npy outputs/view_parts.npz
```

The complete-cloud routine assumes the surface is sampled densely enough to
distinguish inside from outside. Large gaps in the samples can lead to an empty fit.

## Check the examples

`python examples/check.py` runs both grippers and both shape programs in a temporary directory.
It checks the transforms, scores and fitted parts, and compares the CPU and reference
grasp outputs at single precision on the synthetic whole object. Add `--cuda` to exercise
the CUDA grasp paths too. These are software checks on synthetic inputs, separate from
the benchmark evaluations and robot trials.

## Geometry

The Franka collision mesh in [franka_gripper.npz](graspprog/sqg4/franka_gripper.npz)
stores the open gripper vertices and faces derived from the
[GraspGen gripper model](https://github.com/NVlabs/GraspGen/blob/2dd8852e1be60f5f9d277fafcc621835cdf59110/config/grippers/franka_panda.py).
See the [upstream license](notices/GraspGen-LICENSE) and [asset notices](notices/GraspGen-LICENSE_ASSETS.md).
The [lab geometry](graspprog/robotiq_2f85/geometry.npz) contains simplified collision planes,
bounds and the closing geometry of the lab hand at 65 steps.
