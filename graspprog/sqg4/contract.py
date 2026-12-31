"""What a program works with: the gripper, a superquadric part, a grasp, and the superquadric maths.  FIXED.

Frame: the object frame of the point cloud the program is given, in metres.  The cloud is centred on its mean and has
an arbitrary orientation (no axis means "up").
Gripper: Franka Panda.  A grasp pose is the gripper base frame: the gripper approaches along its +z, the fingers close
along its x, they sit at x = +-0.04 when open, and the finger pads span z from 0.066 (front of the palm) to 0.1122
(fingertips).  The mesh of the open gripper that the scorer uses for collisions is in GRIPPER_MESH (vertices V, faces F).

Superquadric (rigid): a point x is inside when F(x_local) < 1, with x_local = R^T (x - t) and
    F = ((|x|/a1)^(2/e2) + (|y|/a2)^(2/e2))^(e2/e1) + (|z|/a3)^(2/e1)
size = (a1, a2, a3) are half-lengths, shape = (e1, e2) are exponents kept within 0.1 .. 1.9.
The numbers of a part are rounded to single precision before they are checked and passed on.
"""
import os
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Gripper:
    opening: float = 0.08          # distance between the open finger pads
    palm_z: float = 0.066          # front of the palm along the approach axis
    tip_z: float = 0.1122          # fingertips along the approach axis
    finger_half_y: float = 0.0105  # half finger thickness


FRANKA = Gripper()
GRIPPER_MESH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "franka_gripper.npz")


@dataclass
class Scene:
    """How the cloud was taken, as a robot knows it.  Given to both steps of a program that asks for it (since 2026-11-21):
    decompose(points, gripper, scene) and propose(primitives, gripper, seed, points, scene)."""
    view: bool = False             # True: the points are what ONE depth camera saw of the object; False: points of the whole surface
    camera: object = None          # (3,) position of that camera in the frame of the points [m]; None when not a view
    pixel_angle: float = 0.0       # angular size of one pixel of that camera (length in the image plane at distance 1); 0 = not given


@dataclass
class Primitive:
    size: np.ndarray               # (3,) half-lengths a1, a2, a3 [m]
    shape: np.ndarray              # (2,) exponents e1, e2
    R: np.ndarray                  # (3, 3) local -> object rotation
    t: np.ndarray                  # (3,) centre in the object frame [m]
    note: str = ""                 # free text for people reading the output (up to 200 characters); not passed to the grasp step

    def __post_init__(self):
        self.size = np.asarray(self.size, float); self.shape = np.clip(np.asarray(self.shape, float), 0.1, 1.9)
        self.R = np.asarray(self.R, float); self.t = np.asarray(self.t, float)


@dataclass
class Grasp:
    T: np.ndarray                  # (4, 4) gripper base pose in the object frame
    score: float = 0.0             # higher = better; grasps are judged in this order
    note: str = ""                 # free text for people reading the output (up to 200 characters); not read by the scorer


# ---------- the inside-outside function (vectorised over points) ----------
def to_local(P: Primitive, x):
    return (np.asarray(x, float) - P.t) @ P.R          # rows: R^T (x - t)


def implicit_local(P: Primitive, xl):
    u = np.abs(xl) / P.size; e1, e2 = P.shape
    return (u[..., 0] ** (2 / e2) + u[..., 1] ** (2 / e2)) ** (e2 / e1) + u[..., 2] ** (2 / e1)


def implicit(P: Primitive, x):
    """F(x): < 1 inside, 1 on the surface, > 1 outside."""
    return implicit_local(P, to_local(P, x))
