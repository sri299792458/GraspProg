"""The open Franka gripper as three convex pieces, for the collision and clearance tests of the grasp step.

Gripper (from sqg4.contract.GRIPPER_MESH, the mesh the scorer uses): its three connected pieces in the gripper frame
(base at the origin, approach +z, fingers close along x), in the order of PIECES:
  PIECES[0]  hand      : x -0.100..0.104, y +-0.032, z -0.026..0.066
  PIECES[1]  finger -x : x -0.066..-0.040, y +-0.0105, z 0.0585..0.1122 (slanted tip)
  PIECES[2]  finger +x : the mirror image
Each piece is a dict: "eq" (m, 4) the planes of a simplified convex hull, a point x is inside when n.x + d <= 0 for
every row (n, d); "lo", "hi" the corners of its bounding box; "V" its mesh vertices.  The simplified hull keeps the 26
axis / edge / corner directions and every hull face normal more than 10 degrees from all kept ones, each plane moved
out to touch the hull, so it contains the true hull (and is slightly larger).

Used by: sample.candidates (part-surface points inside a piece grown by a pad = the pose hits), observe.clearance
(distance of the given points to each piece), pview._probes (probe points inside each piece).
"""
import numpy as np
from itertools import product
from scipy.spatial import ConvexHull
from sqg4.contract import GRIPPER_MESH


def _pieces():
    d = np.load(GRIPPER_MESH); V, F = d["V"], d["F"]
    # connected components of the mesh
    lab = np.arange(len(V))
    def find(i):
        while lab[i] != i:
            lab[i] = lab[lab[i]]; i = lab[i]
        return i
    for a, b, c in F:
        for u, v in ((a, b), (b, c)):
            ru, rv = find(u), find(v)
            if ru != rv: lab[ru] = rv
    roots = np.array([find(i) for i in range(len(V))])
    out = []
    for r in np.unique(roots):
        W = V[roots == r]; N = ConvexHull(W).equations[:, :3]
        # fewer planes: the 26 box/edge/corner directions, plus hull normals more than 10 deg from all kept ones;
        # each plane is moved out to touch the hull, so the result contains the hull (at most ~2.5 mm larger)
        D = [np.array(d, float) / np.linalg.norm(d) for d in product((-1, 0, 1), repeat=3) if any(d)]
        for n in N:
            if np.degrees(np.arccos(np.clip(np.array(D) @ n, -1, 1))).min() > 10: D.append(n)
        D = np.array(D); eq = np.concatenate([D, -(W @ D.T).max(0)[:, None]], 1)      # inside when n.x + d <= 0
        out.append(dict(eq=eq, lo=W.min(0), hi=W.max(0), V=W))
    out.sort(key=lambda p: p["lo"][0])                                  # by smallest x: the hand (it reaches x = -0.10), the -x finger, the +x finger
    return out


PIECES = _pieces()
