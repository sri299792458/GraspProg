"""A convex piece of a gripper as a few planes (moved out of collide.py unchanged, so that the lab hand's data are built
with the same rule; labhand/build_hand_data.py).

piece(W) -> dict(eq, lo, hi, V): W the vertices of one piece.  "eq" (m, 4) the planes of a simplified convex hull, a point
x is inside when n.x + d <= 0 for every row (n, d); "lo", "hi" the corners of the bounding box; "V" the vertices.  The
simplified hull keeps the 26 axis / edge / corner directions and every hull face normal more than 10 degrees from all
kept ones, each plane moved out to touch the hull, so it contains the true hull (and is slightly larger, at most ~2.5 mm).
Since the six axis planes are kept, the simplified hull lies inside the bounding box (lo, hi).
"""
import numpy as np
from itertools import product
from scipy.spatial import ConvexHull


def piece(W):
    N = ConvexHull(W).equations[:, :3]
    D = [np.array(d, float) / np.linalg.norm(d) for d in product((-1, 0, 1), repeat=3) if any(d)]
    for n in N:
        if np.degrees(np.arccos(np.clip(np.array(D) @ n, -1, 1))).min() > 10: D.append(n)
    D = np.array(D); eq = np.concatenate([D, -(W @ D.T).max(0)[:, None]], 1)      # inside when n.x + d <= 0
    return dict(eq=eq, lo=W.min(0), hi=W.max(0), V=W)
