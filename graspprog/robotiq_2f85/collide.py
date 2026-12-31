"""The open gripper as convex pieces, for the collision and clearance tests of the grasp step.

The pieces are made in hand.py (the hand switch): for the Franka from sqg4.contract.GRIPPER_MESH, its three connected
pieces in the order hand, finger -x, finger +x; for the lab hand from labhand_data.py, the hand body and the four links of
each finger.  Each piece is a dict: "eq" (m, 4) the planes of a simplified convex hull, a point x is inside when
n.x + d <= 0 for every row (n, d) (hullplanes.piece); "lo", "hi" the corners of its bounding box; "V" its vertices (Franka
only); "tag" "hand" or "finger"; "box" the box that preselects points for the plane test.

Used by: sample.candidates (part-surface points inside a piece grown by a pad = the pose hits), observe.clearance
(distance of the given points to each piece), pview._probes (probe points inside each piece).
"""
import hand

PIECES = hand.PIECES
