"""Every measurement of the gripper that the program uses, in one place.  All other files read the hand from here.
(labhand port, 2026-11-22, agent p1.)

THE SWITCH: HAND below, "franka" or "lab".  With "franka" the program gives exactly the output of outputs/cleanup/franka.
It is a line in this file because the sandbox passes no environment variables and only the program's folder.

Grasp frame (both hands): the pose of a grasp is this frame; approach along +z, the fingers close along x.
  franka : the Franka Panda gripper base frame (sqg4.contract); its collision shape is the mesh sqg4.contract.GRIPPER_MESH.
  lab    : Robotiq 2F-85 with UMI fingertips; origin = origin of robotiq_base_link, (x, y, z) = (y, z, x) of
           robotiq_base_link (scripts/labhand_model.py).  The wrist camera and its mount are not part of the hand.
           Its pieces and its closing are in geometry.npz (written by labhand/build_hand_data.py from the lab's robot
           model).

Names (lengths in metres, grasp frame; "faces" = the touching faces of the two fingers, open hand):
  PAD_X          the faces are at x = +-PAD_X
  FING_Y         half width of the faces in y
  PAD_Z0, TIP_Z  the faces span z from PAD_Z0 to TIP_Z (TIP_Z = the fingertips)
  FING_OUT       outer x of the finger (sample.py: the band of material the pose is centred on reaches |x| < FING_OUT)
  RANK_FING      rank.py's finger box for the finger-clearance feature: (x0, x1, half y, z0, z1)
  OPEN           widest opening (distance between the faces); also the normaliser of rank.py's width term
  MAX_W          widest object taken (an anchor's chord must be below it)
  Z_TARGET       the hand is pushed in until the nearest material between the faces is at this z (open hand frame)
  Z2, HID_Z      the same for the second, shallower pass on large objects (grasp.second_depth) and a view's tail
  BAND_Z0        sample.candidates centres the pose on the material with z > BAND_Z0
  CENTRE_Z       the grasp centre: this far along the approach from the base (rank.py c_dist, grasp.hidden_term)
  NEAR           rank.py's region "near the gripper" for the seen term: |x| < NEAR[0], |y| < NEAR[1], NEAR[2] < z < NEAR[3]
  CENTRE_ITERS, CENTRE_TOL  sample.candidates' centring passes and early stop (None = none); Franka 3 / None
  HAND_FRONT_Z0  pview.py's hand probes fill the hand pieces at z >= HAND_FRONT_Z0 (the front of the hand)
  PIECES         the open gripper as convex pieces: dict(eq, lo, hi, V, tag, box); tag "hand" or "finger"; box = (lo, hi)
                 of the box that preselects the points tested against the piece's planes (grown by the margin)
  ADVANCE        None (the fingers slide along x: franka), or the closing of a linkage hand (lab): see dz() and
                 closed_pieces().  Depths that are per candidate then get + dz(gap) (the fingertips advance as they close).
The Franka numbers are those of the original files, written exactly as they were (sample.py, rank.py, ptjudge.py,
ptcontact.py, grasp.py, pview.py, collide.py).
"""
from pathlib import Path
import numpy as np
import hullplanes

HAND = "lab"            # "franka" or "lab"


def _mesh_pieces(V, F):
    """collide.py's rule: the connected pieces of a mesh, each as a simplified convex hull (hullplanes.piece), sorted by
    smallest x (for the Franka: the hand, which reaches x = -0.10, the -x finger, the +x finger)"""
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
    out = [hullplanes.piece(V[roots == r]) for r in np.unique(roots)]
    out.sort(key=lambda p: p["lo"][0])
    return out


if HAND == "franka":
    from sqg4.contract import GRIPPER_MESH
    PAD_X, FING_Y, PAD_Z0, TIP_Z = 0.040, 0.0105, 0.066, 0.1122
    FING_OUT, FING_Z0 = 0.066, 0.0585
    HAND_X, HAND_Y, HAND_Z0, HAND_Z1 = 0.104, 0.032, -0.026, 0.066     # hand box: |x| < 0.104, |y| < 0.032, z -0.026 .. 0.066
    RANK_FING = (0.040, 0.0664, 0.0105, 0.0585, 0.1122)                # rank.py's finger box (0.4 mm wider in x than sample.py's)
    OPEN, MAX_W = 0.08, 0.078
    Z_TARGET, Z2, HID_Z = 0.082, 0.092, 0.102
    BAND_Z0 = PAD_Z0 - 0.03
    CENTRE_Z = 0.09
    NEAR = (0.08, 0.03, 0.03, 0.13)
    HAND_FRONT_Z0 = 0.02
    CENTRE_ITERS, CENTRE_TOL = 3, None      # sample.candidates: centring passes (a Franka-tuned number), no early stop
    _d = np.load(GRIPPER_MESH); PIECES = _mesh_pieces(_d["V"], _d["F"])
    for _p, _tag, _box in zip(PIECES, ("hand", "finger", "finger"),
                              (((-HAND_X, -HAND_Y, HAND_Z0), (HAND_X, HAND_Y, HAND_Z1)),
                               ((-FING_OUT, -FING_Y, FING_Z0), (-PAD_X, FING_Y, TIP_Z)),
                               ((PAD_X, -FING_Y, FING_Z0), (FING_OUT, FING_Y, TIP_Z)))):
        _p["tag"] = _tag; _p["box"] = _box
    ADVANCE = None

elif HAND == "lab":
    _D = np.load(Path(__file__).with_name("geometry.npz"), allow_pickle=False)
    PAD_X, FING_Y, PAD_Z0, TIP_Z = 0.042, 0.0077, 0.122, 0.1966        # brief's table: faces at x +-0.042 (0.0419 at their
                                                                         # base, 0.0435 at the tip), y +-0.0077, z 0.122 .. 0.1966
    FING_OUT = 0.0664                                                   # outer x of the fingertip link (inner_finger_shape_0)
    RANK_FING = (PAD_X, FING_OUT, FING_Y, PAD_Z0, TIP_Z)                # the fingertip link (the links below it are only collision pieces)
    OPEN, MAX_W = 0.084, 0.082
    # Depths keep the Franka program's distance to the fingertips (brief, decision 3), measured to the tips as they are
    # when the hand has closed on the object: the value here + dz(gap) per candidate.
    Z_TARGET = 0.1666                                                   # THE named depth: 3.0 cm before the open tips (Franka: 0.082)
    Z2 = TIP_Z - (0.1122 - 0.092)                                       # 2.02 cm before the tips
    HID_Z = TIP_Z - (0.1122 - 0.102)                                    # 1.02 cm before the tips
    BAND_Z0 = TIP_Z - (0.1122 - (0.066 - 0.03))                         # 7.62 cm before the tips
    CENTRE_Z = TIP_Z - (0.1122 - 0.09)                                  # 2.22 cm before the tips
    NEAR = (OPEN, 0.03, TIP_Z - (0.1122 - 0.03), TIP_Z + (0.13 - 0.1122))   # x: the opening (Franka 0.08 = its opening); y kept
    HAND_FRONT_Z0 = 0.0898 - (0.066 - 0.02)                            # the front 4.6 cm of the hand body (top at z 0.0898)
    # sample.candidates centres a pose until it has finished (coordinator, 2026-11-22): 3 passes left 13% of GranolaBars'
    # short-end candidates > 2 mm too deep; the Franka's palm (1.6 cm below its target) removes such poses, the lab hand's
    # 4.4 cm of open space below the target does not.  Up to 10 passes, stopping when no pose moves by more than 0.1 mm.
    CENTRE_ITERS, CENTRE_TOL = 10, 0.0001

    def _piece(E, tag):
        lo, hi = E[-2, :3].copy(), E[-1, :3].copy()
        return dict(eq=E[:-2], lo=lo, hi=hi, V=None, tag=tag, box=(tuple(lo), tuple(hi)))
    N_STEPS = len(_D["theta"]); LINKS = 4
    PIECES = [_piece(_D["hand"], "hand")] + [_piece(_D[f"{s}{j}_0"], "finger") for s in ("left", "right") for j in range(LINKS)]

    # closing (65 steps of the driver angle, from data/labhand/hand.npz): free gap between the fingertips (gap_min), the
    # fingertips' z (tip_z), the x of the touching faces (face_half; labhand/build_hand_data.py)
    _gap, _tip, FACE_HALF = _D["gap_min"], _D["tip_z"], _D["face_half"]
    ADVANCE = dict(gap=_gap, dz=_tip - _tip[0], face_half=FACE_HALF)

    def _closed():
        """per finger link (left 0..3, right 0..3): planes at every closing step (N_STEPS, m, 4), padded by repeating the
        first plane, and the box round the link over all steps"""
        out = []
        for s in ("left", "right"):
            for j in range(LINKS):
                Es = [_D[f"{s}{j}_{k}"] for k in range(N_STEPS)]; m = max(len(E) - 2 for E in Es)
                EQ = np.stack([np.concatenate([E[:-2], np.repeat(E[:1], m - (len(E) - 2), 0)]) for E in Es])
                lo = np.min([E[-2, :3] for E in Es], 0); hi = np.max([E[-1, :3] for E in Es], 0)
                out.append(dict(EQ=EQ, lo=lo, hi=hi))
        return out
    CLOSED = _closed()
else:
    raise ValueError(f"hand.HAND must be 'franka' or 'lab', not {HAND!r}")

HAND_IDX = [i for i, p in enumerate(PIECES) if p["tag"] == "hand"]
FINGER_IDX = [i for i, p in enumerate(PIECES) if p["tag"] == "finger"]


def dz(gap):
    """How far the fingertips have advanced along z when the hand has closed to a free gap `gap` (array) between the
    fingertips: hand.npz's gap_min -> tip_z, linear between its 65 steps; 0 for a gap at or above the open gap."""
    a = ADVANCE
    return np.interp(gap, a["gap"][::-1], a["dz"][::-1])


def closed_step(half):
    """Closing step at which the touching faces stop when they close on material reaching |x| = half: the last step whose
    faces are still at x >= half (the fingers stop at or just before the material).  half (array) -> int array."""
    f = ADVANCE["face_half"]                                           # decreasing with the step
    return np.clip(np.searchsorted(-f, -np.asarray(half), side="right") - 1, 0, len(f) - 1)
