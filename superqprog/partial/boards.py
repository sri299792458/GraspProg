"""Open shelving as a stack of thin boards (e4).

In the complete meshes an open shelf (bookcase, rack, wire shelving) is thin boards on thin posts or side panels; the
space between the boards is empty.  The labellers fill the whole box (training shelves: IoU 0.29, the lowest of the
large classes after lamps and plants).  Here the boards are found in the seen points and built as thin box parts; the
rest of the object (posts, side and back panels) is left to the greedy on thin-shell labels (only within
lampshade.SHELL_R of a seen point), with the boards' space taken out of the labels.

find_boards(P) -> (parts, Zone) or ([], None):
  1. layers: points whose PCA normal (12 neighbours) is within ~25 deg of vertical, binned by height (bins of BW); a
     layer is a local peak of that histogram (window 5 bins) whose points (within 1.5 bins) are >= MIN_FRAC of all points
     and span >= SPAN of the object's width in every one of 12 horizontal directions.
     Layers closer than MIN_GAP x the height count as one.
  2. gate: at least MIN_LAYERS layers (open shelves show 4-5; chairs, tables and cabinets at most 2-3 on the training
     objects: of the 14 non-solid training objects with >= 4 layers, 13 are shelves).
  3. one box part per layer: the footprint rectangle of all seen points (minimum-area rectangle, 1-99% quantiles), at
     the layer's median height, half-thickness HT_MUL x the 75% quantile of the layer points' |height offset|, within
     [HT_MIN, HT_MAX].
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d
from primitive import Primitive

DIRS = np.array([[np.cos(a), np.sin(a)] for a in np.radians(np.arange(0, 180, 15))])
BW, MIN_FRAC, SPAN, MIN_LAYERS, MIN_GAP = 0.01, 0.03, 0.5, 4, 0.1
HT_MUL, HT_MIN, HT_MAX = 1.5, 0.006, 0.02
PAD = 0.02            # the zone of a board: its box grown by this much


def _up_points(P):
    _, idx = cKDTree(P).query(P, 12); C = P[idx] - P[idx].mean(1, keepdims=True)
    N = np.linalg.eigh(np.einsum("nki,nkj->nij", C, C))[1][:, :, 0]
    return P[np.abs(N[:, 1]) > 0.9]


def layers(P):
    """Heights of the board layers and, per layer, the up-facing points that make it."""
    P = np.asarray(P, float)
    if len(P) < 30: return []
    U = _up_points(P)
    if len(U) < 20: return []
    E = P[:, [0, 2]] @ DIRS.T; ext = np.maximum(E.max(0) - E.min(0), 1e-9)
    y0 = P[:, 1].min(); nb = int(np.ceil((P[:, 1].max() - y0) / BW)) + 1
    h = np.bincount(((U[:, 1] - y0) / BW).astype(int), minlength=nb); hm = maximum_filter1d(h, 5)
    out = []
    for i in range(nb):
        if h[i] == 0 or h[i] != hm[i]: continue
        m = np.abs(U[:, 1] - (y0 + (i + 0.5) * BW)) < 1.5 * BW
        if m.sum() < MIN_FRAC * len(P): continue
        e = U[m][:, [0, 2]] @ DIRS.T
        if ((e.max(0) - e.min(0)) / ext).min() >= SPAN: out.append(U[m])
    H = P[:, 1].max() - y0; keep = []                 # layers closer than MIN_GAP x the height are one (the stacked top faces of a box)
    for B in sorted(out, key=lambda B: np.median(B[:, 1])):
        if keep and np.median(B[:, 1]) - np.median(keep[-1][:, 1]) < MIN_GAP * H:
            if len(B) > len(keep[-1]): keep[-1] = B
        else: keep.append(B)
    return keep


def n_layers(P):
    return len(layers(P))


class Zone:
    """The space the boards stand for: each board's box grown by PAD.  zone(X) -> bool."""
    def __init__(self, U, lo, hi, ys, ts):
        self.U, self.lo, self.hi, self.ys, self.ts = U, lo - PAD, hi + PAD, np.array(ys), np.array(ts) + PAD

    def __call__(self, X):
        X = np.asarray(X, float); Q = X[:, [0, 2]] @ self.U.T
        inr = ((Q >= self.lo) & (Q <= self.hi)).all(1)
        return inr & (np.abs(X[:, 1][:, None] - self.ys[None, :]) < self.ts[None, :]).any(1)


def find_boards(P):
    P = np.asarray(P, float); L = layers(P)
    if len(L) < MIN_LAYERS: return [], None
    xz = P[:, [0, 2]]; best = None
    for a in np.radians(np.arange(0, 90, 1.0)):
        c, s = np.cos(a), np.sin(a); U = np.array([[c, s], [-s, c]]); Q = xz @ U.T
        area = np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])
        if best is None or area < best[0]: best = (area, U)
    U = best[1]; Q = xz @ U.T
    lo, hi = np.quantile(Q, 0.01, axis=0), np.quantile(Q, 0.99, axis=0)
    cq = (lo + hi) / 2; half = (hi - lo) / 2
    cxz = cq @ U                                         # rectangle centre back in (x, z)
    ux = np.array([U[0, 0], 0.0, U[0, 1]]); uz = np.array([U[1, 0], 0.0, U[1, 1]]); up = np.array([0.0, 1.0, 0.0])
    # local frame: x = first rectangle axis, y = vertical, z = x cross y (a proper rotation)
    zx = np.cross(ux, up); R = np.stack([ux, up, zx], 1)
    hz = half[1] if abs(zx @ uz) > 0.5 else half[0]
    parts, ys, ts = [], [], []
    for B in L:
        yl = float(np.median(B[:, 1])); t = float(np.clip(HT_MUL * np.quantile(np.abs(B[:, 1] - yl), 0.75), HT_MIN, HT_MAX))
        parts.append(Primitive(size=np.array([half[0], t, hz]), shape=np.array([0.1, 0.1]), R=R, t=np.array([cxz[0], yl, cxz[1]]),
                               note="e4 board of an open shelf"))
        ys.append(yl); ts.append(t)
    return parts, Zone(U, lo, hi, ys, ts)
