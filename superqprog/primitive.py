"""What a program works with: a superquadric part, which may be tapered and bent, and its maths.  FIXED.

Coordinates are in the input cloud frame. See README.md for the two input conventions.

Plain superquadric: a point x is inside when F(x_local) < 1, with x_local = R^T (x - t) and
    F = ((|x|/a1)^(2/e2) + (|y|/a2)^(2/e2))^(e2/e1) + (|z|/a3)^(2/e1)
size = (a1, a2, a3) are half-lengths, shape = (e1, e2) are exponents kept within 0.1 .. 1.9.

Two deformations can be applied to the plain shape, in the part's local frame, in this order (`deform` below):
  1. Tapering along the local z axis, taper = (kx, ky), each kept within -1 .. 1:
         x <- x * (1 + kx * z / a3),   y <- y * (1 + ky * z / a3)
     (kx = -1 shrinks the +z end to a line; 0 is no tapering.)
  2. Bending, bend = (kb_z, alpha_z, kb_x, alpha_x, kb_y, alpha_y): three circular bends, applied about the local y axis
     first, then x, then z.  For the bend "about z" the part's z axis is curved into a circular arc of curvature kb_z
     (radius 1 / kb_z), towards the direction that makes the angle alpha_z with the x axis in the x-y plane; the bends
     "about x" and "about y" do the same with the axes rotated cyclically ((u, v, w) = (y, z, x) and (z, x, y)).
     kb >= 0; a bend with kb below 0.001 is not applied.  kb is kept below a bound that depends on the part's sizes (a
     part cannot be bent tighter than its own thickness, nor into a closed loop): see `max_bend`.  alpha is an angle.
taper and bend default to zero, which gives the plain superquadric.  Values outside the ranges are clipped by the tools.
A point is inside the deformed part when the plain F of its un-deformed position (`undeform`) is below 1.
The numbers of a part are rounded to single precision before they are checked and scored.
The project scorer evaluates these formulas separately with its own numerical safeguards.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Primitive:
    size: np.ndarray               # (3,) half-lengths a1, a2, a3
    shape: np.ndarray              # (2,) exponents e1, e2
    R: np.ndarray                  # (3, 3) local -> object rotation
    t: np.ndarray                  # (3,) centre
    note: str = ""                 # free text for people reading the output (up to 200 characters); not scored
    taper: np.ndarray = None       # (2,) kx, ky; None = no tapering
    bend: np.ndarray = None        # (6,) kb_z, alpha_z, kb_x, alpha_x, kb_y, alpha_y; None = no bending

    def __post_init__(self):
        self.size = np.asarray(self.size, float); self.shape = np.clip(np.asarray(self.shape, float), 0.1, 1.9)
        self.R = np.asarray(self.R, float); self.t = np.asarray(self.t, float)
        self.taper = np.zeros(2) if self.taper is None else np.clip(np.asarray(self.taper, float).reshape(2), -1.0, 1.0)
        self.bend = np.zeros(6) if self.bend is None else np.asarray(self.bend, float).reshape(6)


def max_bend(size, taper):
    """The largest curvatures (kb_z, kb_x, kb_y) allowed for a part of these half-lengths and tapering.  As in the trained
    network: with effective half-lengths s = (a1 (1 + |kx|), a2 (1 + |ky|), a3), the bending radius about an axis must be at
    least the larger of the two other effective half-lengths (thickness) and at least s_axis / pi (no closed loop)."""
    a = np.asarray(size, float); k = np.asarray(taper, float); s = np.array([a[0] * (1 + abs(k[0])), a[1] * (1 + abs(k[1])), a[2]])
    thick = np.array([max(s[1], s[2]), max(s[0], s[2]), max(s[0], s[1])]); rmin = np.maximum(thick, s / np.pi)
    return 1.0 / rmin[[2, 0, 1]]


_AX = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (2, 0, 1)}


def _bend(X, kb, al, axis):
    """One circular bend of local points X (n, 3): forward."""
    if abs(kb) < 1e-3: return X
    iu, iv, iw = _AX[axis]; u, v, w = X[:, iu], X[:, iv], X[:, iw]
    r = np.sqrt(u * u + v * v) * np.cos(al - np.arctan2(v, u)); gamma = w * kb; rho = 1.0 / kb - r; Rr = 1.0 / kb - rho * np.cos(gamma)
    out = np.empty_like(X); out[:, iu] = u + (Rr - r) * np.cos(al); out[:, iv] = v + (Rr - r) * np.sin(al); out[:, iw] = rho * np.sin(gamma); return out


def _unbend(X, kb, al, axis):
    """One circular bend: inverse."""
    if abs(kb) < 1e-3: return X
    iu, iv, iw = _AX[axis]; u, v, w = X[:, iu], X[:, iv], X[:, iw]; inv = 1.0 / kb
    Rv = np.sqrt(u * u + v * v) * np.cos(al - np.arctan2(v, u)); gamma = np.arctan2(w, inv - Rv); r = inv - np.sqrt(w * w + (inv - Rv) ** 2)
    out = np.empty_like(X); out[:, iu] = u - (Rv - r) * np.cos(al); out[:, iv] = v - (Rv - r) * np.sin(al); out[:, iw] = inv * gamma; return out


def deform(P: Primitive, xl):
    """Local points of the plain superquadric -> the same points on the tapered and bent part (still in the local frame)."""
    X = np.array(xl, float).reshape(-1, 3); zn = X[:, 2] / P.size[2]
    X[:, 0] = X[:, 0] * (1 + P.taper[0] * zn); X[:, 1] = X[:, 1] * (1 + P.taper[1] * zn); b = P.bend
    return _bend(_bend(_bend(X, b[4], b[5], "y"), b[2], b[3], "x"), b[0], b[1], "z")


def undeform(P: Primitive, xl):
    """The inverse of `deform`: local points of the deformed part -> their positions in the plain superquadric."""
    b = P.bend; X = _unbend(_unbend(_unbend(np.array(xl, float).reshape(-1, 3), b[0], b[1], "z"), b[2], b[3], "x"), b[4], b[5], "y")
    zn = X[:, 2] / P.size[2]; fx = 1 + P.taper[0] * zn; fy = 1 + P.taper[1] * zn
    fx = np.where(np.abs(fx) < 1e-6, 1e-6, fx); fy = np.where(np.abs(fy) < 1e-6, 1e-6, fy)
    X = X.copy(); X[:, 0] = X[:, 0] / fx; X[:, 1] = X[:, 1] / fy; return X


# ---------- the inside-outside function (vectorised over points) ----------
def to_local(P: Primitive, x):
    return (np.asarray(x, float) - P.t) @ P.R          # rows: R^T (x - t)


def implicit_local(P: Primitive, xl):
    u = np.abs(xl) / P.size; e1, e2 = P.shape
    return (u[..., 0] ** (2 / e2) + u[..., 1] ** (2 / e2)) ** (e2 / e1) + u[..., 2] ** (2 / e1)


def implicit(P: Primitive, x):
    """F(x): < 1 inside, 1 on the surface, > 1 outside (tapering and bending included)."""
    xl = to_local(P, x); shp = np.shape(xl)
    if np.any(P.taper != 0) or np.any(np.abs(P.bend[0::2]) >= 1e-3): xl = undeform(P, xl).reshape(shp)
    return implicit_local(P, xl)
