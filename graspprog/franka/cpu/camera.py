"""The camera of a single view (c5; changed by the coordinator 2026-11-21).

Until 2026-11-21 this module FOUND the camera from fingerprints of the benchmark's renderer: the points of a view lay
exactly on its 256 x 256 pixel grid, and the camera's distance followed from how many points repeated after the
resampling with replacement.  A real depth camera gives neither; a real robot simply knows where its camera is.  The
camera is now an input (sqg4.contract.Scene: view, camera, pixel_angle) and the search is gone.  What is left: the
image of the points seen from the given camera (image), the points without far strays (core), and given().
"""
import numpy as np
from scipy.spatial import cKDTree
import geom

def unique_points(points):
    return geom.unique_rows(np.asarray(points, float))


def basis(d):
    """two unit vectors across d.  In plain floats with the same operations as the numpy original
    (a = np.eye(3)[argmin |d|]; e1 = np.cross(d, a); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)): same numbers."""
    d0, d1, d2 = float(d[0]), float(d[1]), float(d[2]); ad = (abs(d0), abs(d1), abs(d2))
    k = 0 if ad[0] <= ad[1] and ad[0] <= ad[2] else (1 if ad[1] <= ad[2] else 2)
    return geom.basis3(d0, d1, d2, k)


def image(P, C, look, pixel):
    """image-plane coordinates in pixels (of angular size `pixel`) and depth along the axis, for a camera at C looking at `look`"""
    a = look - C; a = a / np.linalg.norm(a); e1, e2 = basis(a)
    D = P - C; z = D @ a
    return np.stack([D @ e1 / z, D @ e2 / z], 1) / pixel, z, (a, e1, e2)


def core(points):
    """the points without far strays: within 4 x the median distance from the median point (table views carry points
    metres away)"""
    P = unique_points(points); m = np.median(P, 0); r = np.linalg.norm(P - m, axis=1)
    return P[r <= 4 * np.median(r) + 1e-9]


def given(X, scene):
    """The camera of a single view, as it is GIVEN (sqg4.contract.Scene) -> (C, look, pixel) or None.
    C: the camera's position in the points' frame.  look: the point the image plane is set up around (the median of the
    points without far strays); the true optical axis is not needed, only angles seen from C.  pixel: the angular size
    of one pixel (image-plane length at distance 1); when it is not given, the median angular spacing of the points seen
    from C is taken (the spacing of neighbouring pixels in a dense view)."""
    if scene is None or not scene.view or scene.camera is None: return None
    C = np.asarray(scene.camera, float).reshape(3); P = core(X)
    if len(P) < 3 or not np.isfinite(C).all(): return None
    look = np.median(P, 0)
    if np.linalg.norm(look - C) < 1e-6: return None
    pixel = float(scene.pixel_angle) if scene.pixel_angle else 0.0
    if not pixel > 0:
        I, _, _ = image(P, C, look, 1.0); pixel = float(np.median(cKDTree(I).query(I, 2)[0][:, 1]))
    return (C, look, pixel) if pixel > 0 else None
