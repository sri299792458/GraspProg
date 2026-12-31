"""Score many candidate offsets for one mirror direction on a single grid."""
from numba import njit
import numpy as np


@njit(cache=True)
def _hit(x, y, z, P, starts, lo, h, shape, tol):
    # Cell width >= 2 * tol. Search every cell that intersects the query box.
    # The distance upper bound in scipy.spatial.cKDTree.query is strict.
    x0 = max(0, int(np.floor((x - tol - lo[0]) / h)))
    x1 = min(shape[0], 1 + int(np.floor((x + tol - lo[0]) / h)))
    y0 = max(0, int(np.floor((y - tol - lo[1]) / h)))
    y1 = min(shape[1], 1 + int(np.floor((y + tol - lo[1]) / h)))
    z0 = max(0, int(np.floor((z - tol - lo[2]) / h)))
    z1 = min(shape[2], 1 + int(np.floor((z + tol - lo[2]) / h)))
    if z0 >= z1:
        return False
    for i in range(x0, x1):
        for j in range(y0, y1):
            cell = (i * shape[1] + j) * shape[2]
            for r in range(starts[cell + z0], starts[cell + z1]):
                dx = x - P[r, 0]
                dy = y - P[r, 1]
                dz = z - P[r, 2]
                if dx * dx + dy * dy + dz * dz < tol * tol:
                    return True
    return False


@njit(cache=True)
def coarse_scores(C, projection, n, offsets, off, tol, grid):
    P, starts, lo, h, shape = grid
    scores = np.zeros(len(offsets))
    for k, d in enumerate(offsets):
        hits = total = 0
        for i in range(len(C)):
            s = projection[i] - d
            if abs(s) < off:
                continue
            total += 1
            x = C[i, 0] - 2.0 * s * n[0]
            z = C[i, 2] - 2.0 * s * n[2]
            hits += _hit(x, C[i, 1], z, P, starts, lo, h, shape, tol)
        if total >= 50:
            scores[k] = hits / total
    return scores
