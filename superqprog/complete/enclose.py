"""(n3) Enclosure score: how much of the space around a voxel the given points close off (used by shell.py).

Why: many objects are thin walls around an empty middle (a lamp shade, a fluted lamp base, a pot).  The true labels
(and the labeller) put only the wall inside, so the fit drew a ring of plates or shards around nothing; the network
draws one solid body, which reads as the object.  Here the space that the walls enclose is found and added to the
labels, so the fit makes solids.

How (voxel grid, geometry only): the given points as voxels of an n^3 grid over [LO, HI]^3, grown by `dil` voxels;
from every free voxel, rays along every primitive integer direction with components in -m..m (solid-angle weighted,
as the reference program's visibility.score_grid); score = the share of the rays stopped by a point voxel.  A free
voxel is enclosed when its score >= THR.  Ray reach by doubling (blocked(): reach_1 = occ shifted by d,
reach_2k = reach_k | reach_k shifted by k d), copied from swarm13/reference/partial_program/visibility.py.
"""
import numpy as np
from math import gcd
from scipy import ndimage

LO, HI = -0.6, 0.6


def directions(m=2):
    D = []
    r = range(-m, m + 1)
    for a in r:
        for b in r:
            for c in r:
                if (a, b, c) != (0, 0, 0) and gcd(gcd(abs(a), abs(b)), abs(c)) == 1: D.append((a, b, c))
    D = np.array(D)
    u = D / np.linalg.norm(D, axis=1, keepdims=True)
    rng = np.random.default_rng(0); S = rng.normal(size=(20000, 3)); S /= np.linalg.norm(S, axis=1, keepdims=True)
    w = np.bincount(np.argmax(S @ u.T, 1), minlength=len(D)).astype(float); w /= w.sum()
    return D, u, w


def shift(A, s):
    """out[v] = A[v + s], False beyond the grid."""
    out = np.zeros_like(A)
    src, dst = [], []
    for k, n in zip(s, A.shape):
        if k >= 0: src.append(slice(k, n)); dst.append(slice(0, n - k))
        else: src.append(slice(0, n + k)); dst.append(slice(-k, n))
    if all(sl.start is None or sl.stop is None or sl.stop > sl.start for sl in src):
        out[tuple(dst)] = A[tuple(src)]
    return out


def blocked(occ, d):
    """For every voxel v: is any occ[v + k d], k >= 1, set?"""
    R = shift(occ, d); k = 1; n = max(occ.shape)
    while k * max(abs(np.asarray(d))) < n:
        R = R | shift(R, tuple(k * np.asarray(d))); k *= 2
    return R


def score(points, n=64, dil=1, m=2):
    """-> (score, occ, origin, h): share of rays stopped from each voxel centre; occ = point voxels (grown)."""
    h = (HI - LO) / n; o = LO + 0.5 * h
    i = np.clip(np.floor((np.asarray(points, float) - LO) / h).astype(int), 0, n - 1)
    occ = np.zeros((n, n, n), bool); occ[i[:, 0], i[:, 1], i[:, 2]] = True
    if dil: occ = ndimage.binary_dilation(occ, iterations=dil)
    D, _, w = directions(m)
    sc = np.zeros((n, n, n), np.float32)
    for d, wi in zip(D, w): sc += wi * blocked(occ, tuple(d))
    return sc, occ, np.full(3, o), h
