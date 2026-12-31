"""Parts cut back to their own points (n2).

A part can reach far past the object: the refine's samples stop about 0.03 beyond the labels' inside, and a thin end
there costs almost no volume, so nothing pulls it back (a truck body as a wedge, sofa runners and rifle barrels
sticking out, needles).  Here every part's own points are the given points within NEAR of its mesh surface (as the grader draws it) or inside it
(the radial distance is unreliable for thin plates);
along each local axis, an end that lies more than OVER beyond the farthest own point is cut back to MARGIN past it
(centre moved, half-length shortened).  Along the taper axis (local z) the taper is recomputed so the cross-sections
that are kept do not change; the x and y ends of a tapered part, and bent parts, are left alone.
"""
import numpy as np
from primitive import Primitive, undeform, to_local, implicit
from scipy.spatial import cKDTree
import measures

NEAR, OVER, MARGIN, MIN_PTS = 0.025, 0.03, 0.01, 10


def radial(P, x):
    """Signed radial distance of points x to part P (negative inside), r0 (1 - F^(-e1/2)) on the un-deformed point."""
    xl = to_local(P, x)
    if np.any(P.taper != 0) or np.any(np.abs(P.bend[0::2]) >= 1e-3): xl = undeform(P, xl)
    u = np.maximum(np.abs(xl), 1e-9) / P.size; e1, e2 = P.shape
    F = (u[:, 0] ** (2 / e2) + u[:, 1] ** (2 / e2)) ** (e2 / e1) + u[:, 2] ** (2 / e1)
    return np.linalg.norm(xl, axis=1) * (1 - np.maximum(F, 1e-12) ** (-e1 / 2))


def trim_parts(points, prims):
    X = np.asarray(points, float); out = []
    for p in prims:
        if np.any(np.abs(p.bend[0::2]) >= 1e-3): out.append(p); continue
        V, _ = measures.part_mesh(p.size, p.shape, p.R, p.t, taper=p.taper, bend=p.bend)
        own = X[(cKDTree(V).query(X, distance_upper_bound=NEAR)[0] < NEAR) | (implicit(p, X) < 1.0)]
        if len(own) < MIN_PTS: out.append(p); continue
        L = (own - p.t) @ p.R                               # local coordinates of the own points (tapered frame: x, y scaled)
        a = p.size.copy(); c = np.zeros(3); k = p.taper.copy(); cut = False
        for j in range(3):
            if j < 2 and abs(k[j]) > 0.02:                       # tapered x or y: the wide end shrunk to the points, the narrow end kept
                W, N = a[j] * (1 + abs(k[j])), a[j] * (1 - abs(k[j]))
                lo, hi = max(L[:, j].min() - MARGIN, -W), min(L[:, j].max() + MARGIN, W)
                if -W >= lo - (OVER - MARGIN) and W <= hi + (OVER - MARGIN): continue
                W2 = max((hi - lo) / 2, N, 0.2 * W); c[j] = (lo + hi) / 2         # the whole part moved along j to the points' middle
                a[j] = (W2 + N) / 2; k[j] = np.sign(k[j]) * (W2 - N) / (W2 + N); cut = True
                continue
            lo, hi = L[:, j].min() - MARGIN, L[:, j].max() + MARGIN
            ext = a[j] * (1 + (abs(k[j]) if j < 2 else 0.0)) if j < 2 else a[j]
            nlo, nhi = (-ext if -ext >= lo - (OVER - MARGIN) else lo), (ext if ext <= hi + (OVER - MARGIN) else hi)
            if nlo == -ext and nhi == ext: continue
            if nhi - nlo < 0.2 * 2 * ext: continue                  # would remove most of it: leave to the prune
            cut = True
            if j < 2: c[j] = (nlo + nhi) / 2; a[j] = (nhi - nlo) / 2 / (1 + abs(k[j]))
            else:
                cz = (nlo + nhi) / 2; a3n = (nhi - nlo) / 2; f = 1 + k * cz / a[2]
                a[0] *= f[0]; a[1] *= f[1]; k = k * (a3n / a[2]) / f; a[2] = a3n; c[2] = cz
        if not cut: out.append(p); continue
        out.append(Primitive(size=a, shape=p.shape, R=p.R, t=p.t + p.R @ c, taper=np.clip(k, -1, 1), bend=p.bend, note=(p.note + " +n2 trimmed")[:200]))
    return out
