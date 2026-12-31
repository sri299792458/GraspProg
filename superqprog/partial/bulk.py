"""(m3) Bodies seen from one side: fill the space under the seen top that the camera could not have seen through.

What it fixes: upholstered armchairs, tub chairs, ottomans, cabinets, sofas whose lower body the camera saw from one
or two sides only.  The ray labeller (visibility.labeller) lets the rays from their unseen interior escape through the
unseen sides, so the labels are a thin shell under the seen faces and the parts come out as plates and floating
shards around an empty middle (training examples 82902_50, 81964_47, 83746_50, 81807_29: at 25-45% of the height the
given points lie on one side face only, while the true body fills the whole footprint behind it).
The column fill (columns.py: everything under the seen top, down to the base's underside) is what such a body looks
like, but it is wrong under the seats and tops of things on legs.

Rule, per voxel (geometry only): a voxel is added to the labels when
  * it is in the column fill (footprint seen from above, convex; between columns.underside and the seen top), and
  * the camera could not have seen through it: of the horizontal rays from it toward the WELL-SEEN azimuths (those
    that many points' outward normals face: >= a quarter of the most-faced azimuth's share; visibility.seen_escape), fewer
    than ESC_MAX escape.  Rays are stopped by panel points (bar points -- legs, rails -- do not stop them) and by the
    virtual walls behind the unseen sides.  Space between legs that the camera looked through stays empty; space
    hidden behind a seen skirt, side or back panel is filled.
Not used for objects that columns.solid_like already fills, nor for lamp-shaped ones (lampshade.shade_like).

Label IoU against the true labels, the 1,588 training objects that are neither solid_like nor lamp-shaped (cloud
seed 0; swarm12/work/m3.runs/seen2.py, an7.py), summed over even / odd apartments, objects up / down by > 0.05:
  SEEN_RATIO 0.25, ESC_MAX 0.3 (used): +25.7 / +22.5, 288 up, 20 down (chairs +0.032, tables +0.013, pillows +0.036)
  SEEN_RATIO 0.5,  ESC_MAX 0.3:        +27.3 / +22.5, 382 up, 69 down (first merge attempts: plates filled behind the
                                       tilted backs of dining chairs, whose rear azimuth counted as not well seen)
  SEEN_RATIO 0.35 / 0.15, ESC_MAX 0.3: +27.5 / +23.6 (44 down); +21.6 / +20.3 (9 down).  ESC_MAX 0.4: more down.
Fans lose (-0.025 on 10 objects).
"""
import numpy as np
from scipy import ndimage
import columns, visibility

ESC_MAX = 0.3
SEEN_RATIO = 0.25
CONVEX_BARS = 0.15          # at or above this share of bar points the footprint is the closed seen one, not its convex hull


class Fill:
    def __init__(self, P, lin, bars, n=64):
        P = np.asarray(P, float)
        C0 = columns.Columns(P)
        convex = float((lin >= bars).mean()) < CONVEX_BARS              # objects made largely of bars (fans' blades, frames): the
        self.C = columns.Columns(P, convex=convex); self.C.floor = columns.underside(P, C0)   # convex footprint fills between them
        sc, o, h, occ = visibility.score_grid(P, n=n)
        look = lambda X: ndimage.map_coordinates(sc, ((np.asarray(X, float) - o) / h).T, order=1, mode="constant", cval=0.0)
        N = visibility.pca_normals(P)
        N = np.where((look(P + 2 * h * N) > look(P - 2 * h * N))[:, None], -N, N)   # as visibility.labeller orients them
        stop = visibility.voxels(P[lin < bars], n, o, h) | visibility.wall_mask(P, N, n, ratio=0.05)
        self.es, self.o, self.h = visibility.seen_escape(stop, N, SEEN_RATIO), o, h

    def escape(self, X):
        return ndimage.map_coordinates(self.es, ((np.asarray(X, float) - self.o) / self.h).T, order=1, mode="constant", cval=1.0)

    def __call__(self, X):
        X = np.asarray(X, float); out = self.C(X)
        if out.any(): out[out] = self.escape(X[out]) < ESC_MAX
        return out


class Union:
    """label OR fill, with the .grid the fit needs."""
    def __init__(self, label, fill):
        self.label, self.fill = label, fill
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (ins | fill(g).reshape(ins.shape), o, h)

    def __call__(self, X):
        return self.label(X) | self.fill(X)
