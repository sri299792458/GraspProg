"""Inside/outside estimate of an object from its 4096 surface points (no normals).

Method (all on a voxel grid over the box [-0.6, 0.6]^3):
  1. dist = distance from each voxel centre to the nearest surface point.
  2. Balls of radius r around the points close the surface (r = the 99% quantile of the gap between neighbouring
     points, times r_scale).  Space with dist > r that is connected to the border of the box is outside.
  3. Grow that outside region back by `grow` (default r): everything it cannot reach is inside.
  4. Optionally (band > 0) voxels with dist < band are added as inside; measured no help (default 0).
  The result is a float field phi = d_out - grow (> 0 inside), a margin in units of length.

Interface agreed on the board (b2/b6):
  inside, origin, h = estimate(points)     inside: bool (n, n, n); voxel (i, j, k) has centre origin + h * (i, j, k)
  inside_at(inside, origin, h, x)          -> bool per point of x (nearest voxel; False outside the grid)
  label = labeller(points); label(x)       -> bool per point of x.  Use this to label every sample a fitter uses.
  label.grid                               -> (inside, origin, h): the voxel grid behind it (for choosing where to sample).
                                              phi read by trilinear interpolation; within 0.75 point gaps of a point the
                                              oriented tangent planes of the points decide.  IoU vs true labels at the
                                              query points, 104 dev objects: grid by nearest voxel (128^3) 0.853,
                                              phi interpolated (160^3, field_labeller) 0.909, labeller 0.940.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

LO, HI = -0.6, 0.6           # the grid box; objects are about one unit across, centred near the origin


def spacing(points):
    """Gaps between neighbouring surface points: (min, median, 99% quantile) of the nearest-neighbour distance.
    The points are a farthest-point sample, so every point of the surface lies within `min` of one of them."""
    d, _ = cKDTree(points).query(points, k=2)
    return float(d[:, 1].min()), float(np.median(d[:, 1])), float(np.quantile(d[:, 1], 0.99))


def distance_grid(points, n, lo=LO, hi=HI, cap=None, box=None):
    """Distance from every voxel centre to the nearest point; voxels farther than `cap` get a value > cap.
    box: optional ((i0, j0, k0), (i1, j1, k1)) - compute only on that index box of the n^3 grid (same voxel centres)."""
    h = (hi - lo) / n
    axis = lo + (np.arange(n) + 0.5) * h
    b0, b1 = (np.zeros(3, int), np.full(3, n)) if box is None else (np.asarray(box[0]), np.asarray(box[1]))
    ax = [axis[b0[d]:b1[d]] for d in range(3)]; shp = tuple(b1 - b0)
    dist = np.full(shp, np.inf)
    if cap is None:
        X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        dist = cKDTree(points).query(X)[0].reshape(shp)
    else:                                  # only voxels near a point need an exact distance
        near = np.zeros(shp, bool)
        i = np.clip(np.floor((points - lo) / h).astype(int), 0, n - 1) - b0
        ok = np.all((i >= 0) & (i < np.array(shp)), 1); i = i[ok]
        near[i[:, 0], i[:, 1], i[:, 2]] = True
        reach = int(np.ceil(cap / h)) + 1
        near = ndimage.binary_dilation(near, ndimage.generate_binary_structure(3, 3), iterations=reach)
        idx = np.nonzero(near)
        X = np.stack([ax[0][idx[0]], ax[1][idx[1]], ax[2][idx[2]]], 1)
        dist[idx] = cKDTree(points).query(X, distance_upper_bound=cap)[0]     # beyond cap: inf, as for the far voxels
    return dist, lo + 0.5 * h, h


def estimate(points, n=160, r_scale=1.0, grow_scale=1.0, band=0.0, offset=0.0, rule="q99", r_margin=0.5, crop=True, full=False):
    """crop: work only on the index box around the points (grown by the closing radius + 4 voxels).  The labels are the
    same as on the full grid: the box's border layer is free space of the outside component, so the flood fill and the
    distance to the outside region (exact EDT) come out identical inside the box; outside it everything is outside.
    With full=True the float grids in the dict are those of the box, which starts at index ex['offset']."""
    points = np.asarray(points, float)
    mn, med, hi = spacing(points)
    h = h_of(n)
    if rule == "q99": r = r_scale * hi
    else: r = r_scale * mn + r_margin * h          # covering radius + half a voxel: no path between voxel centres leaks
    grow = grow_scale * r
    cap = max(r, band) + 2 * h
    box = None
    if crop:
        m = int(np.ceil(max(r, band, grow) / h)) + 4
        i0 = np.floor((points.min(0) - LO) / h).astype(int) - m; i1 = np.floor((points.max(0) - LO) / h).astype(int) + m + 1
        box = (np.clip(i0, 0, n), np.clip(i1, 0, n))
    dist, o, h = distance_grid(points, n, cap=cap, box=box)
    free = dist > r
    lab, _ = ndimage.label(free)
    faces = np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                            lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])
    border = np.unique(faces[faces > 0])
    outside = np.isin(lab, border)
    d_out = ndimage.distance_transform_edt(~outside) * h          # distance from the outside region
    phi = np.maximum(d_out - grow - offset * h, band - dist)       # > 0 inside: a signed margin in units of length
    off = np.zeros(3, int) if box is None else box[0]
    inside = np.zeros((n, n, n), bool)
    inside[off[0]:off[0] + phi.shape[0], off[1]:off[1] + phi.shape[1], off[2]:off[2] + phi.shape[2]] = phi > 0
    origin = np.full(3, o)
    if full: return inside, origin, h, dict(dist=dist, outside=outside, d_out=d_out, r=r, med=med, phi=phi, offset=off)
    return inside, origin, h


def h_of(n, lo=LO, hi=HI): return (hi - lo) / n


def inside_at(inside, origin, h, x):
    """Nearest-voxel lookup: bool per row of x.  Points outside the grid are outside."""
    n = np.array(inside.shape)
    i = np.rint((np.asarray(x, float) - origin) / h).astype(int)
    ok = np.all((i >= 0) & (i < n), 1)
    out = np.zeros(len(i), bool)
    j = i[ok]
    out[ok] = inside[j[:, 0], j[:, 1], j[:, 2]]
    return out


def field_at(phi, origin, h, x, offset=None):
    """Trilinear interpolation of a float grid (e.g. phi) at points x; points outside the grid get the border value.
    offset: index of phi's first voxel in the grid whose voxel (0,0,0) is at origin (for cropped grids)."""
    from scipy.ndimage import map_coordinates
    c = ((np.asarray(x, float) - origin) / h).T
    if offset is not None: c = c - np.asarray(offset, float)[:, None]      # exact: integers off values < 2^8
    return map_coordinates(phi, c, order=1, mode="nearest")


def field_labeller(points, **kw):
    """-> function x (m, 3) -> bool (m,): inside by trilinear interpolation of the field phi (see estimate)."""
    _, origin, h, ex = estimate(points, full=True, **kw)
    phi, off = ex["phi"], ex["offset"]
    def label(x): return field_at(phi, origin, h, x, off) > 0
    label.grid = (_, origin, h)
    return label


def normals(points, k=6):
    """Unoriented unit normals of the points: smallest principal axis of each point's k nearest neighbours."""
    _, nb = cKDTree(points).query(points, k=k)
    Q = points[nb] - points[nb].mean(1, keepdims=True)
    _, v = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    return v[:, :, 0]


def labeller(points, k=6, width=0.75, knn=2, conf=0.5, **kw):
    """The inside estimate to label any sample with: -> function x (m, 3) -> bool (m,).
    Like field_labeller, but close to the points the tangent planes decide: a sample x within width x the median point gap
    of a point is inside iff the inverse-distance-weighted mean over its knn nearest points p of n_p . (x - p) < 0, with
    n_p the PCA normal of p oriented outwards (towards lower phi); points whose orientation is unclear
    (|phi(p + h n) - phi(p - h n)| < conf * h) are skipped.  Elsewhere phi decides.
    Against the true labels (104 dev objects, 8 per category): phi alone 0.909 -> 0.940 (k 6 neighbours for the normals
    beat 5/8/10/16; reach 0.75 gap beat 0.5/0.9/1.0/1.5; letting planes farther out only remove inside: no gain)."""
    points = np.asarray(points, float)
    inside, origin, h, ex = estimate(points, full=True, **kw)
    phi, med, off = ex["phi"], ex["med"], ex["offset"]
    n = normals(points, k)
    up = field_at(phi, origin, h, points + h * n, off); dn = field_at(phi, origin, h, points - h * n, off)
    n = np.where((up > dn)[:, None], -n, n)
    good = np.abs(up - dn) > conf * h                     # orientation is clear (not an inner or ambiguous sheet)
    tree = cKDTree(points)

    def label(x):
        x = np.asarray(x, float)
        out = field_at(phi, origin, h, x, off) > 0
        d0, j0 = tree.query(x, distance_upper_bound=width * med)        # only samples this close use the planes
        near = np.flatnonzero(d0 < width * med)
        near = near[good[j0[near]]]
        if len(near) == 0: return out
        xn = x[near]
        d, j = tree.query(xn, k=knn)
        if knn == 1: d, j = d[:, None], j[:, None]
        sd = np.einsum("mki,mki->mk", xn[:, None, :] - points[j], n[j])
        w = 1.0 / (d + 1e-3)
        out[near] = (sd * w).sum(1) / w.sum(1) < 0
        return out
    label.grid = (inside, origin, h)                      # the voxel grid (inside, origin, h) the field came from
    return label
