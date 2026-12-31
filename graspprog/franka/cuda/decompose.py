"""Step 1: points -> superquadric parts.  Sees the points and the scene (view flag, camera, pixel angle).

  0. a single view only: remove stray table points (clean.py, tablestrip.py) and add points on a guessed back
     (complete.py: the seen points revolved about an axis, or every seen pixel extruded backwards).
  1. voxelise the points (voxel = max(2 point spacings, extent / 100, 2 mm)); seal gaps (SEAL = 2 dilations), flood-fill
     the outside from the border; everything not reached is the object's solid (then undo the dilations by as many
     erosions).  An open or leaky surface just gives a shell, i.e. no filled interior.
  2. start regions = the connected pieces of the solid (at most MAX_PARTS // 2, grouped by position if there are more).
     Each region gets one superquadric (sqfit.fit) fitted to: its cloud points (a view: its seen points), the empty
     voxels round it (must stay outside) and its interior voxels (must be inside); its badness counts the points the
     part misses and the empty voxels it swallows.
  3. the worst region is split (k-means on its voxel centres, 2 to 8 ways) while a split lowers the badness enough, up
     to MAX_PARTS regions; at the cap, up to SWAPS exchanges (merge two cheap neighbours, split the worst region).
  4. the parts are ordered (a view: by share of seen points; a complete cloud: by size) and those the harness would
     reject are dropped.
"""
import numpy as np
import geom
from scipy import ndimage
from scipy.spatial import cKDTree
from sqg4.contract import Primitive
import sqfit
import kfit
import kern
import clean
import camera
import complete
import tablestrip

MAX_PARTS = 16         # owner's decision 2026-11-17: at most 16 parts per object (was 24 + 8 cover parts; costs 0.015 AUC on dev)
MULTI = 4              # a region must be this many split gains bad before 3/4-way splits are tried
SWAPS = 6              # at the cap: up to this many (merge two cheap neighbours, split the worst) exchanges
MERGE_TRIES = 8        # neighbour pairs tried per exchange (the cheapest by badness)
FORCE = 0.1            # a region this bad (share of the cloud) is split even if no split pays at once
PERMS = ((0, 1, 2),)   # starting orientation of a fit: the PCA axes of the region's voxels as they come (one start)
DEEP = 0.05            # regions worse than this share of the cloud may be split 6 or 8 ways at once
MIN_GAIN = 0.01        # a split must remove this share of the cloud in badness (bad points + spurious voxels)


WV = 0.0               # badness weight of a virtual (guessed) point of a view (c2): the guess only builds the solid
SEAL = 2               # dilations used to seal the sampled surface before the flood fill

def solid_voxels(X, h, it=SEAL):
    lo = X.min(0) - (it + 2) * h
    ijk = np.floor((X - lo) / h).astype(int)
    dims = ijk.max(0) + it + 3
    surf = np.zeros(dims, bool); surf[tuple(ijk.T)] = True
    sealed = ndimage.binary_dilation(surf, iterations=it)
    lab, n = ndimage.label(~sealed)
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    outside = np.isin(lab, border[border > 0])
    solid = ndimage.binary_erosion(~outside, iterations=it, border_value=0) | surf
    return solid, lo, ijk


class Region:
    def __init__(self, sel, ctx):
        """sel: boolean mask over the solid voxels."""
        X, C, Co, plab_v, interior_v, h, tol = ctx["X"], ctx["C"], ctx["Co"], ctx["pvox"], ctx["interior_v"], ctx["h"], ctx["tol"]
        self.sel = sel
        # the same region (mask) is fitted again during the split / merge search (~10% of the fits): the
        # fit is deterministic (fixed seed), so its results are kept per object and reused
        memo = ctx.setdefault("memo", {}); key = np.packbits(sel).tobytes()
        if key in memo:
            self.pts, self.out, self.a, self.e, self.R, self.t, self.n_bad_pts, self.n_spur = memo[key]
            self.bad = self.n_bad_pts + self.n_spur; self.splittable = sel.sum() >= 16
            return
        self.pts = np.flatnonzero(sel[plab_v])                    # cloud points whose voxel is in the region
        Cr = C[sel]; lo_r, hi_r = Cr.min(0) - 2.5 * h, Cr.max(0) + 2.5 * h
        # the empty voxels in the box (the same rows, in the same order, as Co[((Co >= lo_r) & (Co <= hi_r)).all(1)]):
        # only the block of the grid that can hold them is tested (one voxel of slack on each side)
        g = ctx["vo_id"]; lo = ctx["lo"]
        i0 = np.maximum(np.floor((lo_r - lo) / h - 0.5).astype(int) - 1, 0); i1 = np.minimum(np.ceil((hi_r - lo) / h - 0.5).astype(int) + 2, g.shape)
        ids = g[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]].ravel(); ids = ids[ids >= 0]; Cb = Co[ids]
        self.out = Cb[((Cb >= lo_r) & (Cb <= hi_r)).all(1)]
        Q = X[self.pts]
        seen = ctx['wpt'][self.pts] > 0                       # a view's parts are fitted to its SEEN points only (c2); the
        Qf = Q[seen] if seen.sum() >= 5 else Q                # guessed back acts through the interior/empty voxels
        f = sqfit.fit(Qf if len(Qf) >= 5 else Cr, out=self.out, inn=C[sel & interior_v], frame=Cr, perms=PERMS, iters=15)
        self.a, self.e, self.R, self.t = f["size"], f["shape"], f["R"], f["t"]
        # compiled (kfit.region_bad), the numbers of: d = sqfit.radial_dist((Q - t) @ R, a, e); n_bad_pts = (wp clip(d / tol
        # - 0.5, 0, 2)).sum() + 0.5 (wp clip(-d / tol - 0.5, 0, 2)).sum(); n_spur = 0.5 (implicit((out - t) @ R) < 1).sum()
        nbad, nin = kfit.region_bad(np.ascontiguousarray(Q, np.float64), self.t, np.ascontiguousarray(self.R), np.ascontiguousarray(self.a),
                                    float(self.e[0]), float(self.e[1]), np.ascontiguousarray(ctx['wpt'][self.pts]), float(tol), np.ascontiguousarray(self.out, np.float64))
        self.n_bad_pts = float(nbad)
        self.n_spur = 0.5 * float(nin)
        memo[key] = (self.pts, self.out, self.a, self.e, self.R, self.t, self.n_bad_pts, self.n_spur)
        self.bad = self.n_bad_pts + self.n_spur
        self.splittable = sel.sum() >= 16


def _splitk(C, sel, k, N=None):
    """k-means (farthest-point start) of the region's voxel centres -> list of k masks.
    N: per-voxel unit normals (of the nearest cloud point); if given, they join the features (oriented away from the
    region's centre, scaled by the region's size), so walls facing different ways separate (bowls, boxes, shells)."""
    idx = np.flatnonzero(sel); P = C[idx]
    if N is not None:
        c = P.mean(0); n = N[idx]; n = n * np.sign(np.sum((P - c) * n, 1) + 1e-12)[:, None]
        P = np.concatenate([P, n * np.sqrt(((P - c) ** 2).sum(1).mean())], 1)
    lab = kern.kmeans_lab(np.ascontiguousarray(P, np.float64), int(k))     # compiled; the numbers of the numpy k-means loop (see kern.kmeans_lab)
    out = []
    for j in range(k):
        m = np.zeros_like(sel); m[idx[lab == j]] = True; out.append(m)
    return out


def _start_groups(C, cl, sizes, ngroups=MAX_PARTS // 2, min_vox=4):
    """Connected pieces of the solid -> at most ngroups starting regions.  Pieces of at least min_vox voxels are all
    kept (slats, sheet pieces, sparse thin parts); when there are more than ngroups, pieces are grouped by k-means on
    their centres (weighted by size), so neighbouring pieces share a region and the split loop separates them."""
    comps = [c for c in np.argsort(-sizes) if c > 0 and sizes[c] >= min_vox]
    if len(comps) <= ngroups: return [cl == c for c in comps]
    cen = np.array([C[cl == c].mean(0) for c in comps]); w = sizes[comps].astype(float)
    k = ngroups; init = list(range(min(k, len(comps))))                   # the largest pieces start the groups
    mu = cen[init].copy()
    for _ in range(20):
        lab = np.argmin(((cen[:, None] - mu[None]) ** 2).sum(-1), 1)
        new = np.array([np.average(cen[lab == j], axis=0, weights=w[lab == j]) if (lab == j).any() else mu[j] for j in range(k)])
        if np.allclose(new, mu): break
        mu = new
    out = []
    for j in range(k):
        mem = [comps[i] for i in np.flatnonzero(lab == j)]
        if mem: out.append(np.isin(cl, mem))
    return out


def decompose(points, gripper, scene=None):
    """points (n, 3) [m] -> list of at most MAX_PARTS sqg4.contract.Primitive ([] for a cloud of under 4 points).
    scene (sqg4.contract.Scene): view = the cloud is one camera's view; camera = where that camera is, in the points'
    frame; pixel_angle = the angular size of one pixel.  `gripper` is not read."""
    if scene is None: raise ValueError("this program needs the scene input (sqg4.contract.Scene: view, camera, pixel_angle)")
    view = bool(scene.view)
    X = np.asarray(points, float)
    if X.size == 0: return []                 # no points: no parts (the code below would raise on an empty array)
    X = X[clean.clean(X, view)]               # stray table points of a table view (c4); a complete cloud keeps every point
    cam = camera.given(X, scene) if view else None
    if cam is not None and len(geom.unique_rows(X)) >= 20:       # a view: the table strip along the outline (g4)
        X = X[~tablestrip.strip(X, cam)]
    X, _view = complete.complete(X, view, cam)   # single view: seen points + virtual points on a guessed back (c2)
    tree = cKDTree(X)
    U = geom.unique_rows(X)                  # the spacing is that of the distinct points (repeated points would give 0)
    # no repeated points (len(U) == len(X)): the tree of X gives the same nearest-neighbour distances (each one is a property of its point pair),
    # so their median is the same number and the second tree is not built
    spacing = float(np.median((tree if len(U) == len(X) else cKDTree(U)).query(U, 2)[0][:, 1])) if len(U) > 1 else 0.0
    ext = X.max(0) - X.min(0)
    h = max(2.0 * spacing, ext.max() / 100, 0.002)    # views too: 3 / 4 x spacing after c2's completion -0.006 / -0.021 (c4)
    solid, lo, ijk = solid_voxels(X, h)
    V = np.argwhere(solid)
    C = lo + (V + 0.5) * h
    vid = -np.ones(solid.shape, int); vid[tuple(V.T)] = np.arange(len(V))
    interior = ndimage.binary_erosion(solid, iterations=1, border_value=0)
    Vo = np.argwhere(~ndimage.binary_dilation(solid, iterations=1))     # empty voxels at least one voxel away from the solid
    # normals of the cloud (PCA of 12 neighbours) -> each solid voxel takes its nearest point's normal
    if len(X) < 4: return []                  # a cloud of under 4 points has no shape to fit
    _, nb = tree.query(X, min(12, len(X)))    # min(): a view can have under 12 points
    nrm = kern.pca_normals(np.ascontiguousarray(X, np.float64), np.ascontiguousarray(nb, np.int64))   # fast: Jacobi instead of a batched SVD
    Nv = nrm[tree.query(C)[1]]
    vo_id = -np.ones(solid.shape, np.int64); vo_id[tuple(Vo.T)] = np.arange(len(Vo))      # index of each such voxel in Co
    ctx = dict(X=X, C=C, Co=lo + (Vo + 0.5) * h, vo_id=vo_id, lo=lo, pvox=vid[tuple(ijk.T)], interior_v=interior[tuple(V.T)], h=h, tol=max(2 * spacing, 0.004))
    ctx['wpt'] = np.where(np.arange(len(X)) < (_view['n_seen'] if _view is not None else len(X)), 1.0, WV)
    # start: connected pieces of the solid
    comp, nc = ndimage.label(solid)
    cl = comp[tuple(V.T)]
    sizes = np.bincount(cl)
    regions = [Region(g, ctx) for g in _start_groups(C, cl, sizes)]
    # c2's idea (1119-122907-072), re-tested for the view-only goal: a view's badness counts only its SEEN points (WV 0),
    # so the split thresholds are shares of the seen points, not of seen + virtual (which made views split ~3x less)
    NB = _view['n_seen'] if _view is not None else len(X)
    gain_min = max(3.0, MIN_GAIN * NB)
    while len(regions) < MAX_PARTS:
        cand = [i for i, r in enumerate(regions) if r.splittable and r.bad > gain_min]
        if not cand: break
        i = max(cand, key=lambda j: regions[j].bad)
        best = None
        for kk in (2, 3, 4, 6, 8):
            if len(regions) + kk - 1 > MAX_PARTS: break
            if kk > 4 and regions[i].bad < DEEP * NB: break     # many-way splits only for very bad regions (hollow shells)
            if kk > 2 and regions[i].bad < MULTI * gain_min: break   # 3/4-way splits only for clearly bad regions (time)
            for NN in (None, Nv):
                masks = _splitk(C, regions[i].sel, kk, NN)
                if min(m.sum() for m in masks) < 4: continue
                rs = [Region(m, ctx) for m in masks]
                gain = regions[i].bad - sum(r.bad for r in rs)
                if gain > gain_min * (kk - 1) and (best is None or gain / (kk - 1) > best[0]): best = (gain / (kk - 1), rs)
                if best is not None: break                  # the plain split works: the normal-aware one is not tried (time)
            if best is not None: break                      # the smallest split that works is taken; more ways only when fewer fail
        if best is None and regions[i].bad > FORCE * NB and len(regions) < MAX_PARTS:
            masks = _splitk(C, regions[i].sel, 2)                 # very bad (e.g. a hollow shell): split anyway, children split further
            if min(m.sum() for m in masks) >= 4: best = (0.0, [Region(m, ctx) for m in masks])
        if best is not None: regions = regions[:i] + regions[i + 1:] + best[1]
        else: regions[i].splittable = False
    # at the cap: free a slot by merging the cheapest pair of touching regions when splitting the worst region gains more
    for _ in range(SWAPS if len(regions) >= MAX_PARTS else 0):
        cand = [i for i, r in enumerate(regions) if r.splittable and r.bad > gain_min]
        if not cand: break
        i = max(cand, key=lambda j: regions[j].bad); split = None
        for NN in (None, Nv):
            masks = _splitk(C, regions[i].sel, 2, NN)
            if min(m.sum() for m in masks) < 4: continue
            rs = [Region(m, ctx) for m in masks]; gain = regions[i].bad - sum(r.bad for r in rs)
            if split is None or gain > split[0]: split = (gain, rs)
        if split is None or split[0] <= 2 * gain_min: regions[i].splittable = False; continue
        grid = -np.ones(solid.shape, int)
        for k, r in enumerate(regions): grid[tuple(V[r.sel].T)] = k
        pairs = set()
        for ax in range(3):
            a = np.moveaxis(grid, ax, 0); g0, g1 = a[:-1].ravel(), a[1:].ravel(); m = (g0 >= 0) & (g1 >= 0) & (g0 != g1)
            # = pairs |= {(min(p, q), max(p, q)) for p, q in zip(g0[m], g1[m])}: the distinct pairs inserted in the order of
            # their first occurrence build the same set (same table, same iteration order), without a Python loop over all
            A_, B_ = np.minimum(g0[m], g1[m]), np.maximum(g0[m], g1[m])
            if len(A_):
                _, fo = np.unique(A_ * (len(regions) + 1) + B_, return_index=True); fo.sort()
                pairs |= {(int(A_[j]), int(B_[j])) for j in fo}
        pairs = sorted((p for p in pairs if i not in p), key=lambda p: regions[p[0]].bad + regions[p[1]].bad)[:MERGE_TRIES]
        merge = None
        for p, q in pairs:
            r = Region(regions[p].sel | regions[q].sel, ctx); cost = r.bad - regions[p].bad - regions[q].bad
            if merge is None or cost < merge[0]: merge = (cost, p, q, r)
        if merge is None or split[0] - merge[0] <= gain_min: regions[i].splittable = False; continue
        _, p, q, r = merge
        regions = [x for k, x in enumerate(regions) if k not in (i, p, q)] + split[1] + [r]
    # part order (c2/c3): a view's parts by their share of SEEN (not guessed) points, highest first (the grasp step turns
    # the list place of a view's part into a weight, grasp.part_weights; revolved points count as seen, so every share
    # is 1 on a revolved view and the regions keep the order they were made in); a complete cloud's by size product
    # a1 a2 a3, largest first
    if _view is not None:
        ns = _view["n_seen"]; regions.sort(key=lambda r: -(float(np.mean(r.pts < ns)) if len(r.pts) else 0.0))
    else:
        regions.sort(key=lambda r: -float(np.prod(r.a)))
    parts = [Primitive(r.a, r.e, r.R, r.t, note=f"{len(r.pts)} pts {int(r.sel.sum())} vox bad {r.bad:.0f}") for r in regions]
    # parts must lie within the checks of the harness (size <= the given points' box diagonal, centre within a quarter
    # diagonal of that box): guessed back parts that do not are dropped
    P0 = np.asarray(points, float); lo0, hi0 = P0.min(0), P0.max(0); dg = float(np.linalg.norm(hi0 - lo0))
    return [p for p in parts if (p.size <= 0.999 * dg).all() and (p.t >= lo0 - 0.249 * dg).all() and (p.t <= hi0 + 0.249 * dg).all()]
