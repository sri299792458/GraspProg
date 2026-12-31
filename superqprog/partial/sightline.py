"""Line-of-sight carving for an open cloud (d4).

A voxel v is SEEN-FREE along a camera direction d (upper hemisphere: the camera was carried at head height) when the ray
from v along +d leaves the grid without touching a seen point, and the ray along -d first meets a seen point whose
outward normal faces d (n.d > CMIN) before meeting any point that does not face d.  Then v lies on a line of sight
from a point that could have been seen from d, so v is empty space.  `free_count(P)` returns, per voxel, along how many
of the directions it is seen-free.  The first-hit test matters: without it, seat points behind a backrest let the space
behind the back be carved.

Normals: PCA (12 neighbours), oriented per smooth patch (minimum spanning tree over kNN edges with |n.n'| > 0.8; each
patch's sign from the summed escape directions of its points' rays).  Per-point orientation by escape votes fails on
the fronts of sofa bases, whose rays leak backward through the unseen body.
Rays on the grid by doubling: OR (escape) and min-plus (first hit), log2(G) shifted array operations per direction.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order, connected_components
import grids_nb
NB = True   # (fast-shape) ray_first through grids_nb (same numbers)

LO, HI = -0.56, 0.56
BIG = 30000
CMIN = 0.1


def cam_dirs(elev=(5, 15, 25, 35, 45, 55, 65, 75, 85), naz=24):
    D = []
    for e in elev:
        n = max(1, int(round(naz * np.cos(np.radians(e))))); ce = np.cos(np.radians(e))
        for k in range(n):
            a = 2 * np.pi * (k + 0.5 * (e // 15 % 2)) / n; D.append((ce * np.cos(a), np.sin(np.radians(e)), ce * np.sin(a)))
    return np.array(D)


def _shift(A, s, fill):
    B = np.full_like(A, fill); G = A.shape
    if any(abs(k) >= g for k, g in zip(s, G)): return B
    src = tuple(slice(max(0, k), g + min(0, k)) for k, g in zip(s, G)); dst = tuple(slice(max(0, -k), g + min(0, -k)) for k, g in zip(s, G))
    B[dst] = A[src]; return B


def _steps(u, J):
    out = []
    for j in range(J):
        s = tuple(int(x) for x in np.round((2 ** j) * u))
        if s != (0, 0, 0): out.append((j, s))
    return out


def ray_any(A, u, J):
    R = A.copy()
    for j, s in _steps(u, J): R |= _shift(R, s, False)
    return R


def ray_first(A, u, J):
    if NB:
        st = np.array([[*s, 2 ** j] for j, s in _steps(u, J)], np.int64).reshape(-1, 4)
        return grids_nb.ray_first(np.ascontiguousarray(A), st, BIG)
    Dm = np.where(A, 0, BIG).astype(np.int32)
    for j, s in _steps(u, J): Dm = np.minimum(Dm, _shift(Dm, s, BIG) + 2 ** j)
    return Dm


class Grid:
    def __init__(self, G):
        self.G, self.h = G, (HI - LO) / G
    def idx(self, X):
        return np.floor((np.asarray(X, float) - LO) / self.h).astype(int)


def splat_cells(P, gr, r):
    """(n, m, 3) cells within r (+ half a cell) of each point, clipped to the grid."""
    m = r / gr.h; k = int(np.ceil(m)); a = np.arange(-k, k + 1); A = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
    off = A[(A ** 2).sum(1) <= m * m + 0.75]
    return np.clip(gr.idx(P)[:, None, :] + off[None], 0, gr.G - 1)


def mark(cells, G, sel=None):
    A = np.zeros((G,) * 3, bool); c = cells if sel is None else cells[sel]; c = c.reshape(-1, 3)
    A[c[:, 0], c[:, 1], c[:, 2]] = True; return A


def pca_normals(P, k=12):
    if NB:                                           # (fast-shape) the same formula as visibility.pca_normals, whose result is kept
        import visibility; return visibility.pca_normals(P, k)
    _, i = cKDTree(P).query(P, k); Q = P[i] - P[i].mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]


def orient(P, n, vote, k=10, smooth=0.8, tangent=0.5):
    N = len(P); _, idx = cKDTree(P).query(P, k + 1); I = np.repeat(np.arange(N), k); J = idx[:, 1:].ravel()
    dots = np.abs((n[I] * n[J]).sum(1)); V = P[J] - P[I]
    along = np.abs((V * n[I]).sum(1)) / (np.linalg.norm(V, axis=1) + 1e-12)
    keep = (dots > smooth) & (along < tangent)          # neighbours across a thin wall (displaced along the normal) do not link
    W = coo_matrix((1.0 + 1e-6 - dots[keep], (I[keep], J[keep])), shape=(N, N)).tocsr(); W = W.maximum(W.T)
    T = minimum_spanning_tree(W); T = T + T.T
    ncomp, lab = connected_components(T, directed=False); sgn = np.zeros(N); out = n.copy(); done = np.zeros(N, bool)
    for root in range(N):
        if done[root]: continue
        order, pred = breadth_first_order(T, root, directed=False); done[order] = True; sgn[root] = 1
        if NB: grids_nb.tree_signs(order, pred, np.ascontiguousarray(n, float), sgn)
        else:
            for v in order[1:]: sgn[v] = sgn[pred[v]] * (1 if n[v] @ n[pred[v]] >= 0 else -1)
        g = 1 if (sgn[order] * vote[order]).sum() >= 0 else -1; out[order] = n[order] * (sgn[order] * g)[:, None]
    return out


def escape_votes(P, block, gr, D, start, chunk=8):
    """Rays are marched in chunks of `chunk` samples; a ray stops being marched once it is blocked or has left the grid
    (the grid is a box, so a ray that was inside and left never comes back; points may lie outside it, and a ray that
    has not entered yet goes on).  Same result as marching every ray over all samples (d2: a speed-up only)."""
    ts = np.arange(start, 1.7, gr.h * 0.7); G = gr.G; ev = np.zeros_like(P)
    if NB: return grids_nb.escape_votes(np.ascontiguousarray(P, float), np.ascontiguousarray(block), float(LO), float(gr.h), int(G), np.ascontiguousarray(D, float), ts, int(chunk))
    for d in D:
        hit = np.zeros(len(P), bool); was_in = np.zeros(len(P), bool); act = np.arange(len(P))
        for k in range(0, len(ts), chunk):
            t = ts[k:k + chunk]
            c = gr.idx(P[act, None, :] + t[None, :, None] * d[None, None, :]); inb = ((c >= 0) & (c < G)).all(-1); cc = np.clip(c, 0, G - 1)
            hit[act] = (block[cc[..., 0], cc[..., 1], cc[..., 2]] & inb).any(1)
            was_in[act] |= inb.any(1)
            act = act[~hit[act] & (inb[:, -1] | ~was_in[act])]
            if len(act) == 0: break
        ev += (~hit)[:, None] * d
    return ev


def free_count(P, G=64, rk=1.5, naz=24, elev=(5, 15, 25, 35, 45, 55, 65, 75, 85)):
    """-> (count (G,G,G) int16, Grid, oriented normals)."""
    P = np.asarray(P, float); d, _ = cKDTree(P).query(P, 5); r = rk * np.median(d[:, 4])
    gr = Grid(G); cells = splat_cells(P, gr, r); block = mark(cells, G)
    D = cam_dirs(elev, naz); n = normals(P, gr, cells, r)
    J = int(np.ceil(np.log2(G * 1.8))); cnt = np.zeros((G,) * 3, np.int16)
    for dd in D:
        u = dd / np.abs(dd).max(); f = n @ dd > CMIN
        if not f.any(): continue
        esc = ~ray_any(block, u, J)
        dF = ray_first(mark(cells, G, f), -u, J)
        dN = ray_first(mark(cells, G, ~f), -u, J) if (~f).any() else BIG
        cnt += esc & (dF < BIG) & (dF <= dN + 1)
    return cnt, gr, n



def normals(P, gr, cells, r):
    """PCA normals oriented per smooth patch towards the side the patch's upper-hemisphere rays escape to."""
    block = mark(cells, gr.G); D = cam_dirs()[::3]; n = pca_normals(P)
    return orient(P, n, (escape_votes(P, block, gr, D, r + gr.h) * n).sum(1))


def enclosure(P, G=64, naz=16, c=0.2, rk=1.5):
    """Per voxel: share of `naz` horizontal rays whose first seen point is the BACK side of a surface (outward normal
    along the ray, n.d > c), and share whose first seen point is a front side (n.d < -c).  -> (back, front, Grid)."""
    P = np.asarray(P, float); d, _ = cKDTree(P).query(P, 5); r = rk * np.median(d[:, 4])
    gr = Grid(G); cells = splat_cells(P, gr, r); n = normals(P, gr, cells, r)
    J = int(np.ceil(np.log2(G * 1.8))); B = np.zeros((G,) * 3, np.int16); F = np.zeros((G,) * 3, np.int16)
    for k in range(naz):
        a = 2 * np.pi * k / naz; dd = np.array([np.cos(a), 0.0, np.sin(a)]); u = dd / np.abs(dd).max()
        fb = n @ dd > c; ff = n @ dd < -c
        if NB:                                       # (fast-shape) mark, rays and counts in numba; the same numbers
            st = np.array([[*s, 2 ** j] for j, s in _steps(u, J)], np.int64).reshape(-1, 4)
            grids_nb.enclosure_step(np.ascontiguousarray(cells, np.int64), fb, ff, st, BIG, B, F); continue
        dB = ray_first(mark(cells, G, fb), u, J) if fb.any() else np.full((G,) * 3, BIG)
        dF = ray_first(mark(cells, G, ff), u, J) if ff.any() else np.full((G,) * 3, BIG)
        B += (dB < BIG) & (dB < dF); F += (dF < BIG) & (dF <= dB)
    return B / naz, F / naz, gr


def min_box(P):
    """-> inside(X): the min-area rectangle of the points seen from above, between their lowest and highest point."""
    from visibility import corner_pick, side_dist
    xz = P[:, [0, 2]]; cand, A, Dd = [], [], []
    for a in np.radians(np.arange(0, 90, 1.0)):
        U = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]); Q = xz @ U.T
        cand.append((U, Q.min(0), Q.max(0))); A.append(np.ptp(Q[:, 0]) * np.ptp(Q[:, 1])); Dd.append(side_dist(Q, Q.min(0), Q.max(0)))
    U, lo, hi = cand[corner_pick(A, Dd)]; ylo, yhi = P[:, 1].min(), P[:, 1].max()   # m3: corner_pick
    def inside(X):
        Q = np.asarray(X)[:, [0, 2]] @ U.T; y = np.asarray(X)[:, 1]
        return (Q >= lo).all(1) & (Q <= hi).all(1) & (y >= ylo) & (y <= yhi)
    return inside


class Enclosed:
    """label OR enclosed: a point is also inside when at least `b` of the horizontal rays from it first meet the back
    side of a seen surface, at most `f` meet a front side, and not all of them meet a back side (a fully ringed
    point is mostly the hollow of a pot or shade), within the min-area box of the points (d4).
    Objects seen from behind or from one side (armchairs whose seat the camera never saw): the rays from the unseen
    interior escape through the unseen front, so the ray labeller calls it outside, but the seen shell is seen from
    its back."""
    def __init__(self, label, P, b=0.5, f=0.07, bmax=0.9):
        self.label = label
        if b > bmax:                      # (fast-shape) nothing can be added (Bs >= b > bmax >= Bs): skip the rays; same result
            gr = Grid(64); self.gr, self.add = gr, np.zeros((64,) * 3, bool)
        else:
            Bs, Fs, gr = enclosure(P)
            self.gr, self.add = gr, (Bs >= b) & (Bs <= bmax) & (Fs <= f)
        self.box = min_box(np.asarray(P, float))
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (ins | self.extra(g).reshape(ins.shape), o, h)

    def extra(self, X):
        X = np.asarray(X, float)
        if not self.add.any(): return np.zeros(len(X), bool)
        c = np.clip(self.gr.idx(X), 0, self.gr.G - 1)
        a = self.add[c[:, 0], c[:, 1], c[:, 2]]
        if NB and a.sum() >= 2:                      # (fast-shape) the box test only where a cell can add (row-wise: same numbers)
            out = np.zeros(len(X), bool); out[a] = self.box(X[a]); return out
        return a & self.box(X)

    def __call__(self, X):
        return self.label(X) | self.extra(X)
