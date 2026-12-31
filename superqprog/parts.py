"""Fit a few superquadrics to a labelled set of points (inside / outside the object).

fit_parts(X, y, w=None, ...) -> list of parts (dicts size, shape, R, t)
  X (n, 3) sample points, y (n,) bool inside, w (n,) weights (default 1).
  The objective is the weighted IoU of the union of the parts with the inside points:
      IoU = sum(w * y * in_union) / sum(w * (y | in_union))
  which is exactly the benchmark score when X are the query points.

Steps:
  1. greedy: repeatedly add the box that most raises the IoU; stop when the gain is below `min_gain` or at
     `max_parts`.  A box is searched in each of a few frames (the dataset axes, and with adaptive=True also the
     principal axes of the largest connected piece of the still uncovered inside samples): bin the samples on a coarse
     grid in that frame, take the exact best box on the grid (3-D maximum-sum sub-box search, Dinkelbach's method for
     the ratio), then move its six faces to their best positions on the samples themselves.
  2. re-swap: replace each box in turn by the best box given all the others (coordinate ascent), a few rounds.
"""
import numpy as np
import parts_nb
NB = True               # (fast-shape) the box search and the face placement through numba kernels (parts_nb), same results

BOX_E = 0.1             # exponents of a box-like part
WARM = 0.98             # re-swap starts Dinkelbach's ratio just below the current IoU (fewer iterations)
KEEP_MARGIN = 0.06      # fit_parts ignores samples this far outside the box of the inside samples
FACE_MARGIN = 0.03      # samples this far beyond the uncovered inside samples still take part in placing faces


# ---------------------------------------------------------------- inside test
def rot(rv):
    """rotation vector -> matrix (Rodrigues)."""
    th = float(np.linalg.norm(rv))
    if th < 1e-12: return np.eye(3)
    k = rv / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def inside(X, a, e, R, t):
    """bool (n,): plain superquadric test F < 1 (slightly conservative for the grader's margin)."""
    if NB and len(X) >= 2:
        e1, e2 = e
        return parts_nb.inside(np.ascontiguousarray(X, float), np.asarray(a, float), float(2 / e2), float(e2 / e1), float(2 / e1), np.ascontiguousarray(R, float), np.asarray(t, float))
    L = (X - t) @ R
    m = (np.abs(L) < a).all(1)
    out = np.zeros(len(X), bool)
    if not m.any(): return out
    u = np.abs(L[m]) / a
    e1, e2 = e
    with np.errstate(all="ignore"):
        F = ((u[:, 0] ** (2 / e2) + u[:, 1] ** (2 / e2)) ** (e2 / e1)) + u[:, 2] ** (2 / e1)
    out[m] = F < 0.9995
    return out


# ---------------------------------------------------------------- best box on a grid
def _best_box(G):
    """Same as _best_box_xyz, with the longest axis of G as the inner (Kadane) axis: cost ~ n_a^2 n_b^2 n_c."""
    perm = np.argsort(G.shape, kind="stable")                    # ascending: longest axis last
    if (perm == np.arange(3)).all(): return _best_box_xyz(G)
    v, b = _best_box_xyz(np.ascontiguousarray(G.transpose(perm)))
    if b is None: return v, b
    lo = [0] * 3; hi = [0] * 3
    for d in range(3): lo[perm[d]] = b[2 * d]; hi[perm[d]] = b[2 * d + 1]
    return v, (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])


def _best_box_xyz(G):
    """G (nx, ny, nz) cell values -> (value, (x0, x1, y0, y1, z0, z1)) of the sub-box with the largest sum (inclusive)."""
    if NB:
        found, v, x0, x1, y0, y1, z0, z1 = parts_nb.best_box_xyz(np.ascontiguousarray(G, float))
        return (float(v), (x0, x1, y0, y1, z0, z1)) if found else (-np.inf, None)
    nx, ny, nz = G.shape
    Px = np.concatenate([np.zeros((1, ny, nz)), np.cumsum(G, 0)], 0)
    iy0, iy1 = np.triu_indices(ny)
    best, arg = -np.inf, None
    for x0 in range(nx):
        S = Px[x0 + 1:] - Px[x0]                                   # (nx - x0, ny, nz): sums over x in [x0, x1]
        Cy = np.concatenate([np.zeros((S.shape[0], 1, nz)), np.cumsum(S, 1)], 1)
        col = Cy[:, iy1 + 1] - Cy[:, iy0]                            # (nx - x0, npairs, nz)
        Cz = np.concatenate([np.zeros(col.shape[:2] + (1,)), np.cumsum(col, 2)], 2)   # (.., nz + 1)
        mn = np.minimum.accumulate(Cz[..., :-1], axis=2)            # min prefix before each end
        val = Cz[..., 1:] - mn                                       # best sum ending at z1
        i = int(np.argmax(val))
        v = val.flat[i]
        if v > best:
            dx, pr, z1 = np.unravel_index(i, val.shape)
            z0 = int(np.argmin(Cz[dx, pr, :z1 + 1]))
            best, arg = float(v), (x0, x0 + dx, int(iy0[pr]), int(iy1[pr]), z0, int(z1))
    return best, arg


def _interval(c, v):
    """Best interval of a 1-D set of points c with values v: -> (lo, hi) bounds midway to the next points, or None."""
    o = np.argsort(c, kind="stable"); c = c[o]; v = v[o]
    S = np.concatenate([[0.0], np.cumsum(v)])
    gain = S[1:] - np.minimum.accumulate(S[:-1])
    j = int(np.argmax(gain))
    if gain[j] <= 0: return None
    i0 = int(np.argmin(S[:j + 1])); i1 = j                        # points i0 .. i1 included
    lo = (c[i0] + c[i0 - 1]) / 2 if i0 > 0 else c[i0] - 1e-3
    hi = (c[i1] + c[i1 + 1]) / 2 if i1 + 1 < len(c) else c[i1] + 1e-3
    return lo, hi


def _faces(X, val, lo, hi, rounds=3):
    """Coordinate ascent on the six face positions of an axis-aligned box: per axis, the best interval of the points
    that lie within the box on the other two axes."""
    lo = lo.copy(); hi = hi.copy()
    if NB:
        parts_nb.faces(np.ascontiguousarray(X, float), np.ascontiguousarray(val, float), lo, hi, rounds); return lo, hi
    nz = val != 0; X = X[nz]; val = val[nz]
    for _ in range(rounds):
        moved = False
        for i in range(3):
            j, k = [a for a in range(3) if a != i]
            m = (X[:, j] > lo[j]) & (X[:, j] < hi[j]) & (X[:, k] > lo[k]) & (X[:, k] < hi[k])
            if m.sum() < 2: continue
            iv = _interval(X[m, i], val[m])
            if iv is None: continue
            if abs(iv[0] - lo[i]) > 1e-9 or abs(iv[1] - hi[i]) > 1e-9: moved = True
            lo[i], hi[i] = iv
        if not moved: break
    return lo, hi


class _Frame:
    """The samples expressed in a rotated frame (local coords X @ R) and binned on a coarse grid in that frame."""
    def __init__(self, X, y, R, n_cells):
        self.R = R
        if NB and len(X) >= 2 and y.any():           # (fast-shape) the same numbers in numba
            self.L, lo, hi = parts_nb.frame_L(np.ascontiguousarray(X, float), np.ascontiguousarray(R, float), np.ascontiguousarray(y, bool))
            h = float((hi - lo).max()) / n_cells
            self.lo = lo - h; self.h = h
            self.n = np.maximum(np.ceil((hi + h - self.lo) / h).astype(int), 1)
            self.ing, self.flat = parts_nb.frame_bin(self.L, self.lo, float(h), int(self.n[0]), int(self.n[1]), int(self.n[2]))
            return
        self.L = X @ R
        Li = self.L[y]; lo, hi = Li.min(0), Li.max(0)
        h = float((hi - lo).max()) / n_cells
        self.lo = lo - h; self.h = h
        self.n = np.maximum(np.ceil((hi + h - self.lo) / h).astype(int), 1)
        idx = np.floor((self.L - self.lo) / h).astype(int)
        self.ing = ((idx >= 0) & (idx < self.n)).all(1)
        self.flat = np.ravel_multi_index(tuple(np.clip(idx, 0, self.n - 1).T), tuple(self.n))


def rot_axis(i, ang):
    rv = np.zeros(3); rv[i] = ang; return rot(rv)


class Fitter:
    def __init__(self, X, y, w=None, n_cells=24, frames=None, adaptive=False, mu=0.0, c=0.0):
        self.X = np.asarray(X, float); self.y = np.asarray(y, bool)
        self.w = np.ones(len(X)) if w is None else np.asarray(w, float)
        self.T = float((self.w * self.y).sum())                      # total inside weight
        self.n_cells = n_cells; self.adaptive = adaptive
        self.mu = mu; self.c = c          # cost of covering an already covered sample in the box search; overlap weight in J
        self.frames = [_Frame(self.X, self.y, R, n_cells) for R in (frames if frames is not None else [np.eye(3)])]
        self.parts = []; self.masks = []

    # ---- bookkeeping
    def union(self, skip=None):
        u = np.zeros(len(self.X), bool)
        for k, m in enumerate(self.masks):
            if k != skip: u |= m
        return u

    def count(self, skip=None):
        c = np.zeros(len(self.X), np.int16)
        for k, m in enumerate(self.masks):
            if k != skip: c += m
        return c

    def J(self, cnt):
        """IoU - c * overlap (share of the union's weight inside two or more parts)."""
        if NB: return float(parts_nb.J(np.ascontiguousarray(cnt), self.w, self.y, float(self.T), float(self.c)))
        u = cnt > 0; v = self.iou_of(u)
        if self.c:
            v -= self.c * float((self.w * (cnt > 1)).sum()) / max(float((self.w * u).sum()), 1e-12)
        return v

    def iou_of(self, u):
        if NB: return float(parts_nb.iou_of(np.ascontiguousarray(u, bool), self.w, self.y, float(self.T)))
        I = float((self.w * (u & self.y)).sum()); P = float((self.w * u).sum())
        return I / max(self.T + P - I, 1e-12)

    def mask(self, p):
        return inside(self.X, p["size"], p["shape"], p["R"], p["t"])

    # ---- greedy box
    def _box_in(self, F, u, I, U, r0=None):
        """Best box aligned with frame F given the union u: best box on the coarse grid, then its faces placed exactly
        on the points (1-D best interval per axis, repeated), inside Dinkelbach iterations for the ratio.
        Only uncovered inside samples have positive value, so the search is cropped to their bounding box (grid cells,
        and samples within FACE_MARGIN of it): the best box never reaches beyond it."""
        if NB: return self._box_in_nb(F, u, I, U, r0)
        free = ~u & F.ing
        fiy = free & self.y
        if not fiy.any(): return None
        win = np.bincount(F.flat[fiy], self.w[fiy], minlength=int(np.prod(F.n))).reshape(F.n)
        cells = np.argwhere(win > 0); c0 = cells.min(0); c1 = cells.max(0) + 1
        sl = tuple(slice(a, b) for a, b in zip(c0, c1))
        cin = np.zeros(len(self.X), bool)                       # samples in the cropped cells
        idx = np.unravel_index(F.flat, tuple(F.n)); cin = F.ing.copy()
        for d in range(3): cin &= (idx[d] >= c0[d]) & (idx[d] < c1[d])
        fo_c = free & ~self.y & cin
        wout = np.bincount(F.flat[fo_c], self.w[fo_c], minlength=int(np.prod(F.n))).reshape(F.n)[sl]
        wcov = np.bincount(F.flat[u & cin], self.w[u & cin], minlength=int(np.prod(F.n))).reshape(F.n)[sl] if self.mu else 0.0
        win = win[sl]
        fi = ~u & self.y
        Lf = F.L[fi]; blo = Lf.min(0) - FACE_MARGIN; bhi = Lf.max(0) + FACE_MARGIN
        sub = np.flatnonzero(((F.L > blo) & (F.L < bhi)).all(1))
        Ls = F.L[sub]; ws = self.w[sub]; fis = fi[sub]; fos = (~u & ~self.y)[sub]; us = u[sub]
        r = I / U if I > 0 else 0.3
        if r0 is not None: r = max(r, r0)
        box = None
        for _ in range(4):
            v, b = _best_box(win - r * wout - self.mu * wcov)
            if b is None or v <= 0: break
            x0, x1, y0, y1, z0, z1 = b
            x0 += c0[0]; x1 += c0[0]; y0 += c0[1]; y1 += c0[1]; z0 += c0[2]; z1 += c0[2]
            lo = F.lo + F.h * np.array([x0, y0, z0]); hi = F.lo + F.h * (np.array([x1, y1, z1]) + 1)
            val = np.where(fis, ws, 0.0) - r * np.where(fos, ws, 0.0) - self.mu * np.where(us, ws, 0.0)
            lo, hi = _faces(Ls, val, lo, hi)
            m = (Ls > lo).all(1) & (Ls < hi).all(1)
            a = float(ws[m & fis].sum()); o = float(ws[m & fos].sum())
            if a <= 0: break
            r_new = (I + a) / (U + o)
            box = (lo, hi)
            if r_new <= r + 1e-9: break
            r = r_new
        if box is None: return None
        lo, hi = box
        return dict(size=(hi - lo) / 2, shape=np.array([BOX_E, BOX_E]), R=F.R.copy(), t=F.R @ ((hi + lo) / 2))

    def _box_in_nb(self, F, u, I, U, r0=None):
        """_box_in with its per-sample work in numba (parts_nb); the same numbers."""
        u = np.ascontiguousarray(u, bool)
        ok, c0, win, wout, wcov, sub = parts_nb.box_prep(F.flat, F.ing, F.L, int(F.n[0]), int(F.n[1]), int(F.n[2]), u, self.y, self.w, bool(self.mu), FACE_MARGIN)
        if not ok: return None
        if not self.mu: wcov = 0.0
        Ls = np.ascontiguousarray(F.L[sub]); ws = self.w[sub]; fis = (~u & self.y)[sub]; fos = (~u & ~self.y)[sub]; us = u[sub]
        r = I / U if I > 0 else 0.3
        if r0 is not None: r = max(r, r0)
        box = None; order = None
        for _ in range(4):
            v, b = _best_box(win - r * wout - self.mu * wcov)
            if b is None or v <= 0: break
            x0, x1, y0, y1, z0, z1 = b
            x0 += c0[0]; x1 += c0[0]; y0 += c0[1]; y1 += c0[1]; z0 += c0[2]; z1 += c0[2]
            lo = F.lo + F.h * np.array([x0, y0, z0]); hi = F.lo + F.h * (np.array([x1, y1, z1]) + 1)
            if order is None:
                if F is self.frames[0]:              # the fixed frame: sort all its samples once, then filter (same order)
                    if getattr(F, "full", None) is None: F.full = parts_nb.full_order(F.L)
                    order, XS = parts_nb.presort_from(F.full, sub, F.L)
                else: order, XS = parts_nb.presort(Ls)
            lo = np.array(lo, float); hi = np.array(hi, float)
            parts_nb.faces_sorted(XS, parts_nb.box_values(ws, fis, fos, us, float(r), float(self.mu), order), lo, hi, 3)
            a, o = parts_nb.box_sums(Ls, ws, fis, fos, lo, hi)
            if a <= 0: break
            r_new = (I + a) / (U + o)
            box = (lo, hi)
            if r_new <= r + 1e-9: break
            r = r_new
        if box is None: return None
        lo, hi = box
        return dict(size=(hi - lo) / 2, shape=np.array([BOX_E, BOX_E]), R=F.R.copy(), t=F.R @ ((hi + lo) / 2))

    def _adaptive_frame(self, u):
        """Principal axes of the largest connected piece of the uncovered inside samples (on frame 0's grid)."""
        F = self.frames[0]; free = ~u & self.y & F.ing
        if free.sum() < 20: return None
        from scipy import ndimage
        occ = np.zeros(int(np.prod(F.n)), bool); occ[F.flat[free]] = True; occ = occ.reshape(F.n)
        lab, nl = ndimage.label(occ)
        if nl == 0: return None
        cl = lab.ravel()[F.flat[free]]; big = np.bincount(cl).argmax() if nl > 1 else 1
        Z = self.X[free][cl == big]
        if len(Z) < 20: return None
        C = np.cov((Z - Z.mean(0)).T); ev, V = np.linalg.eigh(C); V = V[:, ::-1].copy()
        if np.linalg.det(V) < 0: V[:, 2] *= -1
        return _Frame(self.X, self.y, V, self.n_cells)

    def best_new_box(self, cnt, r0=None):
        u = cnt > 0
        I = float((self.w * (u & self.y)).sum()); U = self.T + float((self.w * (u & ~self.y)).sum())
        frames = list(self.frames)
        if self.adaptive:
            Fa = self._adaptive_frame(u)
            if Fa is not None: frames.append(Fa)
        best, bp = -1.0, None
        for F in frames:
            p = self._box_in(F, u, I, U, r0)
            if p is None: continue
            v = self.J(cnt + self.mask(p))
            if v > best: best, bp = v, p
        return bp

    def greedy(self, max_parts=16, min_gain=0.01, r0=None):
        """r0: lower bound of Dinkelbach's ratio in the box search (None: the current IoU).  A high r0 makes every box
        pay more for the outside samples it covers, so precise boxes (walls of a hollow shell) beat one box over all."""
        cur = 0.0
        while len(self.parts) < max_parts:
            cnt = self.count()
            p = self.best_new_box(cnt, r0)
            if p is None: break
            m = self.mask(p); new = self.J(cnt + m)
            if new - cur < min_gain: break
            self.parts.append(p); self.masks.append(m); cur = new
        return cur

    def reswap(self, rounds=3):
        """Coordinate ascent: replace each box in turn by the best box given all the others (exact on the grid)."""
        cur = self.J(self.count())
        for _ in range(rounds):
            changed = False
            for k in range(len(self.parts)):
                cnt = self.count(skip=k)
                p = self.best_new_box(cnt, r0=WARM * self.iou_of(self.masks[k] | (cnt > 0)))
                if p is None: continue
                m = self.mask(p); v = self.J(cnt + m)
                if v > cur + 1e-6: self.parts[k], self.masks[k], cur, changed = p, m, v, True
            if not changed: break
        return cur

def fit_parts(X, y, w=None, max_parts=16, min_gain=0.01, reswap=3, n_cells=24, frames=None, adaptive=False, mu=0.0, c=0.0, r0=None):
    """-> list of parts (dicts size, shape, R, t) and the Fitter.
    Samples farther than KEEP_MARGIN outside the box of the inside samples are dropped first: no box reaches them
    (a box never extends beyond the uncovered inside samples by more than FACE_MARGIN), so they change nothing."""
    X = np.asarray(X, float); y = np.asarray(y, bool)
    if y.any():
        lo, hi = X[y].min(0) - KEEP_MARGIN, X[y].max(0) + KEEP_MARGIN
        keep = ((X > lo) & (X < hi)).all(1) | y
        X, y = X[keep], y[keep]
        if w is not None: w = np.asarray(w, float)[keep]
    f = Fitter(X, y, w, n_cells=n_cells, frames=frames, adaptive=adaptive, mu=mu, c=c)
    f.greedy(max_parts, min_gain, r0)
    if reswap: f.reswap(reswap)
    return f.parts, f


def label_prune(f, lam):
    """Parts of a Fitter removed one at a time while J = IoU (against its labelled samples) - lam * parts rises.
    -> (J, indices of the parts kept).  Used to compare two decompositions at the size the prune would leave them (d5)."""
    keep = list(range(len(f.parts)))
    cnt = np.zeros(len(f.X), np.int16)
    for m in f.masks: cnt += m
    cur = f.iou_of(cnt > 0) - lam * len(keep)
    while len(keep) > 1:
        v, j = max((f.iou_of((cnt - f.masks[j]) > 0) - lam * (len(keep) - 1), j) for j in keep)
        if v <= cur: break
        cur = v; keep.remove(j); cnt -= f.masks[j]
    return cur, keep
