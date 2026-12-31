"""(fast-shape) numba kernels for the voxel-ray steps of visibility.py and sightline.py.  Same results as the numpy
code they replace (booleans and integers are exact; the one float sum is done with numpy's own rounding):
  blocked(occ, d)          = visibility.blocked: any occ[v + k d], k >= 1, inside the grid (a scan along each ray
                             instead of the doubling; the ray never re-enters the box, so both see the same voxels);
  add_blocked(sc, occ, d, w): sc += w * blocked(occ, d) with sc float32 (numpy: float32(float64(sc) + w * b));
  ray_first(A, steps, pw)  = sightline.ray_first: the same doubling (min-plus over the same rounded steps)."""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _blocked(occ, d0, d1, d2, out):
    n0, n1, n2 = occ.shape
    k0 = max(0, -d2); k1 = n2 - max(0, d2)            # k with k + d2 inside the grid
    # visit v after v + d: along an axis with d > 0 go downwards, with d < 0 upwards
    for a in range(n0):
        i = n0 - 1 - a if d0 > 0 else a
        i2 = i + d0
        for b in range(n1):
            j = n1 - 1 - b if d1 > 0 else b
            j2 = j + d1
            o = out[i, j]
            if not (0 <= i2 < n0 and 0 <= j2 < n1) or k1 <= k0:
                for k in range(n2): o[k] = False
                continue
            for k in range(0, k0): o[k] = False
            for k in range(k1, n2): o[k] = False
            src = occ[i2, j2]; prv = out[i2, j2]
            if d0 == 0 and d1 == 0:                    # along the row itself: a serial scan
                if d2 > 0:
                    for k in range(k1 - 1, k0 - 1, -1): o[k] = src[k + d2] or o[k + d2]
                else:
                    for k in range(k0, k1): o[k] = src[k + d2] or o[k + d2]
            else:
                for k in range(k0, k1): o[k] = src[k + d2] | prv[k + d2]


@nb.njit(cache=True)
def blocked(occ, d0, d1, d2):
    out = np.empty(occ.shape, np.bool_); _blocked(occ, d0, d1, d2, out); return out


@nb.njit(cache=True)
def add_blocked(sc, occ, D, w):
    """for each direction D[q] with w[q] != 0: sc = float32(float64(sc) + w[q] * blocked(occ, D[q]))."""
    buf = np.empty(occ.shape, np.bool_)
    n0, n1, n2 = occ.shape
    for q in range(D.shape[0]):
        if w[q] == 0: continue
        _blocked(occ, D[q, 0], D[q, 1], D[q, 2], buf); wq = w[q]
        for i in range(n0):
            for j in range(n1):
                for k in range(n2):
                    sc[i, j, k] = np.float32(np.float64(sc[i, j, k]) + wq * (1.0 if buf[i, j, k] else 0.0))


@nb.njit(cache=True)
def ray_first(A, steps, big):
    """steps (J, 4): (s0, s1, s2, 2**j).  Dm = where(A, 0, big); per step Dm = min(Dm, shift(Dm, s, big) + 2**j)."""
    n0, n1, n2 = A.shape
    D = np.empty(A.shape, np.int32); E = np.empty(A.shape, np.int32)
    for i in range(n0):
        for j in range(n1):
            for k in range(n2): D[i, j, k] = 0 if A[i, j, k] else big
    for q in range(steps.shape[0]):
        s0 = steps[q, 0]; s1 = steps[q, 1]; s2 = steps[q, 2]; p = np.int32(steps[q, 3])
        for i in range(n0):
            i2 = i + s0
            for j in range(n1):
                j2 = j + s1
                for k in range(n2):
                    k2 = k + s2
                    v = D[i2, j2, k2] if (0 <= i2 < n0 and 0 <= j2 < n1 and 0 <= k2 < n2) else np.int32(big)
                    v = np.int32(v + p); c = D[i, j, k]
                    E[i, j, k] = v if v < c else c
        D, E = E, D
    return D


@nb.njit(cache=True)
def escape_votes(P, block, LO, h, G, D, ts, chunk):
    """sightline.escape_votes: per direction, march each point's ray in chunks of `chunk` samples until it is blocked
    or has left the grid; ev += d for the rays that escape.  Same cells (floor((P + t d - LO) / h)), same stops."""
    N = P.shape[0]; ev = np.zeros((N, 3)); nt = ts.shape[0]
    for q in range(D.shape[0]):
        d0 = D[q, 0]; d1 = D[q, 1]; d2 = D[q, 2]
        for i in range(N):
            hit = False; was_in = False
            for k in range(0, nt, chunk):
                hh = False; anyin = False; lastin = False
                for s in range(k, min(k + chunk, nt)):
                    t = ts[s]
                    c0 = int(np.floor((P[i, 0] + t * d0 - LO) / h)); c1 = int(np.floor((P[i, 1] + t * d1 - LO) / h)); c2 = int(np.floor((P[i, 2] + t * d2 - LO) / h))
                    inb = 0 <= c0 < G and 0 <= c1 < G and 0 <= c2 < G
                    if inb:
                        anyin = True
                        if block[c0, c1, c2]: hh = True
                    lastin = inb
                hit = hh; was_in = was_in or anyin
                if hit or not (lastin or not was_in): break
            f = 0.0 if hit else 1.0
            ev[i, 0] = ev[i, 0] + f * d0; ev[i, 1] = ev[i, 1] + f * d1; ev[i, 2] = ev[i, 2] + f * d2
    return ev


@nb.njit(cache=True)
def tree_signs(order, pred, n, sgn):
    """sightline.orient's walk: sgn[root] = 1, then sgn[v] = sgn[pred[v]] * (1 if n[v] . n[pred[v]] >= 0 else -1)
    in BFS order (the dot of two 3-vectors as numpy's: (a0 b0 + a1 b1) + a2 b2)."""
    sgn[order[0]] = 1.0
    for q in range(1, order.shape[0]):
        v = order[q]; p = pred[v]
        dt = (n[v, 0] * n[p, 0] + n[v, 1] * n[p, 1]) + n[v, 2] * n[p, 2]
        sgn[v] = sgn[p] * (1.0 if dt >= 0 else -1.0)


from numba.extending import intrinsic
from numba.core import types as _t
from numba.core import cgutils as _cg
from llvmlite import ir as _ir


@intrinsic
def _ctz(typingctx, x):
    """count of trailing zero bits of a nonzero uint64 (llvm.cttz)."""
    sig = _t.int64(_t.uint64)
    def codegen(context, builder, signature, args):
        i64 = _ir.IntType(64); f = _cg.get_or_insert_function(builder.module, _ir.FunctionType(i64, [i64, _ir.IntType(1)]), "llvm.cttz.i64")
        return builder.call(f, [args[0], _ir.Constant(_ir.IntType(1), 1)])
    return sig, codegen


@nb.njit(cache=True, inline="always")
def _sh(x, d):
    """bit k of the result = bit k + d of x (0 beyond the 64 bits)."""
    if d == 0: return x
    if d >= 64 or d <= -64: return np.uint64(0)
    if d > 0: return x >> np.uint64(d)
    return x << np.uint64(-d)


@nb.njit(cache=True)
def add_blocked_bits(sc, occ, D, w):
    """add_blocked for a grid whose last axis has 64 cells: each row of 64 voxels is one 64-bit word, so the ray scan is
    one word operation per row (rows visited after the row they look into; along the row itself the OR is doubled), and
    sc is touched only at the blocked voxels, in direction order (adding 0.0 then rounding to float32 leaves sc as it
    is, so skipping the unblocked ones changes nothing).  Same numbers as add_blocked."""
    n0, n1, n2 = occ.shape
    O = np.zeros((n0, n1), np.uint64); R = np.zeros((n0, n1), np.uint64)
    for i in range(n0):
        for j in range(n1):
            x = np.uint64(0)
            for k in range(n2):
                if occ[i, j, k]: x |= np.uint64(1) << np.uint64(k)
            O[i, j] = x
    for q in range(D.shape[0]):
        if w[q] == 0: continue
        d0 = D[q, 0]; d1 = D[q, 1]; d2 = D[q, 2]; wq = w[q]
        if d0 == 0 and d1 == 0:
            for i in range(n0):
                for j in range(n1):
                    acc = _sh(O[i, j], d2); s = d2
                    while -64 < s < 64:
                        acc |= _sh(acc, s); s *= 2
                    R[i, j] = acc
        else:
            for a in range(n0):
                i = n0 - 1 - a if d0 > 0 else a
                i2 = i + d0
                for b in range(n1):
                    j = n1 - 1 - b if d1 > 0 else b
                    j2 = j + d1
                    if 0 <= i2 < n0 and 0 <= j2 < n1: R[i, j] = _sh(O[i2, j2] | R[i2, j2], d2)
                    else: R[i, j] = np.uint64(0)
        for i in range(n0):
            for j in range(n1):
                m = R[i, j]
                while m != np.uint64(0):
                    k = _ctz(m)
                    sc[i, j, k] = np.float32(np.float64(sc[i, j, k]) + wq)
                    m &= m - np.uint64(1)


@nb.njit(cache=True)
def map_linear(sc, X, o, h):
    """ndimage.map_coordinates(sc, ((X - o) / h).T, order=1, mode="constant", cval=0) for a float32 grid sc: 0 for a
    point outside [0, n - 1] on any axis, else the sum over the 8 corners in C order of ((value w_x) w_y) w_z with
    w = (1 - t, t), corners beyond the grid 0; float32 result (scipy's output takes the input's type)."""
    n0, n1, n2 = sc.shape; m = X.shape[0]; out = np.empty(m, np.float32)
    for i in range(m):
        x = (X[i, 0] - o[0]) / h; y = (X[i, 1] - o[1]) / h; z = (X[i, 2] - o[2]) / h
        if not (x >= 0.0 and x <= n0 - 1 and y >= 0.0 and y <= n1 - 1 and z >= 0.0 and z <= n2 - 1):
            out[i] = np.float32(0.0); continue
        fx = np.floor(x); fy = np.floor(y); fz = np.floor(z); tx = x - fx; ty = y - fy; tz = z - fz
        ix = int(fx); iy = int(fy); iz = int(fz); t = 0.0
        for a in range(2):
            wa = 1.0 - tx if a == 0 else tx; xi = ix + a
            for b in range(2):
                wb = 1.0 - ty if b == 0 else ty; yi = iy + b
                for c in range(2):
                    wc = 1.0 - tz if c == 0 else tz; zi = iz + c
                    v = np.float64(sc[xi, yi, zi]) if (xi < n0 and yi < n1 and zi < n2) else 0.0
                    t += ((v * wa) * wb) * wc
        out[i] = np.float32(t)
    return out


@nb.njit(cache=True)
def _mark(cells, sel, G):
    A = np.zeros((G, G, G), np.bool_)
    for p in range(cells.shape[0]):
        if sel[p]:
            for q in range(cells.shape[1]): A[cells[p, q, 0], cells[p, q, 1], cells[p, q, 2]] = True
    return A


@nb.njit(cache=True)
def enclosure_step(cells, fb, ff, steps, big, B, F):
    """one direction of sightline.enclosure: first-hit distances to the back-facing and to the front-facing points'
    cells (ray_first), then B += (dB < big) & (dB < dF), F += (dF < big) & (dF <= dB)."""
    G = B.shape[0]
    dB = ray_first(_mark(cells, fb, G), steps, big); dF = ray_first(_mark(cells, ff, G), steps, big)
    for i in range(G):
        for j in range(G):
            for k in range(G):
                b = dB[i, j, k]; f = dF[i, j, k]
                if b < big and b < f: B[i, j, k] += 1
                if f < big and f <= b: F[i, j, k] += 1
