"""Round thin walls (drum and cone lamp shades) as bent slabs (e2).

A lamp shade is an open thin wall around a vertical axis; in the complete meshes its inside is empty.  The greedy box
search covers such a ring with many flat boxes and never closes the unseen side.  A slab bent about its own z axis
into an (almost) full circle is one part that covers the whole ring, seen and unseen sides alike
(sqg6.contract: bend (kb_z, alpha_z, ...); a part may be bent up to a full circle, never closed, and its radius must be
at least its own half-height and half-thickness).

`find_rings(P)`: a robust fit (RANSAC, then least squares) of a vertical round wall to the seen points above
ZONE x the height: centre (x, z), radius r0 + s (y - ym) (a cylinder when s = 0, a cone otherwise).  Accepted when
enough of the zone's points lie on it, the seen arc is wide enough, and the wall is thin against its radius.
The wall is cut into height bands so that within a band the cone's radius varies by at most BAND_DR; each band is one
ring part (a cylinder at the band's mean radius, as thick as the wall plus that variation).
"""
import numpy as np
import pcg_nb
NB = True   # (fast-shape) fit_wall's circle search in numba with numpy's PCG64 draws (same results)
from primitive import Primitive

ZONE = 0.4          # only points above this share of the height are looked at (lampshade.SHELL_FROM)
TOL = 0.012         # inlier distance to the wall (program units: the object's largest coordinate is 0.5)
MIN_INL = 0.6       # share of the zone's points that must lie on the wall
MIN_ARC = 1.5       # the seen arc (the circle less its largest angular gap) must span at least this many times pi
MAX_REL = 0.12      # the 90% quantile of |residual| must be below this share of the radius
R_MIN, R_MAX = 0.04, 0.45
BAND_DR = 0.008     # largest change of the cone's radius within one band
MAX_BANDS = 4
MIN_ELEV, MAX_S_HIGH = 0.45, 0.02   # or a wall that starts well above the zone's floor (>= 45% of the height; a pot's wall
                    # runs on below it) and does not widen upward (tub chairs do): a shade over a wide base or arms
MAX_BELOW = 0.7     # a shade stands above a waist: the seen points in the 25% of the height below the wall lie within
                    # this share of the wall's radius from its axis (90% quantile); plant pots, tub chairs do not
HALF_T_MIN = 0.004  # smallest half-thickness of a wall
ACCEPT_ALL = False
MAX_RINGS = 6
CONE = True         # a cone wall as cone segments (cone_part) instead of stacked cylinder bands
ARC = 0.995         # share of the full circle a ring part spans (a closed loop is not allowed)


def _circle3(p):
    """circle through three 2-D points -> (centre, radius) or None."""
    (ax, ay), (bx, by), (cx, cy) = p
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12: return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d; uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    c = np.array([ux, uy]); return c, float(np.linalg.norm(p[0] - c))


def _cone_fit(Q, y, c, r, s, iters=10):
    """Gauss-Newton on (cx, cz, r0, s): distance of Q (n, 2) from c equals r + s (y - ym)."""
    ym = y.mean(); th = np.array([c[0], c[1], r, s], float)
    for _ in range(iters):
        D = Q - th[:2]; d = np.maximum(np.linalg.norm(D, axis=1), 1e-9)
        res = d - (th[2] + th[3] * (y - ym))
        J = np.c_[-D[:, 0] / d, -D[:, 1] / d, -np.ones(len(d)), -(y - ym)]
        step = np.linalg.lstsq(J, -res, rcond=None)[0]; th = th + step
        if np.abs(step).max() < 1e-7: break
    return th[:2], th[2], th[3], ym


def fit_wall(P, zone=ZONE, tol=TOL, seed=0, n_try=300):
    """-> dict(c, r0, s, ym, inl (mask over P), stats) or None."""
    P = np.asarray(P, float); y0, y1 = P[:, 1].min(), P[:, 1].max(); H = y1 - y0
    Z = np.nonzero(P[:, 1] > y0 + zone * H)[0]
    if len(Z) < 30: return None
    Q = P[Z][:, [0, 2]]; y = P[Z, 1]; rng = np.random.default_rng(seed)
    best, bi = 0, None
    if NB:                                          # (fast-shape) the same draws and circles in numba (pcg_nb)
        st = pcg_nb.get(rng); f, cx, cy, r, best = pcg_nb.ransac(np.ascontiguousarray(Q, float), st, n_try, R_MIN, R_MAX, float(tol), 0.0, 1); pcg_nb.put(rng, st)
        n_try = 0; bi = (np.array([cx, cy]), float(r)) if f else None
    for _ in range(n_try):
        cr = _circle3(Q[rng.choice(len(Q), 3, replace=False)])
        if cr is None or not (R_MIN < cr[1] < R_MAX): continue
        k = int((np.abs(np.linalg.norm(Q - cr[0], axis=1) - cr[1]) < tol).sum())
        if k > best: best, bi = k, cr
    if bi is None: return None
    c, r, s = bi[0], bi[1], 0.0; ym = y.mean()
    for _ in range(3):
        res = np.linalg.norm(Q - c, axis=1) - (r + s * (y - ym)); m = np.abs(res) < tol
        if m.sum() < 10: return None
        c, r, s, ym = _cone_fit(Q[m], y[m], c, r + s * (y[m].mean() - ym), s)
    res = np.linalg.norm(Q - c, axis=1) - (r + s * (y - ym)); m = np.abs(res) < tol
    if m.sum() < 10 or not np.all(np.isfinite([c[0], c[1], r, s])): return None
    ang = np.sort(np.arctan2(Q[m, 1] - c[1], Q[m, 0] - c[0]))
    gap = np.max(np.diff(np.r_[ang, ang[0] + 2 * np.pi])) if len(ang) > 1 else 2 * np.pi
    inl = np.zeros(len(P), bool); inl[Z[m]] = True
    rr = r + s * (y - ym); dc = np.linalg.norm(Q - c, axis=1); band = (y >= np.quantile(y[m], 0.01)) & (y <= np.quantile(y[m], 0.99))
    interior = float((band & (dc < 0.75 * rr)).sum() / max(band.sum(), 1))
    ylo_ = float(np.quantile(y[m], 0.01)); rlo = r + s * (ylo_ - ym)
    B = P[(P[:, 1] < ylo_ - 0.02 * H) & (P[:, 1] > ylo_ - 0.25 * H)]
    below = float(np.quantile(np.linalg.norm(B[:, [0, 2]] - c, axis=1), 0.9) / max(rlo, 1e-6)) if len(B) >= 5 else 0.0
    return dict(c=c, r0=r, s=s, ym=ym, inl=inl, share=m.mean(), interior=interior, nz=len(Z), below=below, elev=float((ylo_ - y0) / H), arc=(2 * np.pi - gap) / np.pi,
                q90=float(np.quantile(np.abs(res[m]), 0.9)), ylo=float(np.quantile(y[m], 0.01)), yhi=float(np.quantile(y[m], 0.99)))


def ring_part(c, r, ylo, yhi, half_t, note="e2 ring"):
    """A box-like slab bent about its z axis into an almost full circle of radius r around the vertical axis
    through c = (x, z), spanning heights ylo .. yhi."""
    x = np.array([1.0, 0.0, 0.0]); yv = np.array([0.0, 1.0, 0.0]); z = np.cross(x, yv)
    R = np.stack([x, yv, z], 1); t = np.array([c[0], 0.5 * (ylo + yhi), c[1]]) - r * x
    return Primitive(size=np.array([half_t, 0.5 * (yhi - ylo), ARC * np.pi * r]), shape=np.array([0.1, 0.1]), R=R, t=t,
                     bend=np.array([1.0 / r, 0.0, 0.0, 0.0, 0.0, 0.0]), note=note)


def find_rings(P, **kw):
    """-> (list of ring Primitives, wall fit dict) or ([], None)."""
    w = fit_wall(P, **kw)
    if w is None: return [], None
    ok = ACCEPT_ALL or (R_MIN <= w["r0"] <= R_MAX and w["share"] >= MIN_INL and w["arc"] >= MIN_ARC and w["q90"] <= MAX_REL * w["r0"] and (w["below"] < MAX_BELOW or (w["elev"] >= MIN_ELEV and w["s"] <= MAX_S_HIGH)))
    w["ok"] = ok
    if not ok: return [], w
    ylo, yhi, s = w["ylo"], w["yhi"], w["s"]; half_t = max(w["q90"], HALF_T_MIN); out = []
    rlo, rhi = w["r0"] + s * (ylo - w["ym"]), w["r0"] + s * (yhi - w["ym"])
    w["rmax"] = max(rlo, rhi) + half_t
    if CONE and abs(s) * (yhi - ylo) > BAND_DR:                             # a cone: one cone segment per piece of the wall
        A, B = np.array([rlo, ylo]), np.array([rhi, yhi]); L = float(np.linalg.norm(B - A))
        if min(rlo, rhi) < max(half_t * 1.01, R_MIN): return [], w
        ns = int(np.ceil(0.5 * L / (0.98 * min(rlo, rhi))))                  # the contract: radius >= own half-sizes
        for k in range(ns): out.append(cone_part(w["c"], A + (B - A) * k / ns, A + (B - A) * (k + 1) / ns, half_t))
    else:
        n = int(min(MAX_BANDS, max(1, np.ceil(abs(s) * (yhi - ylo) / BAND_DR))))
        edges = np.linspace(ylo, yhi, n + 1)
        for i in range(n):
            a, b = edges[i], edges[i + 1]; rm = w["r0"] + s * (0.5 * (a + b) - w["ym"])
            ht = half_t + 0.5 * abs(s) * (b - a)
            if rm < ht * 1.01 or rm < R_MIN: return [], w                   # the contract: radius >= own half-sizes
            ns = int(np.ceil(0.5 * (b - a) / (0.98 * rm)))                  # ... and >= own half-height: split tall bands
            for k in range(ns): out.append(ring_part(w["c"], rm, a + (b - a) * k / ns, a + (b - a) * (k + 1) / ns, ht))
    if len(out) > MAX_RINGS: return [], w
    return out, w


def cone_part(c, A, B, ht, note="e2 ring"):
    """A box-like slab along the meridian segment A -> B (each (distance to the axis, height)), bent about its z axis into
    an almost full circle around the vertical axis through c = (x, z): a conical wall (e3's construction 1120-042518-203,
    with the slope's sign as in 1120-043708-883).  A vertical segment gives ring_part's cylinder."""
    rm = 0.5 * (A[0] + B[0]); ym = 0.5 * (A[1] + B[1]); v = B - A; L = float(np.linalg.norm(v))
    phi = np.arctan2(-v[0], v[1])                     # local 'radial' points toward the axis, v[0] is the change of distance from it
    radial = np.array([1.0, 0, 0]); up = np.array([0, 1.0, 0]); z = np.cross(radial, up)
    yp = np.sin(phi) * radial + np.cos(phi) * up; xp = np.cos(phi) * radial - np.sin(phi) * up
    R = np.stack([xp, yp, z], 1); t = np.array([c[0], ym, c[1]]) - rm * radial
    return Primitive(size=np.array([ht, max(0.5 * L, ht), ARC * np.pi * rm]), shape=np.array([0.1, 0.1]), R=R, t=t,
                     bend=np.array([1.0 / rm, phi, 0, 0, 0, 0]), note=note)


class Zone:
    """The space the ring parts stand for: within `pad` of the wall's cylinder of radius (outer radius + pad), between
    the lowest and the highest ring's ends (each grown by pad).  zone(X) -> bool."""
    def __init__(self, rs, w, pad=0.03):
        self.c = np.asarray(w["c"], float); self.rmax = w["rmax"] + pad; self.ylo = w["ylo"] - pad; self.yhi = w["yhi"] + pad

    def __call__(self, X):
        X = np.asarray(X, float)
        return (np.linalg.norm(X[:, [0, 2]] - self.c, axis=1) < self.rmax) & (X[:, 1] > self.ylo) & (X[:, 1] < self.yhi)


class Without:
    """label outside the ring zone, nothing inside it (the ring parts stand for it); .grid like the labellers."""
    def __init__(self, label, zone):
        self.label, self.zone = label, zone
        ins, o, h = label.grid; n = ins.shape[0]
        g = o + h * np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self.grid = (ins & ~zone(g).reshape(ins.shape), o, h)

    def __call__(self, X):
        return self.label(X) & ~self.zone(X)
