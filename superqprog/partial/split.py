"""Split the largest box-like part in two along its vertical axis (d2).

The complete meshes of upholstered furniture are several closed shells (base box, seat cushion, back cushions), and the
scorer's complete-surface points lie on all of them, interior faces included (board 1119-224045-882).  A solid filled
by one big part has no surface near those interior faces.  Splitting the largest part at half its height into two
touching parts (base + top) puts a face there: on dev, sofa Chamfer 0.058 -> 0.049, bed 0.073 -> 0.058.
Only box-like parts are split (largest exponent < BOXY): a rounded part split in two leaves gaps.
"""
import numpy as np

BOXY = 0.2          # split only parts whose exponents are all below this (rounded parts change shape when split)
SHARE = 0.5         # split height, as a share of the part's height (from the bottom)


def split_largest(S, boxy=BOXY, f=SHARE, min_vol_share=0.0, margin=0.0):
    """S: dict t, R, a, e (K parts).  -> (new S, index of the split part or -1).  The split part keeps its index (lower
    piece); the upper piece is appended.  Each piece reaches `margin` x the part's half-height past the cut, so the
    rounded ends at the cut leave no gap (a little overlap instead)."""
    a, e = S["a"], S["e"]; vol = a.prod(1)
    j = int(np.argmax(vol))
    if e[j].max() >= boxy or vol[j] < min_vol_share * vol.sum(): return S, -1
    R = S["R"][j]; k = int(np.argmax(np.abs(R[1, :]))); ax = R[:, k] * np.sign(R[1, k])
    tk = S["k"][j] if "k" in S else np.zeros(2)
    if np.abs(tk).max() > 0.02 and k != 2: return S, -1          # e1: a part tapered along another axis is not cut
    m = margin * a[j][k]
    lo = a[j].copy(); lo[k] = f * a[j][k] + m / 2; hi = a[j].copy(); hi[k] = (1 - f) * a[j][k] + m / 2
    tl = S["t"][j] - ((1 - f) * a[j][k] - m / 2) * ax; th = S["t"][j] + (f * a[j][k] - m / 2) * ax
    out = {key: np.concatenate([v, v[j:j + 1]]) for key, v in S.items()}
    out["a"][j] = lo; out["t"][j] = tl; out["a"][-1] = hi; out["t"][-1] = th
    if np.abs(tk).max() > 0.02:                       # e1: cut along the taper axis: each piece gets the width profile it had
        s = np.sign(R[1, 2]); h = a[j][2]
        for i, piece in ((j, lo), (len(out["t"]) - 1, hi)):
            zc = float((out["t"][i] - S["t"][j]) @ R[:, 2])            # piece centre along the part's own z
            g = 1 + tk * zc / h; out["a"][i][:2] = a[j][:2] * g; out["k"][i] = tk * piece[2] / (h * g)
    return out, j
