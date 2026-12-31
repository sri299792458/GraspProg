"""Compiled candidate and scoring operations for the lab grasp program."""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic


@njit(cache=True, inline="always")
def _inside_box(x, y, z, lo, hi):
    return lo[0] < x < hi[0] and lo[1] < y < hi[1] and lo[2] < z < hi[2]


@njit(cache=True, nogil=True)
def _reject_collisions(x, y, z, active, lo, hi, union_lo, union_hi, planes, counts, steps, use_planes, padding):
    for pose in range(len(active)):
        if not active[pose]:
            continue
        step = steps[pose]
        for point in range(x.shape[1]):
            px, py, pz = x[pose, point], y[pose, point], z[pose, point]
            if not _inside_box(px, py, pz, union_lo, union_hi):
                continue
            for piece in range(len(counts)):
                if not _inside_box(px, py, pz, lo[piece], hi[piece]):
                    continue
                if use_planes:
                    eq = planes[piece, step]
                    for i in range(counts[piece]):
                        a, b, c, d = eq[i]
                        distance = (a * px + b * py) + c * pz + d
                        if not distance <= padding:
                            break
                    else:
                        active[pose] = False
                else:
                    active[pose] = False
                if not active[pose]:
                    break
            if not active[pose]:
                break


@njit(cache=True, inline="always")
def _tip_advance(width, gaps, advances):
    i = np.searchsorted(gaps, np.float64(width), side="right")
    if i == 0:
        return np.float32(advances[0])
    if i == len(gaps):
        return np.float32(advances[-1])
    low, high = i - 1, i
    slope = (advances[high] - advances[low]) / (gaps[high] - gaps[low])
    return np.float32(advances[low] + slope * (np.float64(width) - gaps[low]))


@njit(cache=True, nogil=True)
def _centre_lab(x, y, z, pad_x, finger_y, palm_z, tip_z, outer_x, band_z, depth, y_limit, sweep_y, pad, iters, tolerance,
                gaps, advances):
    """Centre a chunk using the lab linkage's measured fingertip advance curve."""
    poses, points = x.shape
    indices = np.empty((poses, points), np.int32)
    counts = np.zeros(poses, np.int32)
    zero, one = np.float32(0), np.float32(1)
    for k in range(poses):
        for p in range(points):
            if abs(y[k, p]) < finger_y:
                indices[k, counts[k]] = p
                counts[k] += 1
    sx, sz, dz = np.zeros(poses, np.float32), np.zeros(poses, np.float32), np.zeros(poses, np.float32)
    for _ in range(iters):
        movement = zero
        for k in range(poses):
            xmin, xmax, zmin = one, -one, one
            zlo, zhi = band_z + dz[k], tip_z + dz[k]
            for i in range(counts[k]):
                p = indices[k, i]
                px, pz = x[k, p] - sx[k], z[k, p] - sz[k]
                if abs(px) < outer_x and zlo < pz < zhi:
                    xmin, xmax, zmin = min(xmin, px), max(xmax, px), min(zmin, pz)
            if xmax < xmin:
                dz[k] = zero
                continue
            dz[k] = _tip_advance(xmax - xmin, gaps, advances)
            dx = (xmin + xmax) * np.float32(0.5)
            dp = zmin - (depth + dz[k])
            sx[k] += dx
            sz[k] += dp
            movement = max(movement, abs(dx), abs(dp))
        # The reference stops refinement for the chunk as a whole.
        if movement <= tolerance:
            break

    active = np.zeros(poses, np.bool_)
    halves = np.zeros(poses, np.float32)
    for k in range(poses):
        count = 0
        zlo, zhi = palm_z + dz[k] - pad, tip_z + dz[k] + pad
        for p in range(points):
            ay = abs(y[k, p])
            if not ay < y_limit:
                continue
            ax, pz = abs(x[k, p] - sx[k]), z[k, p] - sz[k]
            if ax < pad_x:
                if ay < finger_y and palm_z < pz < tip_z:
                    count += 1
                if ay < sweep_y and zlo < pz < zhi:
                    halves[k] = max(halves[k], ax)
        active[k] = count >= 3
    return sx, sz, dz, active, halves


@njit(cache=True, nogil=True)
def _contacts(x, y, z, pad_x, finger_y, pad_z, tip_z, band):
    between = np.zeros(len(x), np.int32)
    patches = np.zeros((len(x), 2), np.int32)
    material = np.empty(x.shape[1], np.float32)
    for pose in range(len(x)):
        n = 0
        low, high = np.float32(9), np.float32(-9)
        for point in range(x.shape[1]):
            px = x[pose, point]
            if abs(y[pose, point]) < finger_y and abs(px) < pad_x and pad_z < z[pose, point] < tip_z:
                material[n] = px
                n += 1
                low, high = min(low, px), max(high, px)
        between[pose] = n
        for point in range(n):
            patches[pose, 0] += material[point] < low + band
            patches[pose, 1] += material[point] > high - band
    return between, patches


@intrinsic
def _fma32(typing_context, a, b, c):
    # The Franka fast kernel uses the same fused multiply-add as OpenBLAS's matrix product.
    signature = types.float32(types.float32, types.float32, types.float32)
    return signature, lambda context, builder, signature, args: builder.fma(*args)


@njit(cache=True, inline="always")
def _hull_distance(x, y, z, planes, count, best_so_far, fused):
    distance = np.float32(-np.inf)
    for i in range(count):
        a, b, c, d = planes[i]
        if fused:
            offset = _fma32(z, c, _fma32(y, b, x * a))
        else:
            offset = (x * a + y * b) + z * c
        distance = max(distance, offset + d)
        if distance >= best_so_far:
            break
    return distance


@njit(cache=True, nogil=True)
def _clearance(x, y, z, reach, lo, hi, union_lo, union_hi, planes, counts):
    out = np.full((len(x), len(counts)), reach, np.float32)
    pairs = np.zeros(len(counts), np.int64)
    first_pose = np.zeros(len(counts), np.int64)
    first_point = np.zeros(len(counts), np.int64)
    for pose in range(len(x)):
        for point in range(x.shape[1]):
            px, py, pz = x[pose, point], y[pose, point], z[pose, point]
            if not (union_lo[1] < py < union_hi[1] and union_lo[2] < pz < union_hi[2]
                    and abs(px) < max(-union_lo[0], union_hi[0])):
                continue
            for piece in range(len(counts)):
                if (lo[piece, 0] <= px <= hi[piece, 0] and lo[piece, 1] <= py <= hi[piece, 1]
                        and lo[piece, 2] <= pz <= hi[piece, 2]):
                    if pairs[piece] == 0:
                        first_pose[piece], first_point[piece] = pose, point
                    pairs[piece] += 1
                    best = out[pose, piece]
                    distance = _hull_distance(px, py, pz, planes[piece], counts[piece], best, True)
                    out[pose, piece] = min(best, distance)
    for piece in range(len(counts)):
        if pairs[piece] == 1:
            # NumPy uses a matrix-vector product for a single point in the chunk.
            k, i = first_pose[piece], first_point[piece]
            distance = _hull_distance(x[k, i], y[k, i], z[k, i], planes[piece], counts[piece], reach, False)
            out[k, piece] = min(reach, distance)
    return out


@njit(cache=True, nogil=True)
def _widen_far(t, score, taken, nearest, slots, mu, cap, radius):
    out = np.empty(slots, np.int64)
    count = 0
    while count < slots:
        best, idx = -np.inf, -1
        for i in range(len(t)):
            if not taken[i] and nearest[i] > radius:
                value = score[i] + mu * min(nearest[i], cap) / cap
                if value > best:
                    best, idx = value, i
        if idx == -1 or not np.isfinite(best):
            break
        out[count] = idx
        count += 1
        taken[idx] = True
        for i in range(len(t)):
            x, y, z = t[i, 0] - t[idx, 0], t[i, 1] - t[idx, 1], t[i, 2] - t[idx, 2]
            nearest[i] = min(nearest[i], np.sqrt((x * x + y * y) + z * z))
    return out[:count]


def _pack_planes(pieces):
    counts = np.array([piece.shape[1] for piece in pieces], dtype=np.int64)
    packed = np.zeros((len(pieces), pieces[0].shape[0], counts.max(), 4))
    for i, (piece, count) in enumerate(zip(pieces, counts)):
        packed[i, :, :count] = piece
    return packed, counts


def _reject(x, y, z, active, lo, hi, planes, counts, steps, margin, padding):
    # Match the scalar bound comparisons in the NumPy implementation, including NumPy 2 promotion.
    dtype = np.result_type(x, lo[0, 0])
    use_planes = padding is not None
    lo, hi = (lo - margin).astype(dtype), (hi + margin).astype(dtype)
    _reject_collisions(x, y, z, active, lo, hi, lo.min(0), hi.max(0), planes, counts, steps,
                       use_planes, padding if use_planes else 0.0)


class CpuKernels:
    widen_far = staticmethod(_widen_far)

    def __init__(self, hand):
        self._open_lo, self._open_hi = np.array([p["box"] for p in hand.PIECES]).transpose(1, 0, 2)
        self._open, self._open_counts = _pack_planes([p["eq"][None] for p in hand.PIECES])
        self._closed_lo = np.array([p["lo"] for p in hand.CLOSED])
        self._closed_hi = np.array([p["hi"] for p in hand.CLOSED])
        self._closed, self._closed_counts = _pack_planes([p["EQ"] for p in hand.CLOSED])
        self._clearance_lo = np.array([p["lo"] for p in hand.PIECES], np.float32)
        self._clearance_hi = np.array([p["hi"] for p in hand.PIECES], np.float32)
        self._clearance_planes = np.ascontiguousarray(self._open[:, 0], dtype=np.float32)
        self._slab = tuple(np.float32(v) for v in (hand.PAD_X, hand.FING_Y, hand.PAD_Z0, hand.TIP_Z))
        self._finger_y = hand.FING_Y
        self._outer_x, self._band_z = np.float32(hand.FING_OUT), np.float32(hand.BAND_Z0)
        self._tip_gaps = np.ascontiguousarray(hand.ADVANCE["gap"][::-1])
        self._tip_advance = np.ascontiguousarray(hand.ADVANCE["dz"][::-1])
        self._centre_tolerance = hand.CENTRE_TOL

    def centre(self, x, y, z, depth, margin, padding, iters):
        return _centre_lab(x, y, z, *self._slab, self._outer_x, self._band_z, np.float32(depth),
                           np.float32(self._finger_y + margin), np.float32(self._finger_y + padding),
                           np.float32(padding), iters,
                           self._centre_tolerance, self._tip_gaps, self._tip_advance)

    def reject_open(self, x, y, z, active, margin, padding):
        _reject(x, y, z, active, self._open_lo, self._open_hi, self._open, self._open_counts,
                np.zeros(len(x), np.int64), margin, padding)

    def reject_closed(self, x, y, z, active, margin, padding, steps):
        _reject(x, y, z, active, self._closed_lo, self._closed_hi, self._closed, self._closed_counts,
                steps, margin, padding)

    def contacts(self, points, rotations, translations, band, chunk=256):
        between = np.zeros(len(rotations), np.int32)
        patches = np.zeros((len(rotations), 2), np.int32)
        points = points.astype(np.float32).T
        for start in range(0, len(rotations), chunk):
            part = slice(start, start + chunk)
            R, t = rotations[part].astype(np.float32), translations[part].astype(np.float32)
            offset = np.einsum("ki,kij->kj", t, R)
            x, y, z = [R[:, :, a] @ points - offset[:, a:a + 1] for a in range(3)]
            between[part], patches[part] = _contacts(x, y, z, *self._slab, np.float32(band))
        return between, patches

    def clearance(self, points, rotations, translations, reach, chunk=512):
        reach = np.float32(reach)
        out = np.full((len(rotations), len(self._open_counts)), reach, np.float32)
        points = np.asarray(points, np.float32)
        lo, hi = self._clearance_lo - reach, self._clearance_hi + reach
        union_lo, union_hi = lo.min(0), hi.max(0)
        for start in range(0, len(rotations), chunk):
            part = slice(start, start + chunk)
            R, t = rotations[part].astype(np.float32), translations[part].astype(np.float32)
            offset = np.einsum("ki,kij->kj", t, R)
            x, y, z = [np.ascontiguousarray((points @ R[:, :, a].T).T - offset[:, a:a + 1]) for a in range(3)]
            out[part] = _clearance(x, y, z, reach, lo, hi, union_lo, union_hi, self._clearance_planes, self._open_counts)
        return out
