"""CUDA candidate generation and scoring for the lab gripper."""

import numpy as np
import torch

from ._program_cpu import CpuKernels


class CudaKernels(CpuKernels):
    # Keep the temporary point-pose and point-plane arrays bounded.
    _POINT_POSE_PAIRS = 500_000
    _CANDIDATE_PAIRS = 3_000_000
    _PLANE_ROWS = 65_536

    def __init__(self, hand, device):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("program backend 'gpu-fast' requires an available CUDA device")
        if self.device.index is not None and self.device.index >= torch.cuda.device_count():
            raise ValueError(f"program backend 'gpu-fast' cannot use unavailable device {self.device}")
        super().__init__(hand)
        self._lo = self._tensor(self._clearance_lo)
        self._hi = self._tensor(self._clearance_hi)
        self._planes = [self._tensor(planes[:count]) for planes, count in zip(self._clearance_planes, self._open_counts)]
        self._open_hulls = [self._tensor(eq[0, :count], dtype=torch.float64)
                            for eq, count in zip(self._open, self._open_counts)]
        self._closed_hulls = [self._tensor(eq[:, :count], dtype=torch.float64)
                              for eq, count in zip(self._closed, self._closed_counts)]
        self._gaps = self._tensor(self._tip_gaps, dtype=torch.float64)
        self._advance = self._tensor(self._tip_advance, dtype=torch.float64)
        self._closing_faces = self._tensor(-hand.ADVANCE["face_half"], dtype=torch.float64)

    def _tensor(self, array, *, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=self.device)

    @staticmethod
    def _dot_axis(points, rotations, axis, *, fused=False):
        p0 = rotations[:, 0, axis, None] * points[:, 0]
        if fused:
            p01 = torch.addcmul(p0, rotations[:, 1, axis, None], points[:, 1])
            return torch.addcmul(p01, rotations[:, 2, axis, None], points[:, 2])
        return (p0 + rotations[:, 1, axis, None] * points[:, 1]) + rotations[:, 2, axis, None] * points[:, 2]

    def _chunks(self, points, rotations, translations, *, fused=False, step=None):
        points = self._tensor(points)
        rotations, translations = self._tensor(rotations), self._tensor(translations)
        if step is None:
            step = max(1, self._POINT_POSE_PAIRS // len(points))
        for start in range(0, len(rotations), step):
            part = slice(start, start + step)
            R, t = rotations[part], translations[part]
            offset = (t[:, 0:1] * R[:, 0] + t[:, 1:2] * R[:, 1]) + t[:, 2:3] * R[:, 2]
            # Explicit products keep the small point projections independent of torch's TF32 setting.
            x, y, z = [self._dot_axis(points, R, a, fused=fused) - offset[:, a:a + 1] for a in range(3)]
            yield part, R, x, y, z

    def _advance_at(self, width):
        width = width.double()
        hi = torch.searchsorted(self._gaps, width, right=True).clamp(1, len(self._gaps) - 1)
        lo = hi - 1
        slope = (self._advance[hi] - self._advance[lo]) / (self._gaps[hi] - self._gaps[lo])
        value = self._advance[lo] + slope * (width - self._gaps[lo])
        value = torch.where(width < self._gaps[0], self._advance[0], value)
        return torch.where(width >= self._gaps[-1], self._advance[-1], value).float()

    def _centre_candidates(self, x, y, z, depth, margin, pad, chunk, iters):
        pad_x, finger_y, palm_z, tip_z = map(float, self._slab)
        depth = float(np.float32(depth))
        band_z, outer_x = float(self._band_z), float(self._outer_x)
        i, j = (y.abs() < finger_y).nonzero(as_tuple=True)
        sx = torch.zeros(len(x), dtype=torch.float32, device=self.device)
        sz, advance = torch.zeros_like(sx), torch.zeros_like(sx)
        slab_x, slab_z = x[i, j], z[i, j]
        group_ids = torch.arange(len(x), device=self.device) // chunk
        moving = torch.ones((len(x) + chunk - 1) // chunk, dtype=torch.bool, device=self.device)
        for _ in range(iters):
            px, pz, dz = slab_x - sx[i], slab_z - sz[i], advance[i]
            material = (px.abs() < outer_x) & (pz > band_z + dz) & (pz < tip_z + dz)
            xmin = torch.ones_like(sx).scatter_reduce_(0, i, torch.where(material, px, 1.0), "amin")
            xmax = torch.full_like(sx, -1).scatter_reduce_(0, i, torch.where(material, px, -1.0), "amax")
            zmin = torch.ones_like(sz).scatter_reduce_(0, i, torch.where(material, pz, 1.0), "amin")
            enabled = moving[group_ids]
            found = xmax >= xmin
            updated = torch.where(found, self._advance_at(xmax - xmin), 0.0)
            advance = torch.where(enabled, updated, advance)
            dx = torch.where(found & enabled, (xmin + xmax) * 0.5, 0.0)
            dz = torch.where(found & enabled, zmin - (depth + advance), 0.0)
            sx += dx
            sz += dz
            movement = torch.zeros_like(moving, dtype=torch.float32).scatter_reduce_(0, group_ids,
                        torch.maximum(dx.abs(), dz.abs()), "amax")
            moving &= movement > self._centre_tolerance

        px, pz = x - sx[:, None], z - sz[:, None]
        ax, ay = px.abs(), y.abs()
        # The original slab selection also bounds the swept volume when the box margin exceeds the padding.
        within = (ax < pad_x) & (ay < float(np.float32(self._finger_y + margin)))
        between = within & (ay < finger_y) & (pz > palm_z) & (pz < tip_z)
        active = between.sum(1, dtype=torch.int32) >= 3
        sweep = (within & (ay < float(np.float32(self._finger_y + pad)))
                 & (pz > palm_z + advance[:, None] - pad) & (pz < tip_z + advance[:, None] + pad))
        halves = torch.where(sweep, ax, 0.0).amax(1)
        steps = torch.searchsorted(self._closing_faces, -(halves.double() + pad), right=True) - 1
        return sx, sz, advance, active, px, pz, steps.clamp(0, len(self._closing_faces) - 1)

    def _reject_hulls(self, x, y, z, active, lo, hi, planes, pad, steps=None):
        union_lo, union_hi = lo.amin(0), hi.amax(0)
        inside = (x > union_lo[:1]) & (x < union_hi[:1]) & (y > union_lo[1:2]) & (y < union_hi[1:2])
        rows, cols = (active[:, None] & inside & (z > union_lo[2:]) & (z < union_hi[2:])).nonzero(as_tuple=True)
        local = torch.stack((x[rows, cols], y[rows, cols], z[rows, cols]), dim=1)
        for piece, hull in enumerate(planes):
            candidates = (active[rows] & ((local > lo[piece]) & (local < hi[piece])).all(1)).nonzero().flatten()
            for block in candidates.split(8192):
                if not len(block):
                    continue
                poses = rows[block]
                if pad is not None:
                    xyz = local[block].double()
                    eq = hull if steps is None else hull[steps[poses]]
                    distances = ((xyz[:, :1] * eq[..., 0] + xyz[:, 1:2] * eq[..., 1])
                                 + xyz[:, 2:3] * eq[..., 2]) + eq[..., 3]
                    poses = poses[(distances <= pad).all(1)]
                active.index_fill_(0, poses, False)

    @torch.no_grad()
    def test_candidates(self, points, rotations, translations, depth, margin, hull_pad, chunk, iters):
        """Refine complete reference chunks and test every open and closed link on CUDA."""
        dtype = np.result_type(np.empty(0, np.float32), self._open_lo[0, 0])
        torch_dtype = torch.float64 if dtype == np.float64 else torch.float32
        open_lo, open_hi = [self._tensor(box, dtype=torch_dtype) for box in
                            (self._open_lo - margin, self._open_hi + margin)]
        closed_lo, closed_hi = [self._tensor(box, dtype=torch_dtype) for box in
                                (self._closed_lo - margin, self._closed_hi + margin)]
        pad = margin if hull_pad is None else hull_pad
        batch_size = chunk * max(1, self._CANDIDATE_PAIRS // (chunk * len(points)))
        shifted = torch.empty((len(rotations), 3), dtype=torch.float32, device=self.device)
        kept = torch.empty(len(rotations), dtype=torch.bool, device=self.device)
        for part, _, x, y, z in self._chunks(points, rotations, translations, step=batch_size):
            sx, sz, dz, active, x, z, steps = self._centre_candidates(x, y, z, depth, margin, pad, chunk, iters)
            self._reject_hulls(x, y, z, active, open_lo, open_hi, self._open_hulls, hull_pad)
            self._reject_hulls(x, y, z, active, closed_lo, closed_hi, self._closed_hulls, pad, steps)
            shifted[part] = torch.stack((sx, sz, dz), dim=1)
            kept[part] = active
        sx, sz, dz = shifted.cpu().numpy().T
        return sx, sz, dz, kept.cpu().numpy()

    @torch.no_grad()
    def contacts(self, points, rotations, translations, band):
        count = len(rotations)
        if not len(points) or not count:
            return np.zeros(count, np.int32), np.zeros((count, 2), np.int32)
        between = torch.empty(count, dtype=torch.int32, device=self.device)
        patches = torch.empty((count, 2), dtype=torch.int32, device=self.device)
        pad_x, finger_y, pad_z, tip_z = map(float, self._slab)
        band = float(np.float32(band))
        for part, _, x, y, z in self._chunks(points, rotations, translations):
            slab = (x.abs() < pad_x) & (y.abs() < finger_y) & (z > pad_z) & (z < tip_z)
            between[part] = slab.sum(1, dtype=torch.int32)
            xmin = torch.where(slab, x, 9.0).amin(1, keepdim=True)
            xmax = torch.where(slab, x, -9.0).amax(1, keepdim=True)
            patches[part, 0] = (slab & (x < xmin + band)).sum(1, dtype=torch.int32)
            patches[part, 1] = (slab & (x > xmax - band)).sum(1, dtype=torch.int32)
        return between.cpu().numpy(), patches.cpu().numpy()

    @torch.no_grad()
    def clearance(self, points, rotations, translations, reach):
        reach = float(np.float32(reach))
        shape = (len(rotations), len(self._planes))
        if not len(points) or not len(rotations):
            return np.full(shape, reach, np.float32)
        out = torch.full(shape, reach, dtype=torch.float32, device=self.device)
        lo, hi = self._lo - reach, self._hi + reach
        union_lo, union_hi = lo.amin(0), hi.amax(0)
        width = torch.maximum(-union_lo[0], union_hi[0])
        for part, _, x, y, z in self._chunks(points, rotations, translations):
            poses, ids = torch.nonzero((y > union_lo[1]) & (y < union_hi[1]) & (z > union_lo[2])
                                       & (z < union_hi[2]) & (x.abs() < width), as_tuple=True)
            local = torch.stack((x[poses, ids], y[poses, ids], z[poses, ids]), dim=1)
            for piece, planes in enumerate(self._planes):
                inside = ((local >= lo[piece]) & (local <= hi[piece])).all(1).nonzero().flatten()
                for rows in inside.split(self._PLANE_ROWS):
                    if not len(rows):
                        continue
                    xyz = local[rows]
                    dots = torch.addcmul(xyz[:, :1] * planes[:, 0], xyz[:, 1:2], planes[:, 1])
                    dots = torch.addcmul(dots, xyz[:, 2:3], planes[:, 2])
                    distances = (dots + planes[:, 3]).amax(1)
                    out[part, piece].scatter_reduce_(0, poses[rows], distances, "amin")
        return out.cpu().numpy()

    @torch.no_grad()
    def surface_features(self, points, normals, rotations, translations, weights, advance, finger, near, width):
        """The part-surface scoring terms, with the weight window shifted by fingertip advance."""
        out = torch.empty((len(rotations), 7 + (weights is not None)), dtype=torch.float64, device=self.device)
        if not len(rotations):
            return out.cpu().numpy()
        normals = self._tensor(normals)
        pad_z = float(self._slab[2])
        fx0, fx1, fy, fz0, tip_z = map(float, map(np.float32, finger))
        if weights is not None:
            weights, advance = self._tensor(weights), self._tensor(advance)
            nx, ny, nz0, nz1 = map(float, map(np.float32, near))

        for part, R, x, y, z in self._chunks(points, rotations, translations, fused=True):
            ax, ay = x.abs(), y.abs()
            dx = torch.maximum(fx0 - ax, ax - fx1).clamp_min(0)
            dy = (ay - fy).clamp_min(0)
            dz = torch.maximum(fz0 - z, z - tip_z).clamp_min(0)
            distance = (dx.square() + dy.square() + dz.square()).amin(1).sqrt()

            bounds = (ax < fx0) & (z > pad_z) & (z < tip_z)
            slab = bounds & (ay < fy)
            xmin = torch.where(slab, x, 9.0).amin(1, keepdim=True)
            xmax = torch.where(slab, x, -9.0).amax(1, keepdim=True)
            ymin = torch.where(bounds, y, 9.0).amin(1)
            ymax = torch.where(bounds, y, -9.0).amax(1)
            left = slab & (x < xmin + 0.003)
            right = slab & (x > xmax - 0.003)
            anx = self._dot_axis(normals, R, 0).abs()
            nl, nr = left.sum(1), right.sum(1)
            ml = (anx * left).sum(1).double() / nl.clamp_min(1)
            mr = (anx * right).sum(1).double() / nr.clamp_min(1)
            zl = torch.where(left, z, -9.0).amax(1) - torch.where(left, z, 9.0).amin(1)
            zr = torch.where(right, z, -9.0).amax(1) - torch.where(right, z, 9.0).amin(1)
            found = slab.any(1)
            out[part, 0] = distance
            out[part, 1] = torch.where(found, (xmax - xmin)[:, 0], width)
            out[part, 2] = torch.where(found, ymax - ymin, 0.0).clamp(0, 0.2)
            out[part, 3] = torch.where(found, (ml + mr) * 0.5, 0.0)
            out[part, 4] = torch.minimum(nl, nr)
            out[part, 5] = torch.where(found, torch.minimum(zl, zr).clamp(0, 0.05), 0.0)
            out[part, 6] = torch.where(found, torch.minimum(ml, mr), 0.0)
            if weights is not None:
                dz = advance[part, None]
                window = (ax < nx) & (ay < ny) & (z > nz0 + dz) & (z < nz1 + dz)
                out[part, -1] = (window * weights).sum(1).double() / window.sum(1).clamp_min(1)
        return out.cpu().numpy()
