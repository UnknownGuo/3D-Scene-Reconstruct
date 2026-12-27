"""Sample the actual Outdoor half-metre land grid, including its triangulation."""

import numpy as np

from ..bridge.terrain import MATERIALS
from ..candidates.topology import need
from ..delivery.surface import shared_heights, validate_surface


class Terrain:
    """Build once per site. The terrain member binds samples to the reopened Blender mesh."""

    def __init__(self, land):
        validate_surface(land)
        self.src, self.w, self.cls = (land[key] for key in ("src", "w", "cls"))
        codes = self.cls[self.src > 0]
        need(
            codes.dtype.kind in "iu" and ((codes >= 0) & (codes < len(MATERIALS))).all(),
            "invalid terrain class",
        )
        self.level = land["level"].astype("f4", copy=False)
        self.heights = shared_heights(land).astype("f4")
        self.flip = None
        if "terrain" in land:
            self.flip = self._diagonals(land["terrain"])

    def _diagonals(self, obj):
        """Record the two distinct triangles in each land cell, with bounded work buffers."""
        v, f = obj["v"], obj["f"]
        height, width = self.src.shape
        masks = np.zeros(self.src.shape, "u1")
        n = 0
        for start in range(0, len(f), 65536):
            block = slice(start, start + 65536)
            top = np.isin(obj["groups"][block], [3, 4, 5, 7])
            tri = v[f[block][top]]
            n += len(tri)
            xy = tri[:, :, :2] * 2
            grid = np.rint(xy).astype("i4")
            need(np.all(xy == grid) and np.all(np.ptp(grid, axis=1) == 1), "terrain grid mismatch")
            x, y = grid.min(1).T
            need(
                ((x >= 0) & (y >= 0) & (x < width) & (y < height)).all(),
                "terrain cell outside land",
            )
            gx, gy = grid.transpose(2, 0, 1)
            need((self.heights[gy, gx] == tri[:, :, 2]).all(), "terrain height mismatch")
            corner = gx - x[:, None] + 2 * (gy - y[:, None])
            bitset = np.bitwise_or.reduce(1 << corner, axis=1)
            need(np.isin(bitset, [7, 11, 13, 14]).all(), "invalid terrain triangle")
            np.bitwise_or.at(masks, (y, x), (15 ^ bitset).astype("u1"))
        land = self.src > 0
        # With corner id x + 2*y, the missing pairs are 1,2 or 0,3.
        need(
            n == 2 * np.count_nonzero(land)
            and np.array_equal(land, np.isin(masks, [6, 9]))
            and not masks[~land].any(),
            "incomplete or duplicate terrain triangles",
        )
        return masks == 9

    def _cell(self, uv, xy):
        x, y = xy.T
        h, w = self.src.shape
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        u, v = (uv - xy).T
        z = self.heights
        a, b, c, d = (p.astype(float) for p in (z[y, x], z[y, x + 1], z[y + 1, x], z[y + 1, x + 1]))
        # Barycentric interpolation along SW-NE or SE-NW, never bilinear.
        t = np.minimum(u, v)
        if self.flip is not None:
            t = np.where(self.flip[y, x], np.maximum(0, u + v - 1), t)
        level = (1 - u - v + t) * a + (u - t) * b + (v - t) * c + t * d
        wet = self.w[y, x] > 0
        active = inside & ((self.src[y, x] > 0) | wet)
        return np.where(active, np.where(wet, self.level[y, x], level), np.nan), active, wet, x, y

    def __call__(self, xy, side=None):
        uv = xy * 2
        cell = np.floor(uv).astype("i4")
        z = self._cell(uv, cell)[0]
        if side == "low":
            # At shores and the survey perimeter use the lowest adjacent actual surface.
            on_edge = np.abs(uv - np.rint(uv)) < 1e-10
            alternative = np.where(uv < np.rint(uv), 1, -1)
            for axes in ((0,), (1,), (0, 1)):
                keep = on_edge[:, axes].all(1)
                if not keep.any():
                    continue
                adj = cell[keep].copy()
                adj[:, axes] += alternative[keep][:, axes]
                other = self._cell(uv[keep], adj)[0]
                z[keep] = np.fmin(z[keep], other)
        return z

    def query(self, xy):
        uv = xy * 2
        z, active, wet, x, y = self._cell(uv, np.floor(uv).astype("i4"))
        code = np.where(active, np.where(wet, self.w[y, x], self.src[y, x]), 0)
        evidence = np.array(["unknown", "observed", "inferred", "observed", "placeholder"])[
            code.astype(int)
        ]
        labels = np.where(active & ~wet, self.cls[y, x], 0).astype(int)
        mat = np.asarray(MATERIALS)[labels]
        mat[wet] = "water"
        mat[~active] = "unknown"
        return {"z": z, "evidence": evidence, "mat": mat}
