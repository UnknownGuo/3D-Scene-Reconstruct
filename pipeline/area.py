#!/usr/bin/env python3
"""Visible 3D surface area from a depth map; unknown when depth coverage is poor."""
import numpy as np


def unproject(depth, K):
    H, W = depth.shape
    fx, fy, cx, cy = [float(v) for v in K[:4]]
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    x = (u + 0.5 - cx) / fx * z
    y = (v + 0.5 - cy) / fy * z
    return np.stack([x, y, z], axis=-1)


def visible_surface_area_m2(mask, depth, K):
    mask = np.asarray(mask, bool)
    depth = np.asarray(depth, np.float64)
    valid = mask & np.isfinite(depth) & (depth > 0)
    total = int(mask.sum())
    if total == 0:
        return {"area_m2": 0.0, "status": "empty", "depth_coverage": 0.0,
                "truncation": "empty"}
    coverage = float(valid.sum()) / total
    truncation = "touches_border" if (mask[0, :].any() or mask[-1, :].any()
                                      or mask[:, 0].any() or mask[:, -1].any()) else "inside"
    if coverage < 0.5:
        return {"area_m2": None, "status": "unknown", "depth_coverage": round(coverage, 4),
                "truncation": truncation}
    P = unproject(np.where(valid, depth, 0.0), K)
    # triangles on the pixel grid where all four corners are valid
    v00 = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:]
    v10 = valid[1:, :-1] & valid[1:, 1:] & valid[:-1, 1:]
    a = P[:-1, :-1]; b = P[1:, :-1]; c = P[:-1, 1:]; d = P[1:, 1:]
    area1 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=-1)
    area2 = 0.5 * np.linalg.norm(np.cross(d - b, c - b), axis=-1)
    area = float(area1[v00].sum() + area2[v10].sum())
    return {"area_m2": round(area, 4), "status": "ok", "depth_coverage": round(coverage, 4),
            "truncation": truncation}
