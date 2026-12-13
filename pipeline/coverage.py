#!/usr/bin/env python3
"""T06: camera-ground coverage, core AOI and train frame selection.

Ground footprint is estimated from a sampled image grid, not from a bounding
box.  A cell is effective only with >=3 train views from >=2 azimuth sectors.
The core rectangle is frozen before looking at the result.
"""
import csv
import json
import math
import os

import cv2
import numpy as np

from colmap_io import K_from_camera, qvec2rotmat

CORE = {"x0": 217.3, "x1": 417.3, "y0": -161.6, "y1": 138.4}
E_MIN_VIEWS = 3
E_MIN_DIRS = 2


def core_mask(xx, yy):
    return (xx >= CORE["x0"]) & (xx <= CORE["x1"]) & (yy >= CORE["y0"]) & (yy <= CORE["y1"])


def camera_footprint(model, image, ground_z=0.0, samples=9):
    cam = model.camera_for_image(image)
    K = K_from_camera(cam)
    R, t, C = model.pose(image)
    us = np.linspace(0, cam["width"] - 1, samples)
    vs = np.linspace(0, cam["height"] - 1, samples)
    pts = []
    for v in vs:
        for u in us:
            d = np.array([(u - K[0, 2]) / K[0, 0],
                          (v - K[1, 2]) / K[1, 1], 1.0])
            dw = d @ R
            if abs(dw[2]) < 1e-9:
                continue
            s = (ground_z - C[2]) / dw[2]
            if s <= 0:
                continue
            p = C + s * dw
            pts.append([p[0], p[1]])
    if len(pts) < 3:
        return None
    hull = cv2.convexHull(np.asarray(pts, np.float32))
    return hull.reshape(-1, 2)


def azimuth_bin(forward_xy, nbins=8):
    a = math.atan2(float(forward_xy[1]), float(forward_xy[0])) % (2 * math.pi)
    return int(a / (2 * math.pi / nbins)) % nbins


def rasterize(poly, x0, y0, step, shape):
    m = np.zeros(shape, np.uint8)
    if poly is None:
        return m
    q = ((poly - np.array([x0, y0])) / step).astype(np.int32)
    cv2.fillPoly(m, [q], 1)
    return m


def analyze(model, frames, manifest_by_gi, out_dir, ground_z=0.0, step=2.0):
    """frames: list of dicts with global_index/filename/image_id/split/region."""
    os.makedirs(out_dir, exist_ok=True)
    xs = [float(manifest_by_gi[r["global_index"]]["x"]) for r in frames]
    ys = [float(manifest_by_gi[r["global_index"]]["y"]) for r in frames]
    x0 = min(min(xs) - 60, CORE["x0"] - 20)
    x1 = max(max(xs) + 60, CORE["x1"] + 20)
    y0 = min(min(ys) - 60, CORE["y0"] - 20)
    y1 = max(max(ys) + 60, CORE["y1"] + 20)
    nx = int(math.ceil((x1 - x0) / step))
    ny = int(math.ceil((y1 - y0) / step))
    xx, yy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * step,
                         y0 + (np.arange(ny) + 0.5) * step)
    cell_core = core_mask(xx, yy)

    count = np.zeros((ny, nx), np.uint16)
    dirs = np.zeros((ny, nx), np.uint8)
    rows = []
    for fr in frames:
        if fr["split"] != "train":
            continue
        image = model.images[fr["image_id"]]
        poly = camera_footprint(model, image, ground_z=ground_z)
        if poly is None:
            rows.append({**fr, "footprint_m2": 0.0, "in_core": 0,
                         "in_E": 0, "azimuth_bin": -1})
            continue
        mask = rasterize(poly, x0, y0, step, (ny, nx))
        area = float(mask.sum()) * step * step
        _, _, C = model.pose(image)
        R = model.pose(image)[0]
        fwd = R[2, :2]
        if np.linalg.norm(fwd) < 1e-6:  # nadir: use camera yaw (local x axis)
            fwd = R[0, :2]
        ab = azimuth_bin(fwd)
        count += mask.astype(np.uint16)
        dirs[mask.astype(bool)] |= np.uint8(1 << ab)
        rows.append({**fr, "footprint_m2": round(area, 1),
                     "in_core": int((mask.astype(bool) & cell_core).sum()),
                     "in_E": 0, "azimuth_bin": ab})

    dir_count = np.zeros_like(dirs, np.uint8)
    for b in range(8):
        dir_count += ((dirs >> b) & 1).astype(np.uint8)
    E = (count >= E_MIN_VIEWS) & (dir_count >= E_MIN_DIRS)
    rows_out = []
    for r in rows:
        # frame-level intersection with E for selection
        image = model.images[r["image_id"]]
        poly = camera_footprint(model, image, ground_z=ground_z)
        m = rasterize(poly, x0, y0, step, (ny, nx)).astype(bool) if poly is not None else np.zeros((ny, nx), bool)
        r = dict(r)
        r["in_E"] = int((m & E).sum())
        rows_out.append(r)
    with open(os.path.join(out_dir, "coverage.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["global_index", "filename", "image_id", "split", "footprint_m2",
                  "in_core", "in_E", "azimuth_bin"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r[k] for k in fields} for r in rows_out])

    selected = [r for r in rows_out if r["split"] == "train" and (r["in_E"] > 0 or r["in_core"] > 0)]
    with open(os.path.join(out_dir, "selected_train.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["global_index", "filename", "image_id", "footprint_m2", "in_core", "in_E"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r[k] for k in fields} for r in selected])

    core_cells = int(cell_core.sum())
    e_cells = int(E.sum())
    core_e = int((E & cell_core).sum())
    # GeoJSON: core rectangle + effective-grid contours (simplified)
    features = [{
        "type": "Feature",
        "properties": {"name": "core_C", "area_m2": round(CORE_AREA(), 1)},
        "geometry": {"type": "Polygon", "coordinates": [[
            [CORE["x0"], CORE["y0"]], [CORE["x1"], CORE["y0"]],
            [CORE["x1"], CORE["y1"]], [CORE["x0"], CORE["y1"]],
            [CORE["x0"], CORE["y0"]]]]},
    }]
    contours, _ = cv2.findContours(E.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(contours):
        if len(c) < 3:
            continue
        pts = c.reshape(-1, 2).astype(float)
        pts = pts * step + np.array([x0, y0])
        pts = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2)
        coords = [[float(p[0]), float(p[1])] for p in pts] + [[float(pts[0][0]), float(pts[0][1])]]
        features.append({"type": "Feature", "properties": {"name": f"effective_E_{i}"},
                         "geometry": {"type": "Polygon", "coordinates": [coords]}})
    with open(os.path.join(out_dir, "aoi.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False, indent=2)
    summary = {
        "grid": {"x0": x0, "y0": y0, "step": step, "nx": nx, "ny": ny},
        "core_area_m2": round(core_cells * step * step, 1),
        "effective_area_m2": round(e_cells * step * step, 1),
        "core_effective_area_m2": round(core_e * step * step, 1),
        "core_effective_fraction": round(core_e / max(core_cells, 1), 4),
        "train_frames": sum(1 for r in rows_out if r["split"] == "train"),
        "selected_train_frames": len(selected),
        "ground_z": ground_z,
        "E_min_views": E_MIN_VIEWS,
        "E_min_dirs": E_MIN_DIRS,
    }
    with open(os.path.join(out_dir, "coverage_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def CORE_AREA():
    return (CORE["x1"] - CORE["x0"]) * (CORE["y1"] - CORE["y0"])
