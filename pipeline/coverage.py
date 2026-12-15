#!/usr/bin/env python3
"""T06/R11: camera-ground coverage, core AOI and train frame selection.

Two ranges are reported separately:

* ``E_geometry``  — every registered photo (1451) with a valid ground footprint.
* ``E_semantic``  — train candidates only (1175), i.e. what semantic voting may use.

A cell needs ``>= E_MIN_VIEWS`` views from ``>= E_MIN_DIRS`` **distinct
directions**, and a distinct direction requires both an angular separation and
a camera-centre baseline: rotating a nadir camera in place adds no direction.
The core rectangle C is frozen before looking at the result.  Footprints use
the camera's real distortion model.  GeoJSON keeps interior holes.
"""
import csv
import json
import math
import os

import cv2
import numpy as np

from colmap_io import K_from_camera, undistort_normalized

CORE = {"x0": 217.3, "x1": 417.3, "y0": -161.6, "y1": 138.4}
E_MIN_VIEWS = 3
E_MIN_DIRS = 2
MIN_DIR_ANGLE_DEG = 10.0
MIN_BASELINE_M = 3.0



def core_mask(xx, yy):
    return (xx >= CORE["x0"]) & (xx <= CORE["x1"]) & (yy >= CORE["y0"]) & (yy <= CORE["y1"])


def _pixel_ray(model, image, u, v):
    """Distorted pixel -> world unit direction (row-vector convention)."""
    cam = model.camera_for_image(image)
    K = K_from_camera(cam)
    xd = (np.asarray(u, np.float64) - K[0, 2]) / K[0, 0]
    yd = (np.asarray(v, np.float64) - K[1, 2]) / K[1, 1]
    xn, yn = undistort_normalized(cam, xd, yd)
    d = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    R = model.pose(image)[0]
    dw = d @ R
    return dw / np.linalg.norm(dw, axis=-1, keepdims=True)


def camera_footprint(model, image, ground_z=0.0, samples=9):
    cam = model.camera_for_image(image)
    _, _, C = model.pose(image)
    us = np.linspace(0, cam["width"] - 1, samples)
    vs = np.linspace(0, cam["height"] - 1, samples)
    uu, vv = np.meshgrid(us, vs)
    d = _pixel_ray(model, image, uu.reshape(-1) + 0.5, vv.reshape(-1) + 0.5)
    dz = d[:, 2]
    ok = np.abs(dz) > 1e-9
    s = np.full(len(d), np.nan)
    s[ok] = (ground_z - C[2]) / dz[ok]
    ok &= s > 0
    if ok.sum() < 3:
        return None
    pts = C[None, :] + s[ok, None] * d[ok]
    hull = cv2.convexHull(pts[:, :2].astype(np.float32))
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


def _angdiff(a, b):
    d = np.abs(a - b) % (2 * math.pi)
    return np.minimum(d, 2 * math.pi - d)


def direction_support(model, frames, x0, y0, step, shape, ground_z, use):
    """Count distinct views per cell under the baseline+direction rule."""
    ny, nx = shape
    xx, yy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * step,
                         y0 + (np.arange(ny) + 0.5) * step)
    count = np.zeros(shape, np.uint16)
    # Retain every candidate until a qualifying pair exists. A greedy
    # representative can hide a valid pair on opposite sides of its azimuth.
    if E_MIN_DIRS != 2:
        raise ValueError("coverage requires a two-direction support rule")
    paired = np.zeros(shape, bool)
    previous = []
    rows = []
    min_ang = math.radians(MIN_DIR_ANGLE_DEG)
    for fr in frames:
        if use == "semantic" and fr["split"] != "train":
            continue
        image = model.images[fr["image_id"]]
        poly = camera_footprint(model, image, ground_z=ground_z)
        if poly is None:
            rows.append({**fr, "footprint_m2": 0.0, "in_core": 0, "in_E": 0,
                         "azimuth_bin": -1})
            continue
        mask = rasterize(poly, x0, y0, step, shape).astype(bool)
        area = float(mask.sum()) * step * step
        _, _, C = model.pose(image)
        pending = np.flatnonzero(mask & ~paired)
        for prev_x, prev_y, prev_mask in reversed(previous):
            if not pending.size:
                break
            if np.hypot(C[0] - prev_x, C[1] - prev_y) < MIN_BASELINE_M:
                continue
            iy, ix = np.unravel_index(pending[prev_mask[pending]], shape)
            if not len(ix):
                continue
            px, py = xx[iy, ix], yy[iy, ix]
            dx, dy = px - C[0], py - C[1]
            ex, ey = px - prev_x, py - prev_y
            angle = np.arctan2(np.abs(dx * ey - dy * ex), dx * ex + dy * ey)
            good = angle >= min_ang
            paired[iy[good], ix[good]] = True
            pending = pending[~paired.ravel()[pending]]
        if pending.size:
            previous.append((C[0], C[1], mask.ravel()))
        count += mask.astype(np.uint16)
        fwd = model.pose(image)[0][2, :2]
        if np.linalg.norm(fwd) < 1e-6:
            fwd = model.pose(image)[0][0, :2]
        rows.append({**fr, "footprint_m2": round(area, 1),
                     "in_core": int((mask & core_mask(xx, yy)).sum()),
                     "in_E": 0, "azimuth_bin": azimuth_bin(fwd)})
    dir_count = (count > 0).astype(np.uint8) + paired
    E = (count >= E_MIN_VIEWS) & (dir_count >= E_MIN_DIRS)
    return E, rows, dir_count


def analyze(model, frames, manifest_by_gi, out_dir, ground_z=0.0, step=2.0,
            ground_basis="fixed", transform_residuals=None):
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
    # Preserve the historical cell lattice. Camera centres alone do not bound
    # the ground footprints of oblique cameras. Pad by one empty raster cell.
    lo = np.array([x0, y0])
    lower = np.zeros(2, dtype=np.int64)
    upper = np.array([nx, ny], dtype=np.int64)
    for row in frames:
        polygon = camera_footprint(model, model.images[row["image_id"]], ground_z=ground_z)
        if polygon is None:
            continue
        cells = np.floor((polygon.astype(float) - lo) / step)
        if not np.isfinite(cells).all():
            raise ValueError("non-finite camera footprint")
        lower = np.minimum(lower, cells.min(axis=0).astype(np.int64) - 1)
        upper = np.maximum(upper, cells.max(axis=0).astype(np.int64) + 2)
    x0, y0 = (lo + lower * step).tolist()
    nx, ny = (upper - lower).tolist()
    shape = (ny, nx)
    xx, yy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * step,
                         y0 + (np.arange(ny) + 0.5) * step)
    cell_core = core_mask(xx, yy)

    E_geom, rows_geom, dir_geom = direction_support(
        model, frames, x0, y0, step, shape, ground_z, use="geometry")
    E_sem, rows_sem, dir_sem = direction_support(
        model, frames, x0, y0, step, shape, ground_z, use="semantic")

    for mask in (E_geom, E_sem):
        if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            raise ValueError("coverage reaches the grid boundary")
    rows_out = []
    for r in rows_geom:
        r = dict(r)
        image = model.images[r["image_id"]]
        poly = camera_footprint(model, image, ground_z=ground_z)
        m = rasterize(poly, x0, y0, step, shape).astype(bool) if poly is not None \
            else np.zeros(shape, bool)
        r["in_E_geometry"] = int((m & E_geom).sum())
        r["in_E_semantic"] = int((m & E_sem).sum())
        rows_out.append(r)
    with open(os.path.join(out_dir, "coverage.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["global_index", "filename", "image_id", "split", "footprint_m2",
                  "in_core", "in_E_geometry", "in_E_semantic", "azimuth_bin"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r[k] for k in fields} for r in rows_out])

    selected = [r for r in rows_out
                if r["split"] == "train" and (r["in_E_semantic"] > 0 or r["in_core"] > 0)]
    with open(os.path.join(out_dir, "selected_train.csv"), "w", newline="", encoding="utf-8") as f:
        fields = ["global_index", "filename", "image_id", "flight", "split", "camera_id", "relative_path", "region", "footprint_m2",
                  "in_core", "in_E_semantic"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in fields} for r in selected])

    core_cells = int(cell_core.sum())
    geom_cells = int(E_geom.sum())
    sem_cells = int(E_sem.sum())
    core_geom = int((E_geom & cell_core).sum())
    core_sem = int((E_sem & cell_core).sum())
    outside_geom = geom_cells - core_geom
    if core_geom + outside_geom != geom_cells:
        raise AssertionError("E split does not sum back to E")

    features = [{
        "type": "Feature",
        "properties": {"name": "core_C", "area_m2": round(CORE_AREA(), 1)},
        "geometry": {"type": "Polygon", "coordinates": [[
            [CORE["x0"], CORE["y0"]], [CORE["x1"], CORE["y0"]],
            [CORE["x1"], CORE["y1"]], [CORE["x0"], CORE["y1"]],
            [CORE["x0"], CORE["y0"]]]]},
    }]
    # Exact raster footprints as disjoint horizontal strips. Holes remain
    # empty, including single-cell holes and diagonal contacts.
    for kind, raster in (("geometry", E_geom), ("semantic", E_sem)):
        for iy, row in enumerate(raster):
            edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for left, right in edges.reshape(-1, 2):
                a, b = x0 + left * step, x0 + right * step
                y = y0 + iy * step
                ring = [[a, y], [b, y], [b, y + step], [a, y + step], [a, y]]
                features.append({"type": "Feature", "properties": {"name": "E_" + kind},
                                 "geometry": {"type": "Polygon", "coordinates": [ring]}})
    with open(os.path.join(out_dir, "aoi.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features,
                   "coordinate_frame": "local_metric_xy_m (not WGS84)",
                   "crs": {"type": "name", "properties": {"name": "LOCAL_METRIC_XY"}}}, f)
    np.savez_compressed(os.path.join(out_dir, "coverage_masks.npz"),
                        geometry=E_geom, semantic=E_sem, core=cell_core)
    summary = {
        "grid": {"x0": x0, "y0": y0, "step": step, "nx": nx, "ny": ny},
        "core_area_m2": round(core_cells * step * step, 1),
        "ground_z": ground_z, "ground_basis": ground_basis,
        "E_geometry_area_m2": round(geom_cells * step * step, 1),
        "E_geometry_frames": len({r["global_index"] for r in rows_geom
                                  if r["footprint_m2"] > 0}),
        "E_geometry_core_area_m2": round(core_geom * step * step, 1),
        "E_geometry_outside_core_area_m2": round(outside_geom * step * step, 1),
        "E_geometry_core_fraction": round(core_geom / max(core_cells, 1), 4),
        "E_semantic_area_m2": round(sem_cells * step * step, 1),
        "E_semantic_frames": sum(1 for r in rows_sem if r["footprint_m2"] > 0),
        "E_semantic_core_area_m2": round(core_sem * step * step, 1),
        "E_semantic_core_fraction": round(core_sem / max(core_cells, 1), 4),
        "train_frames": sum(1 for r in rows_out if r["split"] == "train"),
        "selected_train_frames": len(selected),
        "direction_rule": {"min_angle_deg": MIN_DIR_ANGLE_DEG,
                           "min_baseline_m": MIN_BASELINE_M,
                           "directions_capped_at": E_MIN_DIRS},
        "transform_residual_m": transform_residuals,
        "E_min_views": E_MIN_VIEWS, "E_min_dirs": E_MIN_DIRS,
        "notes": "E_geometry uses all registered photos; E_semantic uses train only. "
                 "90 m buffer is for frame selection, not the cap definition.",
    }
    with open(os.path.join(out_dir, "coverage_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def CORE_AREA():
    return (CORE["x1"] - CORE["x0"]) * (CORE["y1"] - CORE["y0"])
