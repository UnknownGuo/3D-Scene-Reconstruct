#!/usr/bin/env python3
"""C1: camera registration, view geometry and sparse reprojection for id18."""
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
OUT = os.path.join(REPO, "runs", "r4", "T15_geometry_diagnosis")
BBOX = np.array([-26.1, 328.9, -108.3, 17.2, 349.2, -24.0])  # x0,y0,z0,x1,y1,z1


def corners():
    x0, y0, z0, x1, y1, z1 = BBOX
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    C8 = corners()
    center = np.array([(BBOX[0] + BBOX[3]) / 2, (BBOX[1] + BBOX[4]) / 2,
                       (BBOX[2] + BBOX[5]) / 2])
    views = []
    for img in m.images.values():
        cam = m.camera_for_image(img)
        uv, z = m.project(img, C8)
        if (z <= 0).any():
            continue
        inside = ((uv[:, 0] >= 0) & (uv[:, 0] < cam["width"]) &
                  (uv[:, 1] >= 0) & (uv[:, 1] < cam["height"])).mean()
        if inside < 0.5:
            continue
        R, t, C = m.pose(img)
        vec = center - C
        dist = float(np.linalg.norm(vec))
        az = math.degrees(math.atan2(vec[1], vec[0])) % 360
        elev = math.degrees(math.atan2(-vec[2], math.hypot(vec[0], vec[1])))
        ang = math.degrees(np.arccos(np.clip(R[2] @ (vec / dist), -1, 1)))
        views.append({"image": img["name"], "image_id": int(img["image_id"]),
                      "camera_id": int(img["camera_id"]),
                      "C": [round(float(x), 1) for x in C],
                      "dist_m": round(dist, 1), "az_deg": round(az, 1),
                      "elev_deg": round(elev, 1), "axis_angle_deg": round(ang, 1),
                      "corners_inside": round(float(inside), 2)})
    sectors = Counter(int(v["az_deg"] // 30) for v in views)
    # Baseline: pairwise camera-centre spread among views.
    P = np.asarray([v["C"] for v in views])
    baseline_p90 = float(np.percentile(np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2), 90)) \
        if len(P) > 1 else 0.0
    # Sparse points inside the ROI and their reprojection error.
    errs = []
    per_image = defaultdict(list)
    pts_in = []
    for pid, p in m.points3D.items():
        x, y, zz = p["xyz"]
        if not (BBOX[0] - 2 <= x <= BBOX[3] + 2 and BBOX[1] - 2 <= y <= BBOX[4] + 2
                and BBOX[2] - 2 <= zz <= BBOX[5] + 2):
            continue
        pts_in.append(p["xyz"])
        errs.append(float(p.get("error", np.nan)))
    pts_in = np.asarray(pts_in)
    z = pts_in[:, 2] if len(pts_in) else np.zeros(0)
    height_bins = {
        "ground_le_-100": int((z <= -100).sum()),
        "low_-100_-80": int(((z > -100) & (z <= -80)).sum()),
        "mid_-80_-50": int(((z > -80) & (z <= -50)).sum()),
        "upper_-50_-30": int(((z > -50) & (z <= -30)).sum()),
        "top_gt_-30": int((z > -30).sum()),
    }
    facade = {
        "south_y_min": int((np.abs(pts_in[:, 1] - BBOX[1]) < 3).sum()) if len(pts_in) else 0,
        "north_y_max": int((np.abs(pts_in[:, 1] - BBOX[4]) < 3).sum()) if len(pts_in) else 0,
        "west_x_min": int((np.abs(pts_in[:, 0] - BBOX[0]) < 3).sum()) if len(pts_in) else 0,
        "east_x_max": int((np.abs(pts_in[:, 0] - BBOX[3]) < 3).sum()) if len(pts_in) else 0,
    }
    summary = {
        "model": MODEL, "bbox": BBOX.tolist(), "center": center.round(2).tolist(),
        "registered_images_total": len(m.images),
        "views_with_building_inside": len(views),
        "views_by_azimuth_sector_30deg": {str(k * 30): int(sectors.get(k, 0)) for k in range(12)},
        "sectors_with_views": int(len(sectors)),
        "dist_m_p10_p50_p90": [round(float(np.percentile([v["dist_m"] for v in views], q)), 1)
                               for q in (10, 50, 90)] if views else None,
        "axis_angle_deg_p50": round(float(np.median([v["axis_angle_deg"] for v in views])), 1)
        if views else None,
        "camera_baseline_p90_m": round(baseline_p90, 1),
        "sparse_points_in_roi": int(len(pts_in)),
        "sparse_z_bins": height_bins,
        "sparse_face_proximity": facade,
        "reprojection": {
            "observations": int(len(errs)),
            "p50_px": round(float(np.percentile(errs, 50)), 3) if errs else None,
            "p90_px": round(float(np.percentile(errs, 90)), 3) if errs else None,
            "p99_px": round(float(np.percentile(errs, 99)), 3) if errs else None,
            "max_px": round(float(np.max(errs)), 3) if errs else None,
            "source": "COLMAP points3D per-point mean reprojection error",
            "worst_points_note": "binary reader does not retain per-observation tracks",
        },
        "views": sorted(views, key=lambda v: v["dist_m"]),
    }
    json.dump(summary, open(os.path.join(OUT, "C1_camera_sparse.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "views"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
