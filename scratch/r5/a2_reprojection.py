#!/usr/bin/env python3
"""R5-A2: per-observation reprojection errors from points3D tracks (2048 model)."""
import json
import os
import struct
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
OUT = os.path.join(REPO, "runs", "r5", "A2", "reprojection.json")


def read_points_with_tracks(path):
    pts = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            f.read(3)
            err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            track = [struct.unpack("<II", f.read(8)) for _ in range(tlen)]
            pts[pid] = {"xyz": np.array(xyz), "error": err, "track": track}
    return pts


def evaluate(m, pts, zmax):
    X0, X1 = -28.1, 19.2
    Y0, Y1 = 326.9, 351.2
    Z0, Z1 = -110.3, zmax
    roi = [(pid, p) for pid, p in pts.items()
           if X0 <= p["xyz"][0] <= X1 and Y0 <= p["xyz"][1] <= Y1
           and Z0 <= p["xyz"][2] <= Z1]
    per_obs = []
    per_pt = []
    missing = 0
    for pid, p in roi:
        errs = []
        for iid, idx in p["track"]:
            img = m.images.get(iid)
            if img is None or idx >= len(img["points2D"]):
                missing += 1
                continue
            x, y, linked = img["points2D"][idx]
            if linked != pid:
                raise ValueError("image/point correspondence mismatch")
            uv, z = m.project(img, p["xyz"][None, :])
            if z[0] <= 0:
                missing += 1
                continue
            e = float(np.hypot(uv[0, 0] - x, uv[0, 1] - y))
            errs.append(e); per_obs.append(e)
        if errs:
            per_pt.append(float(np.mean(errs)))
    a = np.array(per_obs); b = np.array(per_pt)
    efield = np.array([p["error"] for p in pts.values()])
    rec = {"model": MODEL, "points3D": len(pts), "roi_points3D": len(roi),
           "observations": len(a),
           "missing_observations": missing,
           "per_observation_px": {"p50": round(float(np.percentile(a, 50)), 3),
                                  "p90": round(float(np.percentile(a, 90)), 3),
                                  "max": round(float(a.max()), 3)},
           "per_point_mean_px": {"p50": round(float(np.percentile(b, 50)), 3),
                                 "p90": round(float(np.percentile(b, 90)), 3),
                                 "max": round(float(b.max()), 3)},
           "point_error_field_px": {"p50": round(float(np.percentile(efield, 50)), 3),
                                    "p90": round(float(np.percentile(efield, 90)), 3)}}
    rec["bounds_with_padding_xyz_m"] = [[X0, Y0, Z0], [X1, Y1, Z1]]
    rec["point_error_field_scope"] = "all model points, native field"
    return rec


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    pts = read_points_with_tracks(os.path.join(MODEL, "points3D.bin"))
    rec = evaluate(m, pts, -25.4)
    rec["r4_c1_comparison"] = evaluate(m, pts, -22.0)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as target:
        json.dump(rec, target, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
