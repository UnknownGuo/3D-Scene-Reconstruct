#!/usr/bin/env python3
"""R5-A2: 11x11 depth-window checks for 0995 north and playground points."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
DEPTH = "/home/guo/data2/colmap_dense/colmap80_2048/stereo/depth_maps/DJI_20260730085940_0995.JPG.geometric.bin"
OUT = os.environ.get("DEPTH_OUT", os.path.join(REPO, "runs", "r5", "A2", "depth_windows.json"))
POINTS = {
    "north_mid": [-4.5, 349.2, -65.0],
    "playground": [-25.8, 366.2, -108.3],
    "old_target": [-25.8, 366.2, -71.2],
    "a_south_mid": [-4.5, 328.9, -65.0],
}


def read_depth(path):
    with open(path, "rb") as f:
        raw = f.read()
    parts = []; i = 0
    while len(parts) < 3:
        j = raw.index(b"&", i); parts.append(int(raw[i:j])); i = j + 1
    w, h, c = parts
    a = np.frombuffer(raw[i:], "<f4").reshape(c, h, w)
    return a.transpose(1, 2, 0)[..., 0]


def classify_depth(in_frame, positive_depths, camera_z, tolerance=1.0):
    if not in_frame:
        return "out-of-frame"
    if not len(positive_depths):
        return "no-depth"
    delta = float(np.median(positive_depths)) - float(camera_z)
    if delta < -tolerance:
        return "foreground-occlusion"
    if delta > tolerance:
        return "behind/inconsistent"
    return "depth-supported"


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    img = m.by_name["DJI_20260730085940_0995.JPG"]
    dm = read_depth(DEPTH)
    rec = {"depth": DEPTH, "shape": list(dm.shape), "window": 11, "points": {}}
    for k, p in POINTS.items():
        uv, z = m.project(img, np.array([p], float))
        u, v = int(round(float(uv[0, 0]))), int(round(float(uv[0, 1])))
        r = 5
        u0, u1 = max(0, u - r), min(dm.shape[1], u + r + 1)
        v0, v1 = max(0, v - r), min(dm.shape[0], v + r + 1)
        win = dm[v0:v1, u0:u1]
        pos = win[np.isfinite(win) & (win > 0)]
        is_inside = 0 <= u < dm.shape[1] and 0 <= v < dm.shape[0] and float(z[0]) > 0
        rec["points"][k] = {
            "xyz": p, "uv": [u, v], "camera_z_m": round(float(z[0]), 2),
            "window": [int(u0), int(v0), int(u1), int(v1)],
            "pixels": int(win.size), "positive_pixels": int(pos.size),
            "positive_fraction": round(float(pos.size / max(win.size, 1)), 3),
            "median_positive_m": round(float(np.median(pos)), 2) if pos.size else None,
            "min_positive_m": round(float(pos.min()), 2) if pos.size else None,
            "max_positive_m": round(float(pos.max()), 2) if pos.size else None,
            "in_frame": bool(is_inside),
            "depth_delta_m": round(float(np.median(pos) - z[0]), 2) if pos.size else None,
            "status": classify_depth(is_inside, pos, z[0]),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rec, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
