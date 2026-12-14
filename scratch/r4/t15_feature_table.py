#!/usr/bin/env python3
"""Project fixed id18 features into named photos; record local/COLMAP and pixels."""
import csv
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

OUT = os.path.join(REPO, "runs", "r4", "T15_target_localization")
MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"

FEATURES = {
    "roof_nw": (-25.0, 349.0, -27.5),
    "roof_ne": (16.0, 349.0, -27.5),
    "roof_center": (-4.5, 339.0, -27.5),
    "south_mid": (-4.5, 329.0, -65.0),
    "north_mid": (-4.5, 349.2, -65.0),
    "west_mid": (-26.1, 339.0, -65.0),
    "playground": (-25.8, 366.2, -108.3),
}
PHOTOS = [
    "DJI_20260730085940_0995.JPG",  # seed, south elevation
    "DJI_20260730091701_0995.JPG",  # second 0995, north/east
    "DJI_20260730091225_0713.JPG",  # east-north-east
    "DJI_20260730090538_0330.JPG",  # roof visible
    "DJI_20260730090038_0030.JPG",  # north-west
    "DJI_20260730091240_0729.JPG",  # near-nadir
]

# local = R @ colmap + t  (fitted from 1451 cameras; residual 2.6e-13 m)
TH = np.deg2rad(1.0422)
R = np.array([[np.cos(TH), -np.sin(TH), 0],
              [np.sin(TH), np.cos(TH), 0], [0, 0, 1.0]])
T = np.array([272.078, -248.424, 0.004])


def local_to_colmap(p):
    # colmap80/sparse is already expressed in terra_local_metric (camera centres
    # match poses_local to <1e-3 m); no extra rigid transform is applied.
    return np.asarray(p, float)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    rows = []
    for fname, lp in FEATURES.items():
        cp = local_to_colmap(lp)
        rec = {"feature": fname, "local_x": lp[0], "local_y": lp[1], "local_z": lp[2],
               "colmap_x": round(float(cp[0]), 3), "colmap_y": round(float(cp[1]), 3),
               "colmap_z": round(float(cp[2]), 3)}
        for ph in PHOTOS:
            img = m.by_name.get(ph)
            if img is None:
                rec[ph] = "missing"
                continue
            uv, z = m.project(img, cp[None, :])
            u, v = float(uv[0, 0]), float(uv[0, 1])
            cam = m.camera_for_image(img)
            inside = (z[0] > 0) and 0 <= u < cam["width"] and 0 <= v < cam["height"]
            rec[ph] = f"{u:.1f},{v:.1f},z={float(z[0]):.1f},{'in' if inside else 'out'}"
        rows.append(rec)
    path = os.path.join(OUT, "feature_projections.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump({"features": FEATURES, "photos": PHOTOS,
               "transform": {"Rz_deg": 1.0422, "t_m": T.tolist()},
               "rows": rows}, open(os.path.join(OUT, "feature_projections.json"), "w"),
              ensure_ascii=False, indent=2)
    print(path)
    for r in rows:
        print(r["feature"], {k: r[k] for k in PHOTOS})


if __name__ == "__main__":
    main()
