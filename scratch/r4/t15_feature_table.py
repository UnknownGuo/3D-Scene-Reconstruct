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

OUT = os.environ.get("FEATURE_OUT", os.path.join(REPO, "runs", "r4", "T15_target_localization"))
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

# Full precision rigid transform from the R5 A2 pose-chain audit.
TRANSFORM_JSON = os.path.join(REPO, "reports", "audit_20261214_r5", "02_coordinates", "transform.json")
with open(TRANSFORM_JSON) as f:
    _transform = json.load(f)
R = np.asarray(_transform["chain_R"], dtype=float)
T = np.asarray(_transform["chain_t"], dtype=float)
if not np.allclose(R.T @ R, np.eye(3), atol=1e-9) or not np.isclose(np.linalg.det(R), 1.0, atol=1e-9):
    raise ValueError("A2 coordinate transform is not a proper rigid rotation")


def colmap_to_local(p):
    return R @ np.asarray(p, float) + T


def local_to_colmap(p):
    # Orthogonal proper rigid transform; inverse is R.T @ (p_local - T).
    return R.T @ (np.asarray(p, float) - T)


def main():
    os.makedirs(OUT, exist_ok=True)
    m = colmap_io.ColmapModel.load(MODEL)
    rows = []
    for fname, cp0 in FEATURES.items():
        cp = np.asarray(cp0, dtype=float)  # source features are in COLMAP world coordinates
        lp = colmap_to_local(cp)
        if not np.allclose(local_to_colmap(lp), cp, atol=1e-9, rtol=0):
            raise ValueError(f"coordinate round-trip failed for {fname}")
        rec = {"feature": fname, "local_x": lp[0], "local_y": lp[1], "local_z": lp[2],
               "colmap_x": float(cp[0]), "colmap_y": float(cp[1]),
               "colmap_z": float(cp[2])}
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
               "transform": {"source": "COLMAP world", "target": "terra_local_metric", "equation": "p_local=R@p_colmap+t", "inverse_equation": "p_colmap=R.T@(p_local-t)", "R": R.tolist(), "t_m": T.tolist()},
               "rows": rows}, open(os.path.join(OUT, "feature_projections.json"), "w"),
              ensure_ascii=False, indent=2)
    print(path)
    for r in rows:
        print(r["feature"], {k: r[k] for k in PHOTOS})


if __name__ == "__main__":
    main()
