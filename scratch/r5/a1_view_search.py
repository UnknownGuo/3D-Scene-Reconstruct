#!/usr/bin/env python3
"""Find photos that show A, B and the playground together (for R5-A1)."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
OUT = os.path.join(REPO, "runs", "r5", "A1_view_search.json")
A = np.array([[-26.1, 328.9, -27], [17.2, 328.9, -27],
              [17.2, 349.2, -27], [-26.1, 349.2, -27]], float)
B = np.array([[-61.9, 382.4, -27], [-15.9, 382.4, -27],
              [-15.9, 404.4, -27], [-61.9, 404.4, -27]], float)
PLAY = np.array([[-25.8, 366.2, -108.3]], float)


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    rows = []
    for name, img in m.by_name.items():
        cam = m.camera_for_image(img)
        R, t, C = m.pose(img)
        out = {}
        for k, P in (("A", np.array([[-4.5, 339.0, -60.0]])),
                     ("B", np.array([[-38.9, 393.4, -60.0]])),
                     ("P", PLAY)):
            uv, z = m.project(img, P)
            inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam["width"]) &
                      (uv[:, 1] >= 0) & (uv[:, 1] < cam["height"]))
            out[k] = int(inside.sum())
        if out["A"] + out["B"] + out["P"] < 2:
            continue
        # camera distance to the midpoint between A and B
        ctr = np.array([-22.0, 366.0, -60.0])
        dist = float(np.linalg.norm(C - ctr))
        rows.append({"image": name, "A": out["A"], "B": out["B"], "P": out["P"],
                     "C": [round(float(x), 1) for x in C],
                     "dist_m": round(dist, 1), "cam_w": cam["width"],
                     "cam_h": cam["height"]})
    rows.sort(key=lambda r: (-(r["A"] + r["B"] + r["P"]), abs(r["dist_m"] - 150)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=2)
    for r in rows[:30]:
        print(r)


if __name__ == "__main__":
    main()
