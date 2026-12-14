#!/usr/bin/env python3
"""Project candidate facade/roof quads into selected photos (R5-A1)."""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import colmap_io  # noqa: E402

MODEL = "/home/guo/data2/colmap_dense/colmap80_2048/sparse"
VIEWS = ["DJI_20260730085940_0995.JPG", "DJI_20260730091225_0713.JPG",
         "DJI_20260730091254_0745.JPG", "DJI_20260730091755_0040.JPG",
         "DJI_20260730090538_0330.JPG"]
# facade quads at mid-height, and roof quads
QUADS = {
    "A_south": [[-26.1, 328.9, -100], [17.2, 328.9, -100], [17.2, 328.9, -35], [-26.1, 328.9, -35]],
    "A_north": [[-26.1, 349.2, -100], [17.2, 349.2, -100], [17.2, 349.2, -35], [-26.1, 349.2, -35]],
    "A_east": [[17.2, 328.9, -100], [17.2, 349.2, -100], [17.2, 349.2, -35], [17.2, 328.9, -35]],
    "A_west": [[-26.1, 328.9, -100], [-26.1, 349.2, -100], [-26.1, 349.2, -35], [-26.1, 328.9, -35]],
    "A_roof": [[-26.1, 328.9, -27], [17.2, 328.9, -27], [17.2, 349.2, -27], [-26.1, 349.2, -27]],
    "B_south": [[-61.9, 382.4, -100], [-15.9, 382.4, -100], [-15.9, 382.4, -35], [-61.9, 382.4, -35]],
    "B_north": [[-61.9, 404.4, -100], [-15.9, 404.4, -100], [-15.9, 404.4, -35], [-61.9, 404.4, -35]],
    "B_east": [[-15.9, 382.4, -100], [-15.9, 404.4, -100], [-15.9, 404.4, -35], [-15.9, 382.4, -35]],
    "B_west": [[-61.9, 382.4, -100], [-61.9, 404.4, -100], [-61.9, 404.4, -35], [-61.9, 382.4, -35]],
    "B_roof": [[-61.9, 382.4, -27], [-15.9, 382.4, -27], [-15.9, 404.4, -27], [-61.9, 404.4, -27]],
}


def main():
    m = colmap_io.ColmapModel.load(MODEL)
    out = {}
    for name in VIEWS:
        img = m.by_name[name]
        cam = m.camera_for_image(img)
        rec = {"image": name, "cam": [cam["width"], cam["height"]], "quads": {}}
        for k, P in QUADS.items():
            uv, z = m.project(img, np.array(P, float))
            inside = ((z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < cam["width"]) &
                      (uv[:, 1] >= 0) & (uv[:, 1] < cam["height"]))
            rec["quads"][k] = {"n_in": int(inside.sum()),
                               "uv": [[round(float(a), 1), round(float(b), 1)] for a, b in uv],
                               "z": [round(float(b), 1) for b in z]}
        out[name] = rec
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
