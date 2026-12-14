#!/usr/bin/env python3
"""Read-only ROI stats for the full-A photometric fused.ply (Windows)."""
import json
import os

import numpy as np

PLY = r"D:\colmap_fullA\dense_2048\fused.ply"
OUT = r"D:\colmap_fullA\T14\fullA_fused_roi.json"
X0, X1 = -26.1, 17.2
Y0, Y1 = 328.9, 349.2
Z0, Z1 = -108.3, -27.4


def main():
    with open(PLY, "rb") as f:
        header = b""
        while b"end_header" not in header:
            header += f.read(1)
        while True:
            ch = f.read(1)
            if ch in (b"\n", b""):
                break
        offset = f.tell()
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.fromfile(PLY, dtype=dt, offset=offset)
    print("points", len(arr), "offset", offset)
    m = ((arr["x"] >= X0 - 2) & (arr["x"] <= X1 + 2) &
         (arr["y"] >= Y0 - 2) & (arr["y"] <= Y1 + 2) &
         (arr["z"] >= Z0 - 2) & (arr["z"] <= Z1 + 2))
    P = arr[m]
    z = P["z"]
    rec = {"file": PLY, "total_points": int(len(arr)), "points_in_roi": int(len(P)),
           "z_p1_p50_p99": [round(float(v), 2) for v in np.percentile(z, [1, 50, 99])]
           if len(z) else None,
           "z_max": round(float(z.max()), 2) if len(z) else None,
           "z_hist_10m": {f"{a}..{a+10}": int(((z >= a) & (z < a + 10)).sum())
                          for a in range(-110, -20, 10)},
           "surface_bands": {
               "roof_band": int(((z > Z1 - 3) & (z < Z1 + 3)).sum()),
               "south_band": int((np.abs(P["y"] - Y0) < 1.5).sum()) if len(P) else 0,
               "north_band": int((np.abs(P["y"] - Y1) < 1.5).sum()) if len(P) else 0,
               "west_band": int((np.abs(P["x"] - X0) < 1.5).sum()) if len(P) else 0,
               "east_band": int((np.abs(P["x"] - X1) < 1.5).sum()) if len(P) else 0,
               "ground_le_-100": int((z <= -100).sum())}}
    json.dump(rec, open(OUT, "w"), indent=2)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
