#!/usr/bin/env python3
"""C3/C4 for the local roof15 2048 experiment (same ROI/readers as c3c4)."""
import json
import os
import sys

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c3c4_geometry import (X0, X1, Y0, Y1, Z0, Z1, PAD, OUT,
                           crop_points, point_stats, mesh_stats)  # noqa: E402

FUSED = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis/roof15_2048/fused.ply"
MESH = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis/roof15_2048/meshed-roof15.ply"
OUT_NAME = "C3C4_roof15.json"


def main():
    P = crop_points(FUSED)
    rec = {"bbox": [X0, Y0, Z0, X1, Y1, Z1],
           "fused": {"roof15": {"path": FUSED, **point_stats(P)}},
           "mesh": {"roof15_poisson": {"path": MESH, **mesh_stats(MESH, P)}}}
    json.dump(rec, open(os.path.join(OUT, OUT_NAME), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
