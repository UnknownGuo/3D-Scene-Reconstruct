#!/usr/bin/env python3
"""C3/C4 for the 25-frame roof+south union (same ROI/readers as c3c4)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c3c4_geometry import (X0, X1, Y0, Y1, Z0, Z1, OUT,
                           crop_points, point_stats, mesh_stats)  # noqa: E402

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
FUSED = os.path.join(BASE, "roofsouth25_2048", "fused.ply")
MESH = os.path.join(BASE, "roofsouth25_2048", "meshed-roofsouth25.ply")


def main():
    P = crop_points(FUSED)
    rec = {"bbox": [X0, Y0, Z0, X1, Y1, Z1],
           "fused": {"roofsouth25": {"path": FUSED, **point_stats(P)}},
           "mesh": {"roofsouth25_poisson": {"path": MESH, **mesh_stats(MESH, P)}}}
    json.dump(rec, open(os.path.join(OUT, "C3C4_roofsouth25.json"), "w"),
              ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
