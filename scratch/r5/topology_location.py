#!/usr/bin/env python3
"""Locate target ROI Poisson non-manifold edges relative to candidate building ROI."""
import json
import os
import sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import mesh_io
SOURCE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis/target_fullA_roi_poisson.ply"
OUTPUT = os.path.join(REPO, "runs/r5/repair/topology_location.json")
ROI = np.array([[-26.1, 17.2], [328.9, 349.2], [-108.3, -27.4]])

def main():
    with open(SOURCE, "rb") as stream:
        fmt, elements = mesh_io._header(stream)
        if fmt == "ascii":
            vertices, faces, _, _ = mesh_io._read_ascii(stream, elements)
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            vertices, faces, _, _ = mesh_io._read_binary(stream, elements, endian)
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges.sort(axis=1)
    edge_ids = edges[:, 0].astype(np.int64) * len(vertices) + edges[:, 1]
    unique_ids, counts = np.unique(edge_ids, return_counts=True)
    nonmanifold_ids = unique_ids[counts > 2]
    endpoints = np.column_stack((nonmanifold_ids // len(vertices), nonmanifold_ids % len(vertices)))
    midpoints = vertices[endpoints].mean(axis=1)
    finite = np.isfinite(midpoints).all(axis=1)
    result = {"source": SOURCE, "nonmanifold_edges": int(len(midpoints)),
              "finite_midpoints": int(finite.sum()), "nonfinite_midpoints": int((~finite).sum()),
              "roi_xyz": ROI.tolist(), "counts": {}}
    for pad in (0.0, 2.0):
        inside = finite.copy()
        for axis in range(3):
            inside &= midpoints[:, axis] >= ROI[axis, 0] - pad
            inside &= midpoints[:, axis] <= ROI[axis, 1] + pad
        result["counts"][str(int(pad)) + "m"] = {
            "inside": int(inside.sum()), "outside": int((~inside).sum()),
            "inside_fraction": float(inside.sum() / len(midpoints)),
            "inside_bbox_min": midpoints[inside].min(axis=0).tolist() if inside.any() else None,
            "inside_bbox_max": midpoints[inside].max(axis=0).tolist() if inside.any() else None}
    result["smoothing_implication"] = (
        "The original mesh retains non-manifold edges. Smoothing can mix neighborhoods across "
        "edges incident to more than two faces and propagate displacement beyond the edge; ROI "
        "location alone cannot bound propagation. Keep smoothing disabled for this candidate "
        "until topology is repaired and neighborhood effects are measured.")
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
