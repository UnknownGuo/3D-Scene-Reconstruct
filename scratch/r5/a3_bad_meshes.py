#!/usr/bin/env python3
"""R5-A3: reproduce bad-mesh rejection and locate non-finite vertices/faces."""
import csv
import json
import os
import sys

import numpy as np
import open3d as o3d

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "pipeline"))
import mesh_io  # noqa: E402

BASE = "/home/guo/data2/worktrees/3D-Scene-Construct_r4/runs/r4/T15_geometry_diagnosis"
FILES = {
    "roof15": os.path.join(BASE, "roof15_2048", "meshed-roof15.ply"),
    "roofsouth25": os.path.join(BASE, "roofsouth25_2048", "meshed-roofsouth25.ply"),
    "target_fullA_roi": os.path.join(BASE, "target_fullA_roi_poisson.ply"),
}
OUT = os.path.join(REPO, "runs", "r5", "A3")


def raw_read(path):
    with open(path, "rb") as f:
        fmt, elements = mesh_io._header(f)
        endian = "<" if fmt == "binary_little_endian" else ">"
        return mesh_io._read_binary(f, elements, endian)


def main():
    os.makedirs(OUT, exist_ok=True)
    rec = {}
    for key, path in FILES.items():
        item = {"path": path, "size": os.path.getsize(path)}
        try:
            mesh_io.load_mesh(path)
            item["load_mesh"] = "PASS"
        except Exception as e:  # noqa: BLE001
            item["load_mesh"] = "FAIL"
            item["load_mesh_error"] = str(e)
        V, F, _, _ = raw_read(path)
        if V is None or F is None:
            item["raw"] = "missing vertices/faces"
            rec[key] = item
            continue
        good = np.isfinite(V).all(axis=1)
        bad_idx = np.where(~good)[0]
        bad_faces = np.where(~good[F].all(axis=1))[0] if len(bad_idx) else np.array([], int)
        item.update({"vertices": int(len(V)), "faces": int(len(F)),
                     "nonfinite_vertices": int((~good).sum()),
                     "faces_with_nonfinite": int(len(bad_faces)),
                     "nonfinite_indices": bad_idx[:100].tolist(),
                     "faces_indices": bad_faces[:100].tolist()})
        if len(bad_idx):
            finite = V[good]
            # finite vertices adjacent to bad faces, if any
            adj = np.unique(F[bad_faces].ravel())
            adj = adj[good[adj]]
            item["finite_neighbor_mean"] = [round(float(x), 2) for x in
                                            finite.mean(0)] if len(finite) else None
            if len(adj):
                item["adjacent_finite_mean"] = [round(float(x), 2) for x in V[adj].mean(0)]
        # non-manifold edges from finite vertices/faces only
        Ff = F[np.isfinite(V[F]).all(axis=1)] if len(F) else F
        Ff = np.asarray(Ff).reshape(-1, 3)
        if len(Ff):
            e = np.concatenate([Ff[:, [0, 1]], Ff[:, [1, 2]], Ff[:, [2, 0]]], axis=0)
            e.sort(axis=1)
            _, counts = np.unique(e, axis=0, return_counts=True)
            item["non_manifold_edges"] = int((counts > 2).sum())
        rec[key] = item
        # csv of bad vertices/faces
        with open(os.path.join(OUT, f"{key}_bad_vertices.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["vertex", "x", "y", "z"])
            for i in bad_idx:
                w.writerow([int(i), *[float(x) for x in V[i]]])
        with open(os.path.join(OUT, f"{key}_bad_faces.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["face", "v0", "v1", "v2"])
            for i in bad_faces:
                w.writerow([int(i), *[int(x) for x in F[i]]])
    json.dump(rec, open(os.path.join(OUT, "bad_meshes.json"), "w"), ensure_ascii=False, indent=2)
    print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
