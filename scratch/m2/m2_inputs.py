#!/usr/bin/env python3
"""M2 input assembly for the L1 sample (lab side, read-only on sources).

Produces:
  m2/input/L1_frames.csv        - frozen frames.csv rows for the 340 L1 train frames
  m2/input/L1_mesh_manifest.json - region "A" manifest for the load_mesh-passing
                                   d10t10 candidate: COLMAP frame, units m, up z,
                                   Kabsch transform to poses_local (terra_local).

Mirrors scratch/r2/make_l0c_mesh.py conventions (fitted over all shared cameras;
residual reported; checkpoints are identity-by-construction, not independent).
"""
import csv
import json
import os
import sys

import numpy as np

REPO = "/home/guo/data2/worktrees/3D-Scene-Construct_m1"
sys.path.insert(0, os.path.join(REPO, "pipeline"))
sys.path.insert(0, os.path.join(REPO, "gate1"))
import colmap_io   # noqa: E402
import mesh_io     # noqa: E402
from g1_benchmark import kabsch  # noqa: E402

M1 = "/home/guo/data2/colmap_dense/m1"
M2IN = "/home/guo/data2/colmap_dense/m2/input"
MODEL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1/outA_prior/0"
POSES = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/gate3/poses_local.json"
FROZEN = "/home/guo/data2/colmap_dense/m1/frames.csv"
TRAIN_LIST = os.path.join(M1, "L1_fusion_train.txt")
MESH = os.path.join(M1, "meshed-poisson-d10t10_face_exclusion_candidate.ply")


def main():
    os.makedirs(M2IN, exist_ok=True)

    # --- L1 frames CSV: exact rows of the frozen table for the 340 train frames
    want = {l.strip() for l in open(TRAIN_LIST) if l.strip()}
    assert len(want) == 340, f"train list size {len(want)}"
    rows = list(csv.DictReader(open(FROZEN, encoding="utf-8")))
    sel = [r for r in rows if r["filename"] in want]
    assert len(sel) == 340, f"frozen table matched {len(sel)}"
    bad = [r for r in sel if r["split"] != "train"]
    assert not bad, f"non-train rows leaked: {bad[:3]}"
    fcsv = os.path.join(M2IN, "L1_frames.csv")
    with open(fcsv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sel)
    gi = {int(r["global_index"]) for r in sel}
    assert len(gi) == 340
    print(f"L1_frames.csv: 340 rows, splits={{{','.join(sorted({r['split'] for r in sel}))}}}, "
          f"regions={{{','.join(sorted({r['region'] for r in sel}))}}}")

    # --- Kabsch transform COLMAP model -> poses_local (terra_local)
    m = colmap_io.ColmapModel.load(MODEL)
    frames = json.load(open(POSES))["A"]["frames"]
    Mpts, Qpts = [], []
    for img in m.images.values():
        e = frames.get(img["name"])
        if e is None:
            continue
        Mpts.append(m.pose(img)[2])
        Qpts.append(np.asarray(e["C"], float))
    assert len(Mpts) == 1451, f"shared cameras {len(Mpts)}"
    R, t = kabsch(np.asarray(Mpts), np.asarray(Qpts))
    res = np.linalg.norm((R @ np.asarray(Mpts).T).T + t - np.asarray(Qpts), axis=1)
    fit = {"n": len(res), "P50": float(np.percentile(res, 50)),
           "P90": float(np.percentile(res, 90)), "max": float(res.max())}
    print("kabsch residual:", fit)
    assert fit["max"] < 1e-6, "rigid fit is not exact over shared cameras"
    M4 = np.eye(4)
    M4[:3, :3] = R
    M4[:3, 3] = t

    # --- mesh manifest for region A
    mesh = mesh_io.load_mesh(MESH)   # strict: the candidate must pass as-is
    digest = mesh_io.mesh_digest(mesh)
    V = np.asarray(mesh["vertices"], np.float64)
    F = np.asarray(mesh["faces"], np.int64)
    cp = [float(x) for x in V[len(V) // 2]]
    entry = {
        "path": MESH, "digest": digest,
        "coordinate_frame": "colmap_model", "units": "m", "up_axis": "z",
        "transform": {"type": "matrix4", "matrix": M4.tolist()},
        "target_frame": "terra_local_metric (poses_local.json)",
        "transform_fit": {
            "model": MODEL, "poses": POSES, "residual_m": fit,
            "independent": False,
            "note": "R,t fitted from all 1451 shared camera centres; residual "
                    "is zero by construction and is not an independent "
                    "control-point check."},
        "checkpoints": [{"mesh": cp, "model": [float(x) for x in (R @ np.asarray(cp) + t)]}],
        "provenance": {
            "milestone": "M1", "region": "L1",
            "fusion": "stereo_fusion geometric, 340 train frames, 5090 D:\\colmap_fullA\\L1_2048",
            "poisson": "depth 10 trim 10; 6 degenerate faces excluded explicitly "
                       "(meshed-poisson-d10t10_face_exclusion_candidate.ply)"},
        "vertices": int(len(V)), "faces": int(len(F)),
        "degenerate_faces": 0,
    }
    manifest = {"meshes": {"A": entry}}
    mpath = os.path.join(M2IN, "L1_mesh_manifest.json")
    json.dump(manifest, open(mpath, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"manifest: {mpath}")
    print(json.dumps({k: entry[k] for k in
                      ("vertices", "faces", "digest", "coordinate_frame")}, indent=1))


if __name__ == "__main__":
    main()
