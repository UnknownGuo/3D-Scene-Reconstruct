#!/usr/bin/env python3
"""导出两区精化位姿（路线A）到局部系 JSON，供 5090 的 Z-Buffer/投票使用。
含每帧：R_wc_local(3x3)、C_local、K(OPENCV 8参)、wh、global_index、split。
坐标链：R,t = kabsch(模型相机中心 → manifest 先验位置)；C_local = R C_model + t；
       R_wc_local = R_model_wc @ R.T（+z_cam 前向约定，与 Gate3 分割一致）。"""
import csv
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate1"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import camera_centers, read_images_bin, read_cameras_bin, qvec2rotmat  # noqa: E402
from g1_benchmark import kabsch  # noqa: E402

G1 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
G2 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"


def main():
    meta = collect("g3_export_poses", extra={"stage": "gate3-poses"})
    out = {}
    for tag in ("A", "B"):
        mdir = f"{G1}/out{tag}_prior/0"
        C_model, imgs = camera_centers(mdir)
        cams = read_cameras_bin(os.path.join(mdir, "cameras.bin"))
        K = cams[1]["params"]
        man = {r["filename"]: r for r in csv.DictReader(open(f"{G2}/photo_split_manifest.csv"))}
        names = [n for n in C_model if n in man]
        M = np.array([C_model[n] for n in names])
        P = np.array([[float(man[n]["x"]), float(man[n]["y"]), float(man[n]["z"])] for n in names])
        R, t = kabsch(M, P)
        entry = {"K": [float(x) for x in K], "wh": [int(cams[1]["width"]), int(cams[1]["height"])],
                 "chain_R": [[float(x) for x in row] for row in R], "chain_t": [float(x) for x in t],
                 "frames": {}}
        for iid, im in imgs.items():
            Rm = qvec2rotmat(im["qvec"])
            Cm = -Rm.T @ im["tvec"]
            entry["frames"][im["name"]] = {
                "R_wc": [[float(x) for x in row] for row in (Rm @ R.T)],
                "C": [float(x) for x in (R @ Cm + t)],
                "global_index": int(man[im["name"]]["global_index"]),
                "split": man[im["name"]]["split"],
            }
        out[tag] = entry
        print(tag, "frames:", len(entry["frames"]), flush=True)
    dst = f"{G2}/gate3/poses_local.json"
    json.dump(out, open(dst, "w"))
    meta["out"] = dst
    save(meta, f"{G2}/gate3/run_meta_poses.json")
    print("[done]", dst, flush=True)


if __name__ == "__main__":
    main()
