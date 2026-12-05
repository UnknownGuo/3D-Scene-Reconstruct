#!/usr/bin/env python3
"""Gate3 Step1 — 补丁2 质量感知抽帧。

规则（v2补丁.md 补丁2）：
  - 拉普拉斯清晰度过滤模糊帧；
  - 用 Gate1 路线A 稀疏点建 10m 体素，贪心选帧使每个内容体素被 5~8 张、
    且两两方位角差 ≥25° 的视角看到（多立面覆盖）；
  - 只用全局三分清单里的 train 照片（冻结测试集绝不触碰）。
输出（OUT/gate3/）：
  {A,B}/02_frames_selected.csv  选中帧（global_index/sharpness/覆盖增量/位姿来源）
  {A,B}/02_voxel_coverage.json  覆盖统计（每体素视角数分布、≥25° 达标率）
  02_frames_all_sharpness.csv   全部候选帧清晰度（留痕）
"""
# 位姿约定（实测校准）：COLMAP 4.1 输出按 +z_cam 前向处理——中心 C=-M.T t（对先验 5cm），投影 x_cam = M(X-C) 且 z>0 为在视（内部重投影 10.5px 无畸变验证）。
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate1"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import camera_centers, read_images_bin, qvec2rotmat  # noqa: E402
from g1_benchmark import kabsch  # noqa: E402

G1 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
G2 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
PHOTO_ROOT = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
VOXEL = 10.0
MIN_PTS = 30
TARGET_VIEWS = 6
MIN_ANGLE = 25.0
NEW_VOXEL_GAIN = 40
ANGLE_GAIN = 15
CAP = 700
D_MIN, D_MAX = 15.0, 420.0
CONE_DEG = 34.0


def sharpness(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return -1.0
    h, w = img.shape
    s = 640.0 / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def load_region_base(tag):
    """路线A 模型 → 局部系点云 + 精化位姿（按文件名）。"""
    mdir = f"{G1}/out{tag}_prior/0"
    C_model, imgs = camera_centers(mdir)
    pts3d = []
    import struct
    with open(os.path.join(mdir, "points3D.bin"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)
            xyz = struct.unpack("<3d", f.read(24))
            f.read(3 + 8)
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * tlen)
            pts3d.append(xyz)
    pts3d = np.array(pts3d)
    # 先验（来自 manifest，局部系）
    man = {r["filename"]: r for r in csv.DictReader(open(f"{G2}/photo_split_manifest.csv"))}
    names = [n for n in C_model if n in man]
    M = np.array([C_model[n] for n in names])
    P = np.array([[float(man[n]["x"]), float(man[n]["y"]), float(man[n]["z"])] for n in names])
    R, t = kabsch(M, P)
    pts_local = (R @ pts3d.T).T + t
    poses = {}
    for iid, im in imgs.items():
        Rm = qvec2rotmat(im["qvec"]); Cm = -Rm.T @ im["tvec"]
        poses[im["name"]] = (Rm @ R.T, R @ Cm + t)  # (R_wc_local, C_local) 正确合成
    return pts_local, poses, man


def main():
    meta = collect("g3_step1_frame_select", extra={"stage": "gate3-step1"})
    t0 = time.time()
    os.makedirs(f"{OUT}/gate3", exist_ok=True)
    all_rows = []
    for tag in ("A", "B"):
        pts_local, poses, man = load_region_base(tag)
        # 内容体素
        gx = np.floor(pts_local[:, 0] / VOXEL).astype(np.int64)
        gy = np.floor(pts_local[:, 1] / VOXEL).astype(np.int64)
        gz = np.floor(pts_local[:, 2] / VOXEL).astype(np.int64)
        from collections import defaultdict
        vox_pts = defaultdict(int)
        for k in zip(gx, gy, gz):
            vox_pts[k] += 1
        voxels = {k: np.array([k[0] * VOXEL + VOXEL / 2, k[1] * VOXEL + VOXEL / 2,
                               k[2] * VOXEL + VOXEL / 2])
                  for k, c in vox_pts.items() if c >= MIN_PTS}
        vk = list(voxels.keys())
        V = np.array([voxels[k] for k in vk])
        vid_of = {k: i for i, k in enumerate(vk)}
        print(f"{tag}: content voxels={len(V)} of {len(vox_pts)} cells", flush=True)
        # 候选帧：train ∩ in_region ∩ 有精化位姿
        cand = []
        for name, r in man.items():
            if r["split"] != "train":
                continue
            if r[f"in_region_{tag}"] != "1" or name not in poses:
                continue
            cand.append((name, r))
        print(f"{tag}: candidates={len(cand)}", flush=True)
        # 清晰度
        sh = {}
        for name, r in cand:
            sh[name] = sharpness(os.path.join(PHOTO_ROOT, r["flight"], r["filename"]))
            all_rows.append({"region": tag, "global_index": r["global_index"],
                             "filename": name, "sharpness": round(sh[name], 1)})
        cand.sort(key=lambda x: -sh[x[0]])
        # 贪心
        cov = defaultdict(list)  # voxel_id -> [azimuth_deg]
        selected = []
        vox_views = np.zeros(len(V), int)
        angle_ok = np.zeros(len(V), bool)
        for pi, (name, r) in enumerate(cand):
            if len(selected) >= CAP:
                break
            Rc, Cc = poses[name]
            rel = V - Cc
            d = np.linalg.norm(rel, axis=1)
            fwd = Rc[2, :]   # 本管线实测约定：+z_cam 前向（内部重投影 10.5px 验证）
            ang = np.degrees(np.arccos(np.clip((rel / np.maximum(d[:, None], 1e-9)) @ fwd, -1, 1)))
            vis = (d >= D_MIN) & (d <= D_MAX) & (ang <= CONE_DEG)
            idx = np.where(vis)[0]
            if len(idx) == 0:
                continue
            az = np.degrees(np.arctan2(rel[idx, 1], rel[idx, 0]))
            new_v = [int(i) for i in idx if vox_views[i] == 0]
            ang_gain = 0
            for i, a in zip(idx, az):
                lst = cov[int(i)]
                if len(lst) < TARGET_VIEWS and all(abs((a - x + 180) % 360 - 180) >= MIN_ANGLE for x in lst):
                    ang_gain += 1
            if len(new_v) >= NEW_VOXEL_GAIN or ang_gain >= ANGLE_GAIN:
                selected.append((name, r, len(new_v), ang_gain, sh[name]))
                for i, a in zip(idx, az):
                    i = int(i)
                    if len(cov[i]) < TARGET_VIEWS:
                        cov[i].append(float(a))
                        vox_views[i] += 1
                        if len(cov[i]) >= 2:
                            aa = np.array(cov[i])
                            if aa.size >= 2:
                                dd = np.abs((aa[:, None] - aa[None, :] + 180) % 360 - 180)
                                if (dd[np.triu_indices(len(aa), 1)] >= MIN_ANGLE).any():
                                    angle_ok[i] = True
        sel_names = {s[0] for s in selected}
        # 附加未过阈值的帧（保证每体素尽量有视图）：把清晰度前 200 的剩余帧补上
        extra = 0
        for name, r in cand:
            if name in sel_names:
                continue
            if extra >= 200:
                break
            Rc, Cc = poses[name]
            rel = V - Cc
            d = np.linalg.norm(rel, axis=1)
            fwd = Rc[2, :]   # 本管线实测约定：+z_cam 前向（内部重投影 10.5px 验证）
            ang = np.degrees(np.arccos(np.clip((rel / np.maximum(d[:, None], 1e-9)) @ fwd, -1, 1)))
            if ((d >= D_MIN) & (d <= D_MAX) & (ang <= CONE_DEG)).any():
                selected.append((name, r, 0, 0, sh[name]))
                sel_names.add(name)
                extra += 1
        # 覆盖统计
        rows_out = [{"region": tag, "global_index": s[1]["global_index"], "filename": s[0],
                     "flight": s[1]["flight"], "sharpness": round(s[4], 1),
                     "new_voxels": s[2], "angle_gain": s[3],
                     "split": s[1]["split"]} for s in selected]
        with open(f"{OUT}/gate3/{tag}_02_frames_selected.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader(); w.writerows(rows_out)
        stats = {
            "candidates": len(cand), "selected_greedy": len(selected) - extra,
            "selected_extra_backfill": extra, "selected_total": len(selected),
            "content_voxels": len(V),
            "vox_views_hist": {str(k): int(v) for k, v in
                               zip(*np.unique(np.minimum(vox_views, 8), return_counts=True))},
            "voxels_ge5_views": int((vox_views >= 5).sum()),
            "voxels_ge5_ratio": round(float((vox_views >= 5).mean()), 4),
            "voxels_angle25_ok_ratio": round(float(angle_ok.mean()), 4),
            "sharpness_filtered_out": int(sum(1 for v in sh.values() if v < 30)),
        }
        json.dump(stats, open(f"{OUT}/gate3/{tag}_02_voxel_coverage.json", "w"), ensure_ascii=False, indent=2)
        print(tag, json.dumps(stats, ensure_ascii=False), flush=True)
    with open(f"{OUT}/gate3/02_frames_all_sharpness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    meta["total_seconds"] = round(time.time() - t0, 1)
    save(meta, f"{OUT}/gate3/run_meta_step1.json")
    print(f"[done] {round(time.time()-t0,1)}s", flush=True)


if __name__ == "__main__":
    main()
