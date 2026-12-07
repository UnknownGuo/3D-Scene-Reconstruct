#!/usr/bin/env python3
"""Gate3 Step1 v2 — 补丁2 质量感知抽帧（labwire）。

相对 v1 的修复（对应 Gate0-3 复核报告 G3-5/G3-6）：
  1. 清晰度真正参与筛选：阈值 = max(MIN_SHARP, 候选清晰度 P10)，并记录
     `sharpness_below30` 与 `sharpness_filtered_out`，不再“只统计不过滤”。
  2. 贪心选帧后做“定点补帧”：先补 0 视角体素，再补“视角数>0 但两两方位角
     不足 25°”的体素；不再固定补“最清晰的 200 张”。
  3. 输出 zero_view_voxels / angle25_ok_ratio / backfill 统计，便于验收。
  4. 仍然只用 train ∩ in_region 的照片，冻结测试集零触碰。

输出：{A,B}/02_frames_selected.csv、{A,B}/02_voxel_coverage.json、
     02_frames_all_sharpness.csv、run_meta_step1.json
位姿约定：COLMAP 4.1 +z_cam 前向（与 g3_step3_vote 一致）。
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate1"))
from run_meta import collect, save  # noqa: E402
from g1_model_io import camera_centers, read_images_bin, qvec2rotmat  # noqa: E402
from g1_benchmark import kabsch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402

CFG = load_config()
PROJECT = CFG["project"]
PATHS = CFG["paths"]
FCFG = CFG["gate3"]["frame_select"]
G1 = PROJECT["gate1_dir"]
G2 = PROJECT["stage1_sem"]
OUT = PROJECT["stage1_sem"]
PHOTO_ROOT = PROJECT["photo_root"]
VOXEL = float(FCFG["voxel"])
MIN_PTS = int(FCFG["min_points"])
TARGET_VIEWS = int(FCFG["target_views"])
MIN_ANGLE = float(FCFG["min_angle"])
NEW_VOXEL_GAIN = int(FCFG["new_voxel_gain"])
ANGLE_GAIN = int(FCFG["angle_gain"])
CAP = int(FCFG["cap"])
D_MIN, D_MAX = float(FCFG["d_min"]), float(FCFG["d_max"])
CONE_DEG = float(FCFG["cone_deg"])
SHARP_PCT = float(os.environ.get("SHARP_PCT", FCFG["sharp_pct"]))
MIN_SHARP = float(os.environ.get("MIN_SHARP", FCFG["min_sharp"]))
MAX_BACKFILL = int(os.environ.get("MAX_BACKFILL", FCFG["max_backfill"]))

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
    man = {r["filename"]: r for r in csv.DictReader(open(f"{G2}/photo_split_manifest.csv"))}
    names = [n for n in C_model if n in man]
    M = np.array([C_model[n] for n in names])
    P = np.array([[float(man[n]["x"]), float(man[n]["y"]), float(man[n]["z"])] for n in names])
    R, t = kabsch(M, P)
    pts_local = (R @ pts3d.T).T + t
    poses = {}
    for iid, im in imgs.items():
        Rm = qvec2rotmat(im["qvec"]); Cm = -Rm.T @ im["tvec"]
        poses[im["name"]] = (Rm @ R.T, R @ Cm + t)
    return pts_local, poses, man


def main():
    meta = collect("g3_step1_frame_select", extra={"stage": "gate3-step1-v2"})
    t0 = time.time()
    os.makedirs(f"{OUT}/gate3", exist_ok=True)
    all_rows = []
    for tag in ("A", "B"):
        pts_local, poses, man = load_region_base(tag)
        gx = np.floor(pts_local[:, 0] / VOXEL).astype(np.int64)
        gy = np.floor(pts_local[:, 1] / VOXEL).astype(np.int64)
        gz = np.floor(pts_local[:, 2] / VOXEL).astype(np.int64)
        vox_pts = defaultdict(int)
        for k in zip(gx, gy, gz):
            vox_pts[k] += 1
        voxels = {k: np.array([k[0] * VOXEL + VOXEL / 2,
                               k[1] * VOXEL + VOXEL / 2,
                               k[2] * VOXEL + VOXEL / 2])
                  for k, c in vox_pts.items() if c >= MIN_PTS}
        vk = list(voxels.keys())
        V = np.array([voxels[k] for k in vk])
        print(f"{tag}: content voxels={len(V)} of {len(vox_pts)} cells", flush=True)

        cand_all = []
        for name, r in man.items():
            if r["split"] != "train":
                continue
            if r[f"in_region_{tag}"] != "1" or name not in poses:
                continue
            cand_all.append((name, r))
        print(f"{tag}: candidates={len(cand_all)}", flush=True)

        sh = {}
        for name, r in cand_all:
            sh[name] = sharpness(os.path.join(PHOTO_ROOT, r["flight"], r["filename"]))
            all_rows.append({"region": tag, "global_index": r["global_index"],
                             "filename": name, "sharpness": round(sh[name], 1)})
        sh_vals = np.array([sh[n] for n, _ in cand_all], dtype=np.float64)
        sharp_thr = max(MIN_SHARP, float(np.percentile(sh_vals, SHARP_PCT))) if len(sh_vals) else 0.0
        below30 = int((sh_vals < 30).sum())
        cand = [(n, r) for n, r in cand_all if sh[n] >= sharp_thr]
        if not cand:
            cand = [(n, r) for n, r in cand_all if sh[n] >= 0]
            print(f"{tag}: WARNING sharpness filter removed all; fallback to all", flush=True)
        cand.sort(key=lambda x: -sh[x[0]])
        print(f"{tag}: sharp_thr={sharp_thr:.1f} below30={below30} kept={len(cand)}", flush=True)

        # 预计算每个候选帧能看到哪些体素、方位角
        vis_cache = {}
        vox_cands = defaultdict(list)
        for name, r in cand:
            Rc, Cc = poses[name]
            rel = V - Cc
            d = np.linalg.norm(rel, axis=1)
            fwd = Rc[2, :]
            ang = np.degrees(np.arccos(np.clip((rel / np.maximum(d[:, None], 1e-9)) @ fwd, -1, 1)))
            vis = (d >= D_MIN) & (d <= D_MAX) & (ang <= CONE_DEG)
            idx = np.where(vis)[0]
            az = np.degrees(np.arctan2(rel[idx, 1], rel[idx, 0]))
            vis_cache[name] = (idx, az)
            for i, a in zip(idx, az):
                vox_cands[int(i)].append((name, float(a)))

        cov = defaultdict(list)
        selected = []
        sel_names = set()
        vox_views = np.zeros(len(V), int)
        angle_ok = np.zeros(len(V), bool)

        def add_frame(name):
            idx, az = vis_cache[name]
            for i, a in zip(idx, az):
                i = int(i)
                if len(cov[i]) < TARGET_VIEWS:
                    cov[i].append(float(a))
                    vox_views[i] += 1
                    if len(cov[i]) >= 2:
                        aa = np.array(cov[i])
                        dd = np.abs((aa[:, None] - aa[None, :] + 180) % 360 - 180)
                        if (dd[np.triu_indices(len(aa), 1)] >= MIN_ANGLE).any():
                            angle_ok[i] = True

        # 第一轮：贪心选帧（保留原来的覆盖率增益逻辑）
        for name, r in cand:
            if len(selected) >= CAP:
                break
            idx, az = vis_cache[name]
            new_v = int((vox_views[idx] == 0).sum())
            ang_gain = 0
            for i, a in zip(idx, az):
                i = int(i)
                if len(cov[i]) < TARGET_VIEWS and all(
                        abs((a - x + 180) % 360 - 180) >= MIN_ANGLE for x in cov[i]):
                    ang_gain += 1
            if new_v >= NEW_VOXEL_GAIN or ang_gain >= ANGLE_GAIN:
                selected.append((name, r, new_v, ang_gain, sh[name]))
                sel_names.add(name)
                add_frame(name)

        # 第二轮：定点补 0 视角体素
        extra = 0
        for i in np.where(vox_views == 0)[0]:
            if len(selected) >= CAP or extra >= MAX_BACKFILL:
                break
            best, best_key = None, None
            for name, a in vox_cands.get(int(i), []):
                if name in sel_names:
                    continue
                idx, _ = vis_cache[name]
                gain = int((vox_views[idx] == 0).sum())
                key = (gain, sh[name])
                if best_key is None or key > best_key:
                    best, best_key = name, key
            if best is not None:
                selected.append((best, man[best], 0, 0, sh[best]))
                sel_names.add(best)
                add_frame(best)
                extra += 1

        # 第三轮：定点补“有视角但两两方位角不足 25°”的体素
        for i in np.where((vox_views > 0) & (~angle_ok))[0]:
            if len(selected) >= CAP or extra >= MAX_BACKFILL:
                break
            if angle_ok[int(i)]:
                continue
            best, best_key = None, None
            for name, a in vox_cands.get(int(i), []):
                if name in sel_names:
                    continue
                if not any(abs((a - x + 180) % 360 - 180) >= MIN_ANGLE for x in cov[int(i)]):
                    continue
                idx, _ = vis_cache[name]
                gain = int((~angle_ok[idx]).sum())
                key = (gain, sh[name])
                if best_key is None or key > best_key:
                    best, best_key = name, key
            if best is not None:
                selected.append((best, man[best], 0, 0, sh[best]))
                sel_names.add(best)
                add_frame(best)
                extra += 1

        # 输出
        fieldnames = ["region", "global_index", "filename", "flight", "sharpness",
                      "new_voxels", "angle_gain", "split"]
        rows_out = [{"region": tag, "global_index": s[1]["global_index"], "filename": s[0],
                     "flight": s[1]["flight"], "sharpness": round(s[4], 1),
                     "new_voxels": s[2], "angle_gain": s[3],
                     "split": s[1]["split"]} for s in selected]
        with open(f"{OUT}/gate3/{tag}_02_frames_selected.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader(); w.writerows(rows_out)

        zero_view = int((vox_views == 0).sum())
        angle_ok_n = int(angle_ok.sum())
        stats = {
            "candidates": len(cand_all),
            "sharpness_threshold": round(sharp_thr, 2),
            "sharpness_below30": below30,
            "sharpness_filtered_out": len(cand_all) - len(cand),
            "selected_greedy": len(selected) - extra,
            "selected_extra_backfill": extra,
            "selected_total": len(selected),
            "content_voxels": len(V),
            "vox_views_hist": {str(k): int(v) for k, v in
                               zip(*np.unique(np.minimum(vox_views, 8), return_counts=True))},
            "zero_view_voxels": zero_view,
            "voxels_ge5_views": int((vox_views >= 5).sum()),
            "voxels_ge5_ratio": round(float((vox_views >= 5).mean()), 4),
            "angle25_ok_voxels": angle_ok_n,
            "voxels_angle25_ok_ratio": round(float(angle_ok.mean()), 4),
        }
        json.dump(stats, open(f"{OUT}/gate3/{tag}_02_voxel_coverage.json", "w"),
                  ensure_ascii=False, indent=2)
        print(tag, json.dumps(stats, ensure_ascii=False), flush=True)

    with open(f"{OUT}/gate3/02_frames_all_sharpness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    meta["total_seconds"] = round(time.time() - t0, 1)
    save(meta, f"{OUT}/gate3/run_meta_step1.json")
    print(f"[done] {round(time.time()-t0,1)}s", flush=True)


if __name__ == "__main__":
    main()
