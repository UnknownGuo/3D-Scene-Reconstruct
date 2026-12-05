#!/usr/bin/env python3
"""Gate2 Step1 — 全局照片三分清单 + 两区 FPS 抽样 + contact_sheet 拼图。

1) photo_split_manifest.csv：全部 4414 张按拍摄顺序（架次序号→文件名）编号 i=0..4413，
   i%10==0 → test（冻结），i%10==5 → val，其余 train。附先验位姿与两区归属。
2) FPS 抽样：在每区 train∩入选 照片集合上做最远点采样（x,y,6*pitch 三维），
   A 区 15 张 + B 区 15 张 = 30 张代表视角。
3) contact_sheet.jpg：30 张缩略图 6×5 拼图（带 全局序号/区/俯仰角 标注），
   单张 1024px 缩略图存 01_sampled_views/。
"""
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402

PRIOR_PKL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl"
PHOTO_ROOT = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
G1 = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
OUT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
FLIGHT_ORDER = ["DJI_202607300833_001_溧水", "DJI_202607300833_002_溧水", "DJI_202607300833_003_溧水",
                "DJI_202607300924_004_溧水", "DJI_202607300924_005_溧水小区补充",
                "DJI_202607300924_006_溧水小区补充", "DJI_202607300924_007_溧水小区补充",
                "DJI_202607301015_008_溧水小区补充"]
PER_REGION = 15
PITCH_SCALE = 6.0


def fps(points, k, seed=0):
    """最远点采样：返回选中下标。points 已缩放。"""
    n = len(points)
    sel = [int(np.argmax(np.linalg.norm(points - points.mean(0), axis=1)))]
    d = np.linalg.norm(points - points[sel[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(points - points[i], axis=1))
    return sel


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "01_sampled_views"), exist_ok=True)
    meta = collect("g2_manifest_fps_sheet", extra={"stage": "gate2-step1"})
    t0 = time.time()
    prior = pickle.load(open(PRIOR_PKL, "rb"))
    # 全局顺序：架次序号 → 文件名
    order_map = {f: i for i, f in enumerate(FLIGHT_ORDER)}

    def key(e):
        rel = e["file"].replace("/home/guo/data2/Mea_data/小区/", "")
        flight, name = rel.split("/")
        return (order_map.get(flight, 99), name)
    prior_sorted = sorted(prior, key=key)
    # 两区归属（basename 级，from Gate1 audit）
    in_region = {"A": set(), "B": set()}
    for tag in ("A", "B"):
        for r in csv.DictReader(open(f"{G1}/{tag}/01_rtk_audit.csv")):
            if r["in_sfm"] == "1":
                in_region[tag].add(r["file"].split("/")[-1])
    # manifest
    rows = []
    for i, e in enumerate(prior_sorted):
        rel = e["file"].replace("/home/guo/data2/Mea_data/小区/", "")
        flight, name = rel.split("/")
        nm = name
        rows.append({
            "global_index": i, "flight": flight, "filename": nm,
            "split": "test" if i % 10 == 0 else ("val" if i % 10 == 5 else "train"),
            "x": round(float(e["C"][0]), 3), "y": round(float(e["C"][1]), 3), "z": round(float(e["C"][2]), 3),
            "gimbal_pitch": e["gimbal"][1], "rtk_flag": e["rtk_flag"],
            "in_region_A": int(nm in in_region["A"]), "in_region_B": int(nm in in_region["B"]),
        })
    csv_path = os.path.join(OUT, "photo_split_manifest.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    split_cnt = Counter(r["split"] for r in rows)
    print("manifest:", len(rows), dict(split_cnt), flush=True)
    # FPS：每区 train ∩ 入选
    sampled = {}
    for tag in ("A", "B"):
        cand = [r for r in rows if r["split"] == "train" and r[f"in_region_{tag}"] == 1]
        P = np.array([[r["x"], r["y"], PITCH_SCALE * r["gimbal_pitch"]] for r in cand])
        sel = fps(P, PER_REGION)
        sampled[tag] = [cand[i] for i in sel]
        print(f"FPS {tag}: {len(sel)} of {len(cand)}", flush=True)
    # 拼图 6×5
    items = [("A", r) for r in sampled["A"]] + [("B", r) for r in sampled["B"]]
    for _, r in items:
        r["rel"] = f"{r['flight']}/{r['filename']}"
    CELL_W, CELL_H = 660, 440
    COLS = 6
    ROWS = (len(items) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL_W, ROWS * (CELL_H + 34)), (240, 238, 232))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22)
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    for k, (tag, r) in enumerate(items):
        cx, cy = (k % COLS) * CELL_W, (k // COLS) * (CELL_H + 34)
        gi = r["global_index"]; pit = r["gimbal_pitch"]
        p = os.path.join(PHOTO_ROOT, r["rel"])
        try:
            im = Image.open(p)
            im.thumbnail((CELL_W - 8, CELL_H - 8))
            sheet.paste(im, (cx + 4, cy + 30))
        except Exception as ex:  # noqa: BLE001
            print("img err", rel, ex, flush=True)
        label = "[" + str(k+1).zfill(2) + "] " + tag + "区 g" + str(gi) + " 俯仰" + str(round(pit)) + "°"
        draw.rectangle([cx, cy, cx + CELL_W, cy + 30], fill=(30, 30, 30))
        draw.text((cx + 8, cy + 3), label, fill=(255, 220, 80), font=font)
    sheet_path = os.path.join(OUT, "01_sampled_views", "contact_sheet.jpg")
    sheet.save(sheet_path, quality=88)
    # 单张缩略图
    thumbs = []
    for k, (tag, r) in enumerate(items):
        p = os.path.join(PHOTO_ROOT, r["rel"])
        im = Image.open(p)
        im.thumbnail((1024, 1024))
        tp = os.path.join(OUT, "01_sampled_views", "thumb_" + str(k+1).zfill(2) + "_" + tag + "_g" + str(gi) + ".jpg")
        im.save(tp, quality=86)
        thumbs.append({"rank": k + 1, "region": tag, "global_index": r["global_index"],
                       "flight": r["flight"], "filename": r["filename"],
                       "pitch": r["gimbal_pitch"], "thumb": tp})
    fps_json = os.path.join(OUT, "01_sampled_views", "fps_selection.json")
    json.dump({"pitch_scale": PITCH_SCALE, "per_region": PER_REGION,
               "sampled": thumbs, "manifest": csv_path}, open(fps_json, "w"), ensure_ascii=False, indent=2)
    meta["split_counts"] = dict(split_cnt)
    meta["outputs"] = {"manifest": csv_path, "contact_sheet": sheet_path, "fps_json": fps_json}
    meta["total_seconds"] = round(time.time() - t0, 1)
    save(meta, os.path.join(OUT, "run_meta_step1.json"))
    print(f"[done] {round(time.time()-t0,1)}s", flush=True)


if __name__ == "__main__":
    main()
