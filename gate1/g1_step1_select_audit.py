#!/usr/bin/env python3
"""Gate1 Step1 — 验证区选片 + RTK XMP 审计 + 局部坐标链统一。

选片规则（验收官 Gate1 细则 1）：
  1) 相机位置落在目标 Block 组外扩 90 m 缓冲盒内；或
  2) 相机在盒外但中心视射线在 [0,350] m 内与盒(+40 m 外扩)相交（保外拍高楼的立面视角）。
剔除：XMP RtkFlag != 50 的照片（保留进 CSV 并标记，不入空三）。
坐标链：XMP --pyproj EPSG:32650-- 减冻结原点 [687571.328, 3510032.541, 132.204]。
输出（OUT/{A,B}/）：
  01_rtk_audit.csv        逐照片审计表
  image_list.txt          入空三的照片清单（相对照片根目录）
  run_meta_step1.json     选区与审计统计（Python 直接写 JSON）
  01_rtk_trajectory.png   两区轨迹图
"""
import csv
import json
import os
import pickle
import re
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gate0"))
from run_meta import collect, save  # noqa: E402
from pyproj import Transformer  # noqa: E402

PRIOR_PKL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl"
PHOTO_ROOT_OLD = "/home/guo/data2/Mea_data/小区"
PHOTO_ROOT = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
OUT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
ORIGIN = np.array([687571.328, 3510032.541, 132.204])
TR = Transformer.from_crs("EPSG:4326", "EPSG:32650", always_xy=True)

REGIONS = {
    "A": {"blocks": [(8, 3), (8, 4), (8, 5), (9, 4)],
          "bbox": [217.3, -161.6, 417.3, 138.4]},
    "B": {"blocks": [(4, 4), (5, 3), (5, 4), (5, 5)],
          "bbox": [-182.7, -161.6, 17.3, 138.4]},
}
BUFFER_M = 90.0
RAY_M = 350.0


def ray_hits_bbox(C, d, box, tmax=RAY_M, pad=40.0):
    lo = np.array([box[0] - pad, box[1] - pad, -1e9])
    hi = np.array([box[2] + pad, box[3] + pad, 1e9])
    if np.all(C >= lo) and np.all(C <= hi):
        return True
    t0, t1 = 0.0, tmax
    for i in range(2):
        if abs(d[i]) < 1e-9:
            if C[i] < lo[i] or C[i] > hi[i]:
                return False
        else:
            a, b = (lo[i] - C[i]) / d[i], (hi[i] - C[i]) / d[i]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if t0 > t1:
                return False
    return t1 >= 0


def parse_xmp(path):
    """读 JPEG 头部 XMP（APP1，一般在文件前 64KB）。"""
    try:
        with open(path, "rb") as f:
            head = f.read(131072)
        flag = re.search(rb'drone-dji:RtkFlag="\s*([0-9]+)', head)
        lat = re.search(rb'drone-dji:(?:Gps)?Latitude="\s*([-\+0-9.]+)', head)
        lon = re.search(rb'drone-dji:(?:Gps)?Longitude="\s*([-\+0-9.]+)', head)
        alt = re.search(rb'drone-dji:AbsoluteAltitude="\s*([-\+0-9.]+)', head)
        return {
            "rtk_flag": flag.group(1).decode() if flag else "",
            "lat": float(lat.group(1)) if lat else None,
            "lon": float(lon.group(1)) if lon else None,
            "alt_abs": float(alt.group(1)) if alt else None,
        }
    except Exception as e:  # noqa: BLE001
        return {"rtk_flag": f"ERR:{type(e).__name__}", "lat": None, "lon": None, "alt_abs": None}


def to_local(lat, lon, alt):
    e, n = TR.transform(lon, lat)
    return e - ORIGIN[0], n - ORIGIN[1], (alt if alt is not None else np.nan) - ORIGIN[2]


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = collect("g1_step1_select_audit", extra={"stage": "gate1-step1"})
    t_all = time.time()
    prior = pickle.load(open(PRIOR_PKL, "rb"))
    print(f"prior cams: {len(prior)}", flush=True)
    stats = {}
    sel_index = {}
    for tag, R in REGIONS.items():
        box = R["bbox"]
        sel = []
        rows = []
        for e in prior:
            C = e["C"]
            d = -e["Rw2c"][2, :]
            inbuf = (C[0] >= box[0] - BUFFER_M and C[0] <= box[2] + BUFFER_M and
                     C[1] >= box[1] - BUFFER_M and C[1] <= box[3] + BUFFER_M)
            ray = ray_hits_bbox(C, d, box)
            if not (inbuf or ray):
                continue
            rel = e["file"].replace(PHOTO_ROOT_OLD + "/", "")
            local_path = os.path.join(PHOTO_ROOT, rel)
            xmp = parse_xmp(local_path)
            if xmp["lat"] is not None:
                lx, ly, lz = to_local(xmp["lat"], xmp["lon"], xmp["alt_abs"])
            else:
                lx = ly = lz = None
            if lx is not None and not np.isnan(lx):
                d3 = float(np.sqrt((lx - C[0]) ** 2 + (ly - C[1]) ** 2 + (lz - C[2]) ** 2))
            else:
                d3 = None
            keep = xmp["rtk_flag"] == "50" and d3 is not None and d3 < 3.0
            if keep:
                sel.append(rel)
            rows.append({
                "file": rel, "region": tag, "prior_x": round(float(C[0]), 3),
                "prior_y": round(float(C[1]), 3), "prior_z": round(float(C[2]), 3),
                "gimbal_pitch": e["gimbal"][1],
                "in_buffer": int(inbuf), "ray_hit": int(ray),
                "xmp_rtk_flag": xmp["rtk_flag"], "xmp_lat": xmp["lat"], "xmp_lon": xmp["lon"],
                "xmp_alt_abs": xmp["alt_abs"],
                "local_x": round(lx, 3) if lx is not None else "",
                "local_y": round(ly, 3) if ly is not None else "",
                "local_z": round(lz, 3) if lz is not None else "",
                "prior_delta_m": round(d3, 3) if d3 is not None else "",
                "in_sfm": int(keep),
            })
        sub = [r for r in rows if r["in_sfm"] == 1]
        flags = {}
        for r in rows:
            flags[r["xmp_rtk_flag"]] = flags.get(r["xmp_rtk_flag"], 0) + 1
        dd = np.array([r["prior_delta_m"] for r in sub], dtype=float)
        stats[tag] = {
            "candidates_buffer_or_ray": len(rows), "selected_for_sfm": len(sub),
            "rtk_flags": flags,
            "xmp_vs_prior_delta_P50_m": round(float(np.nanpercentile(dd, 50)), 3),
            "xmp_vs_prior_delta_P90_m": round(float(np.nanpercentile(dd, 90)), 3),
            "blocks": [list(b) for b in R["blocks"]], "bbox": box, "buffer_m": BUFFER_M,
        }
        print(tag, json.dumps(stats[tag], ensure_ascii=False), flush=True)
        od = os.path.join(OUT, tag)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "01_rtk_audit.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        with open(os.path.join(od, "image_list.txt"), "w") as f:
            f.write("\n".join(sel) + "\n")
        sel_index[tag] = sel
    # 轨迹图
    fig, ax = plt.subplots(figsize=(16, 11), dpi=150)
    ax.set_facecolor("#f2efe9")
    for c in range(0, 11):
        x = 100 * c - 582.7
        ax.plot([x, x], [-461.6, 348.4], color="#bbbbbb", lw=0.5)
    for r in range(0, 7):
        y = 100 * r - 461.6
        ax.plot([-582.7, 483.3], [y, y], color="#bbbbbb", lw=0.5)
    C = np.array([e["C"] for e in prior])
    gim = np.array([e["gimbal"] for e in prior])
    nadir = gim[:, 1] <= -80
    rel2idx = {e["file"].replace(PHOTO_ROOT_OLD + "/", ""): i for i, e in enumerate(prior)}
    insel = np.zeros(len(C), bool)
    for tag in REGIONS:
        for rel in sel_index[tag]:
            insel[rel2idx[rel]] = True
    ax.scatter(C[~nadir & ~insel, 0], C[~nadir & ~insel, 1], s=1.2, c="#9db4c8", alpha=0.4, label="未入选斜拍")
    ax.scatter(C[nadir & ~insel, 0], C[nadir & ~insel, 1], s=1.2, c="#c9d6bd", alpha=0.5, label="未入选近正射")
    ax.scatter(C[insel, 0], C[insel, 1], s=2.5, c="#d62728", alpha=0.85, label=f"入选空三 ({int(insel.sum())})")
    for tag, R in REGIONS.items():
        b = R["bbox"]
        col = "#e67700" if tag == "A" else "#7a1fa2"
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=col, lw=2.5))
        ax.add_patch(Rectangle((b[0] - BUFFER_M, b[1] - BUFFER_M), b[2] - b[0] + 2 * BUFFER_M,
                               b[3] - b[1] + 2 * BUFFER_M, fill=False, edgecolor=col, lw=1.2, ls="--"))
        ax.text((b[0] + b[2]) / 2, b[3] + 20, f"候选{tag}（实线=Block组，虚线=+{BUFFER_M:.0f}m缓冲）",
                color=col, fontsize=10, fontweight="bold")
    ax.set_xlim(-620, 520); ax.set_ylim(-500, 390)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Gate1 Step1：A/B 验证区选片与 RTK 轨迹（红色=入选空三）", fontsize=12)
    ax.set_xlabel("local x / m (东)"); ax.set_ylabel("local y / m (北)")
    png = os.path.join(OUT, "01_rtk_trajectory.png")
    fig.savefig(png, bbox_inches="tight"); plt.close(fig)
    meta["stats"] = stats
    meta["outputs"] = {"trajectory_png": png}
    meta["total_seconds"] = round(time.time() - t_all, 1)
    save(meta, os.path.join(OUT, "run_meta_step1.json"))
    print(f"[done] {round(time.time()-t_all,1)}s", flush=True)


if __name__ == "__main__":
    main()
