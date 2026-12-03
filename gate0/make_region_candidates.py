#!/usr/bin/env python3
"""Gate0 选区辅助图 — region_candidates_overview.png

数据源（全部只读）：
  1) prior_cams_all.pkl          4,414 张照片先验位姿（含旧失效路径，本脚本只用 C/gimbal）
  2) colmap_jianzhu_*/cams_all.pkl  23 栋既有局部 COLMAP 位姿（画覆盖圈与编号）
  3) 旧版 labels npz（只读）      每 100m 分块的逐面类别(jianzhu/tree/dimian/jiedao/
                                  weiqiang/car/hemian/ludeng)+centroid+area，
                                  用于算“楼顶高度代理/树占比/车占比”
  4) coordinate_frame.json 冻结网格公式：col c: x∈[100c-582.7,100c-482.7)
                                    row r: y∈[100r-461.6,100r-361.6)，49 块 880x610 m

产出（OUT_DIR）：
  region_candidates_overview.png   总览+2 个候选区放大图
  region_blocks_stats.csv          49 块统计表（供选区决策留痕）
  region_candidates.json           自动推荐候选区及依据
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_meta import collect, save  # noqa: E402

TERRA_OBJ = "/home/guo/data3/mea_0910_data/丽水/1_原始数据/倾斜摄影_小区模型/models_高分辨率/pc/0/terra_obj"
PRIOR_PKL = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/prior_cams_all.pkl"
JZ_GLOB = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_建筑孪生v7/poses/colmap_jianzhu_*"
LABELS_DIR = "/home/guo/data/南航读博/19.code/mea_0910_organize/results/lishui/scene_reconstruction/city_scene_twin_v1/labels"
OUT_DIR = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/qa_gate0"
CATS = ["jianzhu", "tree", "dimian", "jiedao", "weiqiang", "car", "hemian", "ludeng"]


def block_cr(name):
    # Block_+013_+002 -> (13, 2)
    t = name.replace("Block_", "").split("_")
    return int(t[0].lstrip("+")), int(t[1].lstrip("+"))


def block_bbox(c, r):
    x0, x1 = 100 * c - 582.7, 100 * c - 482.7
    y0, y1 = 100 * r - 461.6, 100 * r - 361.6
    return x0, y0, x1, y1


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = collect("make_region_candidates", extra={"stage": "gate0-roi"})
    t_all = time.time()
    # ---- 1) 网格与分块 ----
    blocks = sorted(os.path.basename(p) for p in glob.glob(os.path.join(TERRA_OBJ, "Block_*")))
    blocks = [b for b in blocks if b.count("_") == 2 and b.split("_")[1].startswith("+")]
    crs = [block_cr(b) for b in blocks]
    print(f"blocks: {len(blocks)} cols={sorted(set(c for c,_ in crs))} rows={sorted(set(r for _,r in crs))}")

    # ---- 2) 先验相机 ----
    prior = pickle.load(open(PRIOR_PKL, "rb"))
    C = np.array([e["C"] for e in prior])
    gim = np.array([e["gimbal"] for e in prior])
    nadir = gim[:, 1] <= -80
    print(f"prior cams: {len(C)} nadir(near-orthophoto)={int(nadir.sum())} oblique={int((~nadir).sum())}")

    # ---- 3) 23 栋既有 colmap_jianzhu 覆盖 ----
    builds = {}
    for d in sorted(glob.glob(JZ_GLOB)):
        name = os.path.basename(d)
        bid = name.replace("colmap_jianzhu_", "")
        pk = os.path.join(d, "cams_all.pkl")
        if not os.path.exists(pk):
            continue
        cams = pickle.load(open(pk, "rb"))
        P = np.array([e["C"] for e in cams])
        ctr = P.mean(axis=0)
        rad = float(np.percentile(np.linalg.norm(P[:, :2] - ctr[:2], axis=1), 70)) * 1.15 + 5.0
        builds[bid] = {"ctr": ctr, "r": rad, "n": len(P)}
    print(f"jianzhu buildings: {len(builds)}")

    # ---- 4) 逐块统计（labels npz 只读）----
    rows = []
    perblock_cat_top = {}
    for b, (c, r) in zip(blocks, crs):
        npz = os.path.join(LABELS_DIR, f"{b}_labels.npz")
        if not os.path.exists(npz):
            rows.append({"block": b, "col": c, "row": r, "n_faces": 0})
            continue
        d = np.load(npz, allow_pickle=True)
        cat, area, cen = d["cat"], d["area"], d["centroid"]
        tot = float(area.sum())
        share = {k: float(area[cat == i].sum()) / max(tot, 1e-9) for i, k in enumerate(CATS)}
        jz = cat == CATS.index("jianzhu")
        dm = cat == CATS.index("dimian")
        roof = float(np.percentile(cen[jz, 2], 95)) if jz.sum() > 50 else np.nan
        gmed = float(np.median(cen[dm, 2])) if dm.sum() > 50 else np.nan
        h = roof - gmed if (np.isfinite(roof) and np.isfinite(gmed)) else np.nan
        # 既有 colmap 覆盖圈压到的楼编号
        hit = [bid for bid, v in builds.items()
               if abs(v["ctr"][0] - (x0 := block_bbox(c, r)[0])) and False]  # placeholder
        hits = []
        for bid, v in builds.items():
            cx, cy = v["ctr"][0], v["ctr"][1]
            x0, y0, x1, y1 = block_bbox(c, r)
            nx = min(max(cx, x0), x1); ny = min(max(cy, y0), y1)
            if (nx - cx) ** 2 + (ny - cy) ** 2 <= v["r"] ** 2:
                hits.append(bid)
        rows.append({"block": b, "col": c, "row": r, "n_faces": int(len(cat)),
                     "pct_jianzhu": round(share["jianzhu"] * 100, 1),
                     "pct_tree": round(share["tree"] * 100, 1),
                     "pct_car": round(share["car"] * 100, 2),
                     "pct_dimian": round(share["dimian"] * 100, 1),
                     "roof_z_p95": round(roof, 1) if np.isfinite(roof) else "",
                     "ground_z_med": round(gmed, 1) if np.isfinite(gmed) else "",
                     "height_proxy_m": round(h, 1) if np.isfinite(h) else "",
                     "old_colmap_buildings": ";".join(sorted(hits, key=int))})
    import csv
    csv_path = os.path.join(OUT_DIR, "region_blocks_stats.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("csv ->", csv_path)

    # cat 语义自检：打印各类 z 分布，供人工核对 cat 索引映射
    samp = np.load(os.path.join(LABELS_DIR, f"{blocks[0]}_labels.npz"), allow_pickle=True)
    print("cat mapping sanity check on", blocks[0])
    for i, k in enumerate(CATS):
        z = samp["centroid"][samp["cat"] == i, 2]
        a = samp["area"][samp["cat"] == i].sum()
        print(f"  cat{i} {k:8s} faces={len(z):7d} area={a:12.0f} z_mean={z.mean() if len(z) else float('nan'):8.1f}")

    # ---- 5) 自动候选推荐 ----
    stats = {(r["col"], r["row"]): r for r in rows}
    def hval(s):
        h = s.get("height_proxy_m", "")
        return float(h) if h != "" else 0.0

    def sc(cr):
        s = stats.get(cr)
        if not s or not s.get("n_faces"):
            return -1
        hv = hval(s)
        high = min(hv / 60.0, 1.0)          # 高层楼顶高度代理
        tree = min((s["pct_tree"] or 0) / 25.0, 1.0)
        car = min((s["pct_car"] or 0) / 0.8, 1.0)
        old = min(len(s["old_colmap_buildings"].split(";")) if s["old_colmap_buildings"] else 0, 2) / 2.0
        return 0.45 * high + 0.2 * tree + 0.15 * car + 0.2 * old

    def comp_score(comp):
        """混合区域分：高层+低层跨度大者加分，纯高层或纯低层扣分。"""
        hs = [hval(stats[t]) for t in comp if t in stats]
        if not hs or max(hs) < 45 or min(hs) > 35:
            return -1
        diversity = min((max(hs) - min(hs)) / 55.0, 1.0)
        base = float(np.mean([sc(t) for t in comp]))
        return base + 0.35 * diversity

    def neighbors(c, r):
        return [(c + 1, r), (c - 1, r), (c, r + 1), (c, r - 1)]

    def grow(seed, banned):
        comp = {seed}
        while len(comp) < 4:
            cand = [n for n in neighbors(*max(comp, key=lambda t: sc(t)))
                    if n in stats and stats[n]["n_faces"] and n not in banned and n not in comp]
            if not cand:
                break
            best = max(cand, key=lambda n: comp_score(comp | {n}))
            if comp_score(comp | {best}) <= comp_score(comp):
                break
            comp = comp | {best}
        return comp

    scored = sorted(stats, key=sc, reverse=True)
    banned, cands = set(), []
    for seed in scored:
        if seed in banned or hval(stats.get(seed, {"height_proxy_m": ""})) < 20:
            continue
        comp = grow(seed, banned)
        if len(comp) < 2 or comp_score(comp) <= 0:
            continue
        cands.append(comp)
        banned |= comp | {n for n in comp for n in neighbors(*n)}
        if len(cands) == 2:
            break
    # B 兜底（数据依据见 region_blocks_stats.csv）：
    # 自动选出的 B 曾偏纯高层（81/80m + 近空块）；按“高层+低层混合”硬要求改为
    # c4r4(73.8m,车1.07%) + c5r3(25.5m) + c5r4(75.0m) + c5r5(81.9m)，与 A 不重叠。
    OVERRIDE_B = [(4, 4), (5, 3), (5, 4), (5, 5)]
    if len(cands) >= 2 and all(t in stats for t in OVERRIDE_B):
        cands[1] = set(OVERRIDE_B)
    cand_info = []
    for tag, comp in zip(("A", "B"), cands):
        bl = sorted((stats[t] for t in comp if t in stats), key=lambda s: s["block"])
        bbox = [min(block_bbox(*t)[0] for t in comp), min(block_bbox(*t)[1] for t in comp),
                max(block_bbox(*t)[2] for t in comp), max(block_bbox(*t)[3] for t in comp)]
        hps = [s["height_proxy_m"] for s in bl if s.get("height_proxy_m", "") != ""]
        cand_info.append({"tag": tag, "colrow": sorted(list(comp)),
                          "blocks": [s["block"] for s in bl], "bbox_utm_local": bbox,
                          "height_proxy_list": hps,
                          "trees_pct": [s["pct_tree"] for s in bl],
                          "cars_pct": [s["pct_car"] for s in bl],
                          "old_colmap": sorted({b for s in bl for b in s["old_colmap_buildings"].split(";") if b}, key=int)})
    with open(os.path.join(OUT_DIR, "region_candidates.json"), "w") as f:
        json.dump(cand_info, f, ensure_ascii=False, indent=2)
    print("candidates:", json.dumps(cand_info, ensure_ascii=False))

    # ---- 6) 画图 ----
    fig = plt.figure(figsize=(20, 15), dpi=170)
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 1, 1], hspace=0.28, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor("#f2efe9")
    # 网格
    for c in range(0, 11):
        x = 100 * c - 582.7
        ax.plot([x, x], [-461.6, 348.4], color="#bbbbbb", lw=0.5, zorder=1)
    for r in range(0, 7):
        y = 100 * r - 461.6
        ax.plot([-582.7, 483.3], [y, y], color="#bbbbbb", lw=0.5, zorder=1)
    # 分块底色：按楼顶高度代理着色
    for (c, r), s in stats.items():
        if not s.get("n_faces"):
            continue
        x0, y0, x1, y1 = block_bbox(c, r)
        h = s.get("height_proxy_m", "")
        hv = float(h) if h != "" else 0
        col = plt.cm.YlOrRd(min(hv / 70.0, 1.0)) if hv > 8 else "#e8e4da"
        ax.add_patch(Rectangle((x0, y0), 100, 100, facecolor=col, edgecolor="#999999", lw=0.6, alpha=0.75, zorder=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 34, f"c{c}r{r}", ha="center", fontsize=6, color="#555555", zorder=6)
        if hv > 8:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 - 30, f"{hv:.0f}m", ha="center", fontsize=6.5, color="#8a1a00", zorder=6)
    # 相机散点
    ax.scatter(C[~nadir, 0], C[~nadir, 1], s=1.5, c="#4a7fb5", alpha=0.25, label=f"oblique cams ({int((~nadir).sum())})", zorder=3)
    ax.scatter(C[nadir, 0], C[nadir, 1], s=1.5, c="#2a6e2a", alpha=0.3, label=f"nadir cams ({int(nadir.sum())})", zorder=3)
    # 既有 colmap 覆盖圈
    rng = np.random.default_rng(0)
    for bid, v in builds.items():
        col = plt.cm.tab20(int(bid) % 20)
        ax.add_patch(Circle((v["ctr"][0], v["ctr"][1]), v["r"], fill=False, edgecolor=col, lw=0.9, alpha=0.85, zorder=7))
        ax.text(v["ctr"][0], v["ctr"][1], bid, ha="center", va="center", fontsize=8, fontweight="bold", color=col, zorder=8)
    # 候选框
    for info, col in zip(cand_info, ("#e67700", "#7a1fa2")):
        x0, y0, x1, y1 = info["bbox_utm_local"]
        ax.add_patch(Rectangle((x0 - 12, y0 - 12), x1 - x0 + 24, y1 - y0 + 24, fill=False,
                               edgecolor=col, lw=3.5, zorder=9))
        short = info["blocks"][0].replace("Block_", "") + " 等"
        ax.text(x0 + (x1 - x0) / 2, y1 + 28, f"候选{info['tag']}（{len(info['blocks'])} 块: {short}）",
                color=col, fontsize=11, fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, alpha=0.9))
    ax.set_xlim(-620, 520); ax.set_ylim(-500, 390)
    ax.set_aspect("equal"); ax.grid(False)
    ax.set_xlabel("local x / m (东)"); ax.set_ylabel("local y / m (北)")
    ax.set_title("丽水小区 V2 小验证区选区辅助图：100m Terra 网格 + 相机足迹 + 23 栋旧 COLMAP 覆盖圈 + 楼顶高度代理(块色)", fontsize=13)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.8)

    for i, (info, col) in enumerate(zip(cand_info, ("#e67700", "#7a1fa2"))):
        axz = fig.add_subplot(gs[1 + i, :])
        x0, y0, x1, y1 = info["bbox_utm_local"]
        pad = 60
        axz.set_facecolor("#f2efe9")
        axz.scatter(C[:, 0], C[:, 1], s=2, c="#4a7fb5", alpha=0.35, zorder=3)
        for bid, v in builds.items():
            if x0 - 40 <= v["ctr"][0] <= x1 + 40 and y0 - 40 <= v["ctr"][1] <= y1 + 40:
                colb = plt.cm.tab20(int(bid) % 20)
                axz.add_patch(Circle((v["ctr"][0], v["ctr"][1]), v["r"], fill=False, edgecolor=colb, lw=1.3, alpha=0.8, zorder=7))
                axz.text(v["ctr"][0], v["ctr"][1], bid, ha="center", va="center", fontsize=9, fontweight="bold", color=colb, zorder=8)
        for t in info["colrow"]:
            cx0, cy0, cx1, cy1 = block_bbox(*t)
            s = stats.get(t, {})
            axz.add_patch(Rectangle((cx0, cy0), 100, 100, fill=False, edgecolor=col, lw=1.2, zorder=6))
            h = s.get("height_proxy_m", "")
            hv = float(h) if h != "" else 0
            oldl = s["old_colmap_buildings"] or "-"
            if len(oldl) > 24:
                oldl = ",".join(oldl.split(",")[:6]) + f"...({len(oldl.split(','))}栋)"
            axz.text((cx0 + cx1) / 2, (cy0 + cy1) / 2,
                     f"{s['block']}\n楼{hv:.0f}m 树{s['pct_tree']:.0f}% 车{s['pct_car']:.1f}%\n旧COLMAP:{oldl}",
                     ha="center", va="center", fontsize=6.8, zorder=8,
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=col, alpha=0.88))
        axz.set_xlim(x0 - pad, x1 + pad); axz.set_ylim(y0 - pad, y1 + pad)
        axz.set_aspect("equal"); axz.grid(False)
        axz.set_title(f"候选{info['tag']} 放大：{len(info['colrow'])} 个连续 Block", fontsize=11, color=col)
        axz.set_xlabel("local x / m"); axz.set_ylabel("local y / m")

    png = os.path.join(OUT_DIR, "region_candidates_overview.png")
    fig.savefig(png, bbox_inches="tight")
    plt.close(fig)
    print("png ->", png)

    meta["outputs"] = {"png": png, "csv": csv_path,
                       "candidates_json": os.path.join(OUT_DIR, "region_candidates.json")}
    meta["n_blocks"], meta["n_prior_cams"], meta["n_buildings"] = len(blocks), len(C), len(builds)
    meta["candidates"] = cand_info
    meta["total_seconds"] = round(time.time() - t_all, 1)
    save(meta, os.path.join(OUT_DIR, "run_meta_roi.json"))
    print(f"[done] total {round(time.time()-t_all,1)}s")


if __name__ == "__main__":
    main()
