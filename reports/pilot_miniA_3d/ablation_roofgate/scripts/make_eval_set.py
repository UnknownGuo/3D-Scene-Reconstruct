#!/usr/bin/env python3
"""Stage-5 eval set: 350 faces stratified by CHANGE TYPE (A -> C2 -> C2D), area-weighted.

Outputs (under ablation_roofgate/eval_set/):
  sample_faces.csv     sampled faces + labels of A/C2/C2D + geometry + evidence
  blank_labels.csv     face_id, stratum, human_label, judgeability   (empty, for the user)
  card_index.csv       face_id -> card file, frame, pixel
  cards/*.jpg          350 review cards (photo crop + A/C2/C2D labels, no ground truth)
  README.md            how the sample was drawn
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
OUT = f"{R}/eval_set"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
PHOTO_ROOT = "/home/guo/data3/dji_data/溧水/倾斜摄影/小区"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"
SEED = 20261210
N_PER = 50

V = json.load(open(f"{PILOT}/gate/gate2/01_scene_vocab.json", encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(V["classes"], key=lambda c: c["class_id"])]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
NAME = {0: "unknown", **{i + 1: c for i, c in enumerate(CLASSES)}}
ZH = {"unknown": "未知", "building_facade_concrete": "建筑立面(混凝土)", "asphalt_road": "沥青道路",
      "sidewalk_pavement": "人行道铺装", "tree_canopy": "树冠", "shrub_hedge": "灌木绿篱",
      "grass_lawn": "草坪", "farmland_plot": "农田", "bare_soil_land": "裸土",
      "car": "汽车", "pedestrian_bridge": "人行天桥", "traffic_utility_pole": "电杆/交通杆",
      "street_lamp": "路灯", "metal_fence_railing": "金属栏杆", "construction_site_fence": "施工围挡",
      "brick_compound_wall": "砖围墙", "building_facade_glass": "玻璃幕墙",
      "balcony_railing_metal": "阳台栏杆", "rooftop_structures": "屋顶构筑物",
      "water_pond": "水面", "sports_court": "球场"}
SMALL = ["car", "pedestrian_bridge", "traffic_utility_pole", "street_lamp",
         "metal_fence_railing", "construction_site_fence"]


def lean(path):
    Vv, Ff = [], []
    for line in open(path, errors="ignore"):
        if line[:2] == "v ":
            a = line.split(); Vv.append((float(a[1]), float(a[2]), float(a[3])))
        elif line[:2] == "f ":
            a = line.split(); Ff.append((int(a[1].split("/")[0]) - 1, int(a[2].split("/")[0]) - 1,
                                         int(a[3].split("/")[0]) - 1))
    return np.asarray(Vv), np.asarray(Ff)


Vv, Ff = lean(OBJ)
fn = np.cross(Vv[Ff[:, 1]] - Vv[Ff[:, 0]], Vv[Ff[:, 2]] - Vv[Ff[:, 0]])
ar = np.linalg.norm(fn, axis=1) / 2
nz = np.abs(fn[:, 2]) / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
fc = Vv[Ff].mean(1)
zg = float(np.percentile(Vv[:, 2], 1.0))
NF = len(Ff)

L = {
    "A": np.load(f"{PILOT}/miniA_04_mesh_attributes.npz"),
    "C2": np.load(f"{R}/ablation_C2/miniA_04_mesh_attributes.npz"),
    "C2D": np.load(f"{R}/ablation_C2_D/miniA_04_mesh_attributes.npz"),
}
lab = {k: v["label_id"].astype(np.int32) for k, v in L.items()}
evi = {k: v["evidence_type"].astype(np.int32) for k, v in L.items()}
cv = {k: v["class_view_count"].astype(np.int32) for k, v in L.items()}
B = CID["building_facade_concrete"]

roof = (nz > 0.8) & (fc[:, 2] >= -58.0)
ground = (nz > 0.8) & (fc[:, 2] <= zg + 2.0)
facade = (nz < 0.5) & (fc[:, 2] > zg + 2.0)
other = ~(roof | ground | facade)

small_ids = [CID[c] for c in SMALL]
STRATA = [
    ("S1_roof_gain", "屋顶 A→C2 变建筑", roof & (lab["A"] != lab["C2"]) & (lab["C2"] == B)),
    ("S2_upper_gain", "高处非屋顶 A→C2 变建筑", (~roof) & (lab["A"] != lab["C2"]) & (lab["C2"] == B)),
    ("S3_demoted", "C2→C2D 被置 unknown", (lab["C2D"] == 0) & (lab["C2"] > 0)),
    ("S4_roof_kept", "屋顶未变非建筑（对照）", roof & (lab["A"] == lab["C2"]) & (lab["C2"] != B)),
    ("S5_facade_building", "立面建筑未变（对照）", facade & (lab["A"] == lab["C2"]) & (lab["C2"] == B)),
    ("S6_ground_kept", "地面未变（对照）", ground & (lab["A"] == lab["C2"]) & (lab["C2D"] == lab["A"])),
    ("S7_small_kept", "小类保留（cv≥2）", np.isin(lab["C2D"], small_ids) & (lab["C2D"] == lab["C2"])),
]

rng = np.random.default_rng(SEED)
picked = []
summary = []
for key, desc, m in STRATA:
    idx = np.flatnonzero(m)
    area = ar[idx]
    tot = area.sum()
    n = min(N_PER, len(idx))
    if len(idx) == 0:
        summary.append([key, desc, 0, 0.0, 0]); continue
    order = np.argsort(idx)
    idx = idx[order]; area = area[order]
    cum = np.cumsum(area)
    step = tot / n
    start = rng.uniform(0, step)
    sel = []
    for k in range(n):
        target = start + k * step
        j = int(np.searchsorted(cum, target))
        j = min(j, len(idx) - 1)
        sel.append(idx[j])
    picked.extend([(key, desc, int(f)) for f in sel])
    summary.append([key, desc, int(m.sum()), round(float(tot), 1), len(sel)])

print("strata:")
for r in summary:
    print("  ", r)

# ---------- 稀疏票索引 ----------
S = np.load(f"{R}/sparse_votes/vote_sparse.npz")
sf = S["face_id"].astype(np.int64)
order = np.argsort(sf, kind="stable")
sf_sorted = sf[order]
best = {}
frames_a = S["frame_id"][order]; cls_a = S["class_id"][order]
w_a = S["w_sum"][order]; rej_a = S["gate_rejected"][order]
u_a = S["u_rep"][order]; v_a = S["v_rep"][order]
cos_a = S["cos_mean"].astype(np.float32)[order]


def best_row(face):
    lo = np.searchsorted(sf_sorted, face, "left")
    hi = np.searchsorted(sf_sorted, face, "right")
    if lo == hi:
        return None
    sl = slice(lo, hi)
    acc = rej_a[sl] == 0
    if acc.any():
        # 选“最正对”的一帧（|cos| 最大），同分时取权重大
        sc = cos_a[sl][acc] * 1e6 + w_a[sl][acc]
        j = int(np.argmax(sc))
        ks = np.flatnonzero(acc)[j]
    else:
        ks = int(np.argmax(np.ones(hi - lo)))  # any row
    return dict(frame_id=int(frames_a[sl][ks]), class_id=int(cls_a[sl][ks]),
                weight=float(w_a[sl][ks]), rejected=int(rej_a[sl][ks]),
                u=int(u_a[sl][ks]), v=int(v_a[sl][ks]))


# ---------- 照片索引 ----------
rows = list(csv.DictReader(open(f"{PILOT}/miniA_frames.csv", encoding="utf-8")))
man = {r["global_index"]: r for r in csv.DictReader(
    open("/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/photo_split_manifest.csv",
         encoding="utf-8"))}
photo = {}
for r in rows:
    gi = r["global_index"]
    mm = man[gi]
    photo[int(gi)] = dict(filename=r["filename"],
                          path=os.path.join(PHOTO_ROOT, mm["flight"], mm["filename"]))

os.makedirs(f"{OUT}/cards", exist_ok=True)
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def fnt(sz, bold=False):
    return ImageFont.truetype(FB if bold else FR, sz, index=0)


# 按帧分组读取照片，避免重复解码 8K 图
by_frame = defaultdict(list)
records = []
for key, desc, f in picked:
    br = best_row(f)
    rec = dict(face=f, stratum=key, desc=desc, br=br)
    records.append(rec)
    if br:
        by_frame[br["frame_id"]].append(rec)

print("unique frames to decode:", len(by_frame))
crop_cache = {}
for gi, recs in by_frame.items():
    p = photo[gi]["path"]
    im = Image.open(p)
    im.draft("RGB", (2048, 1365))  # fast JPEG downscale
    im = im.convert("RGB")
    Wp, Hp = im.size
    sx = Wp / 2048.0
    sy = Hp / 1365.0
    for rec in recs:
        u, v = rec["br"]["u"], rec["br"]["v"]
        half = 60.0  # 2048-space -> 120 px window (zoom)
        x0 = max(0, int((u - half) * sx)); x1 = min(Wp, int((u + half) * sx))
        y0 = max(0, int((v - half) * sy)); y1 = min(Hp, int((v + half) * sy))
        crop = im.crop((x0, y0, x1, y1)).resize((360, 360), Image.LANCZOS)
        crop_cache[rec["face"]] = (crop, (u - x0 / sx) * 1.0, (v - y0 / sy) * 1.0,
                                   (x1 - x0) / sx, (y1 - y0) / sy)
    im.close()
print("crops:", len(crop_cache))

# ---------- 生成卡片 ----------
card_rows = []
meta_rows = []
for rec in records:
    f = rec["face"]; key = rec["stratum"]
    br = rec["br"]
    W, H = 900, 470
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    grp = ("屋顶" if roof[f] else "立面" if facade[f] else "地面" if ground[f] else "其他(中间带)")
    if f in crop_cache:
        crop, cu, cv_, cw, ch = crop_cache[f]
        canvas.paste(crop, (18, 54))
        d.rectangle([18, 54, 18 + 360, 54 + 360], outline=(150, 150, 150), width=1)
        # 命中像素的十字（不是“答案”，只是提示射线落点）
        px = 18 + 360 * (cu / max(cw, 1e-6)); py = 54 + 360 * (cv_ / max(ch, 1e-6))
        d.ellipse([px - 7, py - 7, px + 7, py + 7], outline=(255, 40, 40), width=2)
        fr = photo[br["frame_id"]]
        d.text((18, 24), f"face {f} · {key}", font=fnt(15, True), fill=(20, 20, 20))
    else:
        d.text((18, 120), "该面在 27 帧中无带标签射线命中", font=fnt(17, True), fill=(160, 20, 20))
        d.text((18, 150), "（不是没有照片；是 2D 从未有像素投到它）", font=fnt(13), fill=(120, 60, 20))
        d.text((18, 24), f"face {f} · {key}", font=fnt(15, True), fill=(20, 20, 20))
    x = 396
    d.text((x, 24), "阶段 5 审核卡（不显示“正确答案”）", font=fnt(17, True), fill=(20, 20, 20))
    lines = [
        ("分层", f"{key}：{rec['desc']}"),
        ("区域", grp),
        ("来源帧", (f"g{br['frame_id']} {photo[br['frame_id']]['filename'][:34]}" if br else "无")),
        ("面积 / 位置", f"{ar[f]:.3f} m² · x={fc[f,0]:.1f} y={fc[f,1]:.1f} z={fc[f,2]:.1f}"),
        ("法线 |nz|", f"{nz[f]:.3f}  （>0.8 水平，<0.5 竖直）"),
        ("A", f"{ZH.get(NAME[lab['A'][f]], NAME[lab['A'][f]])} · "
              f"{['unknown','observed','inferred'][evi['A'][f]]} · cv={cv['A'][f]}"),
        ("C2", f"{ZH.get(NAME[lab['C2'][f]], NAME[lab['C2'][f]])} · "
               f"{['unknown','observed','inferred'][evi['C2'][f]]} · cv={cv['C2'][f]}"),
        ("C2D", f"{ZH.get(NAME[lab['C2D'][f]], NAME[lab['C2D'][f]])} · "
                f"{['unknown','observed','inferred'][evi['C2D'][f]]} · cv={cv['C2D'][f]}"),
    ]
    y = 64
    for k, s in lines:
        d.text((x, y), f"{k}：", font=fnt(15, True), fill=(30, 30, 30))
        d.text((x + 96, y), s[:52], font=fnt(15), fill=(30, 30, 30))
        y += 38
    d.text((x, y + 8), "判断：这块面真实是什么？（填 blank_labels.csv）",
           font=fnt(14), fill=(120, 60, 20))
    fnout = f"{OUT}/cards/face_{f:06d}.jpg"
    canvas.save(fnout, "JPEG", quality=88, optimize=True)
    card_rows.append([f, key, os.path.basename(fnout),
                      br["frame_id"] if br else "", br["u"] if br else "", br["v"] if br else ""])
    meta_rows.append([f, key, rec["desc"], round(float(ar[f]), 4),
                      round(float(fc[f, 0]), 2), round(float(fc[f, 1]), 2), round(float(fc[f, 2]), 2),
                      round(float(nz[f]), 4), NAME[lab["A"][f]], NAME[lab["C2"][f]],
                      NAME[lab["C2D"][f]], int(evi["A"][f]), int(cv["A"][f]),
                      int(evi["C2"][f]), int(cv["C2"][f])])

with open(f"{OUT}/sample_faces.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["face_id", "stratum", "stratum_desc", "area_m2", "x", "y", "z", "abs_nz",
                "label_A", "label_C2", "label_C2D", "evi_A", "cv_A", "evi_C2", "cv_C2"])
    w.writerows(meta_rows)
with open(f"{OUT}/blank_labels.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["face_id", "stratum", "human_label", "judgeability"])
    for r in meta_rows:
        w.writerow([r[0], r[1], "", ""])
with open(f"{OUT}/card_index.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["face_id", "stratum", "card_file", "frame_id", "u_2048", "v_2048"])
    w.writerows(card_rows)
with open(f"{OUT}/strata_summary.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["stratum", "desc", "available_faces", "available_area_m2", "sampled"])
    w.writerows(summary)
json.dump(dict(seed=SEED, n=len(records), per_stratum=N_PER,
               sampling="area-weighted systematic (PPS): sort by face order, cumulative area, "
                        "step=total/n, random start from numpy default_rng(seed)",
               strata=summary),
          open(f"{OUT}/sample_meta.json", "w"), ensure_ascii=False, indent=2)
print("cards:", len(card_rows), "total", sum(os.path.getsize(f"{OUT}/cards/{r[2]}") for r in card_rows) // 1024, "KB")
print("DONE")
