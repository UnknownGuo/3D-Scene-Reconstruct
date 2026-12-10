#!/usr/bin/env python3
"""C2 (building 相对局部地面高度门控) 与 C2+D 的对照表。"""
import csv
import json
import os
import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"
V = json.load(open(f"{PILOT}/gate/gate2/01_scene_vocab.json", encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(V["classes"], key=lambda c: c["class_id"])]
EM = {c["label"]: c["default_em_material"] for c in V["classes"]}
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
NAME = {0: "unknown", **{i + 1: c for i, c in enumerate(CLASSES)}}
MATS = sorted(set(EM.values()))
mat = np.array([EM[c] for c in CLASSES])

P = {
    "A": f"{PILOT}/miniA_04_mesh_attributes.npz",
    "C": f"{R}/ablation_C/miniA_04_mesh_attributes.npz",
    "C2_h06": f"{R}/ablation_C2/sweep_h06/miniA_04_mesh_attributes.npz",
    "C2_h10": f"{R}/ablation_C2/sweep_h10/miniA_04_mesh_attributes.npz",
    "C2": f"{R}/ablation_C2/miniA_04_mesh_attributes.npz",
    "C2_h30": f"{R}/ablation_C2/sweep_h30/miniA_04_mesh_attributes.npz",
    "C2D": f"{R}/ablation_C2_D/miniA_04_mesh_attributes.npz",
    "C2D_pre": f"{R}/ablation_C2_D/pre_smooth/miniA_04_mesh_attributes.npz",
    "B": f"{PILOT}/ablation_no_smooth/miniA_04_mesh_attributes.npz",
}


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

D = {}
for k, p in P.items():
    if not os.path.exists(p):
        continue
    z = np.load(p)
    D[k] = dict(lab=z["label_id"].astype(np.int32), evi=z["evidence_type"].astype(np.int32),
                cv=z["class_view_count"].astype(np.int32), sm=z["smoothed"].astype(np.int32),
                dem=z["demoted_class_id"].astype(np.int32) if "demoted_class_id" in z else np.zeros(NF, np.int32))
print("loaded", list(D))

G = {}
G["roof"] = (nz > 0.8) & (fc[:, 2] >= -58.0)
G["facade"] = (nz < 0.5) & (fc[:, 2] > zg + 2.0)
G["ground"] = (nz > 0.8) & (fc[:, 2] <= zg + 2.0)
G["other"] = ~(G["roof"] | G["facade"] | G["ground"])

# 楼脚距离分带（与 analyze_risk.py 完全同一规则）
x0, y0 = fc[:, 0].min(), fc[:, 1].min()
nx = int(np.ceil(fc[:, 0].max() - x0)) + 1
ny = int(np.ceil(fc[:, 1].max() - y0)) + 1
gx = np.clip(np.floor(fc[:, 0] - x0).astype(int), 0, nx - 1)
gy = np.clip(np.floor(fc[:, 1] - y0).astype(int), 0, ny - 1)
base = (D["A"]["lab"] == 1) & (nz < 0.5) & (fc[:, 2] > zg + 0.5) & (fc[:, 2] < zg + 12.0)
seed = np.zeros((nx, ny), bool); seed[gx[base], gy[base]] = True


def dilate(m, r):
    out = m.copy()
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + 1e-9:
                out |= np.roll(np.roll(m, dx, 0), dy, 1)
    return out


d2, d5, d10 = dilate(seed, 2), dilate(seed, 5), dilate(seed, 10)


def write(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print("wrote", os.path.relpath(path, R), len(rows))


# 1) 主表：group 级 building / unknown
rows = []
for v, d in D.items():
    for g, m in G.items():
        rows.append([v, g, int(m.sum()), round(float(ar[m].sum()), 1),
                     int((m & (d["lab"] == 1)).sum()), round(float(ar[m & (d["lab"] == 1)].sum()), 1),
                     round(float(ar[m & (d["lab"] == 0)].sum()), 1)])
write(f"{R}/ablation_C2/group_summary_C2.csv",
      ["variant", "group", "faces", "area_m2", "building_faces", "building_area_m2",
       "unknown_area_m2"], rows)

# 2) 阈值敏感性
rows = []
for v in ("C", "C2_h06", "C2_h10", "C2", "C2_h30"):
    if v not in D:
        continue
    d = D[v]
    for g in ("roof", "ground", "other", "facade"):
        m = G[g]
        rows.append([v, g, round(float(ar[m & (d["lab"] == 1)].sum()), 1),
                     round(100 * float(ar[m & (d["lab"] == 1)].sum() / ar[m].sum()), 2)])
write(f"{R}/ablation_C2/threshold_sweep.csv",
      ["variant", "group", "building_area_m2", "building_pct_of_group"], rows)

# 3) 屋顶构成 C2 / C2D
rows = []
for v in ("A", "C", "C2", "C2D"):
    if v not in D:
        continue
    m = G["roof"]
    for cid in range(0, len(CLASSES) + 1):
        mm = m & (D[v]["lab"] == cid)
        if mm.any():
            rows.append([v, NAME[cid], int(mm.sum()), round(float(ar[mm].sum()), 1),
                         round(100 * float(ar[mm].sum() / ar[m].sum()), 2),
                         int((mm & (D[v]["evi"] == 1)).sum()), int((mm & (D[v]["sm"] == 1)).sum())])
write(f"{R}/ablation_C2/roof_composition_C2.csv",
      ["variant", "class", "faces", "area_m2", "pct_roof_area", "observed", "smoothed"], rows)

# 4) 楼脚/地面
rows = []
for v in ("A", "C", "C2", "C2D"):
    if v not in D:
        continue
    d = D[v]
    for nm, m in (("ground_all", G["ground"]), ("feet_0-2m", G["ground"] & d2[gx, gy]),
                  ("feet_2-5m", G["ground"] & d5[gx, gy] & ~d2[gx, gy]),
                  ("feet_5-10m", G["ground"] & d10[gx, gy] & ~d5[gx, gy])):
        rows.append([v, nm, int(m.sum()), round(float(ar[m].sum()), 1),
                     round(float(ar[m & (d["lab"] == 1)].sum()), 1),
                     round(100 * float(ar[m & (d["lab"] == 1)].sum() / max(ar[m].sum(), 1e-9)), 2)])
write(f"{R}/ablation_C2/risk_feet_ground_C2.csv",
      ["variant", "region", "faces", "area_m2", "building_area_m2", "building_pct"], rows)

# 5) 类别面积（关键类）
key = ["building_facade_concrete", "bare_soil_land", "asphalt_road", "sidewalk_pavement",
       "grass_lawn", "tree_canopy", "shrub_hedge", "farmland_plot", "car", "pedestrian_bridge",
       "traffic_utility_pole", "street_lamp", "metal_fence_railing", "construction_site_fence"]
rows = []
for v in ("A", "C", "C2", "C2D"):
    if v not in D:
        continue
    for c in key:
        m = D[v]["lab"] == CID[c]
        rows.append([v, c, int(m.sum()), round(float(ar[m].sum()), 1)])
write(f"{R}/ablation_C2/class_area_C2.csv", ["variant", "class", "faces", "area_m2"], rows)

# 6) 材质
rows = []
for v in ("A", "C", "C2", "C2D"):
    if v not in D:
        continue
    ml = np.full(NF, "unknown", dtype="<U28")
    mm = D[v]["lab"] > 0
    ml[mm] = mat[D[v]["lab"][mm] - 1]
    for mname in MATS + ["unknown"]:
        m = ml == mname
        rows.append([v, mname, int(m.sum()), round(float(ar[m].sum()), 1),
                     round(100 * float(ar[m].sum() / ar.sum()), 2)])
write(f"{R}/ablation_C2/material_C2.csv",
      ["variant", "material", "faces", "area_m2", "pct_of_total_area"], rows)

# 7) 转移表 A->C2 与 C2->C2D
def trans(v1, v2, path):
    a, b = D[v1]["lab"], D[v2]["lab"]
    M = np.zeros((len(CLASSES) + 1, len(CLASSES) + 1), np.int64)
    A2 = np.zeros_like(M, dtype=np.float64)
    np.add.at(M, (a, b), 1); np.add.at(A2, (a, b), ar)
    rows = []
    for i in range(len(CLASSES) + 1):
        for j in range(len(CLASSES) + 1):
            if M[i, j] and i != j:
                rows.append([NAME[i], NAME[j], int(M[i, j]), round(float(A2[i, j]), 1)])
    rows.sort(key=lambda r: -r[3])
    write(path, [f"{v1}_class", f"{v2}_class", "faces", "area_m2"], rows[:40])
    return rows


trans("A", "C2", f"{R}/ablation_C2/transition_A_to_C2_key.csv")
trans("C2", "C2D", f"{R}/ablation_C2_D/transition_C2_to_C2D_key.csv")

# 8) 小类证据
rows = []
for c in ("car", "pedestrian_bridge", "traffic_utility_pole", "street_lamp",
          "metal_fence_railing", "construction_site_fence"):
    for v in ("C2", "C2D", "C2D_pre"):
        if v not in D:
            continue
        d = D[v]; m = d["lab"] == CID[c]
        cv = d["cv"][m]
        rows.append([c, v, int(m.sum()), round(float(ar[m].sum()), 1),
                     int((d["evi"][m] == 1).sum()), int((d["evi"][m] == 2).sum()),
                     int((cv == 0).sum()), int((cv == 1).sum()), int((cv >= 2).sum())])
write(f"{R}/ablation_C2_D/small_class_evidence_C2.csv",
      ["class", "variant", "faces", "area_m2", "observed", "inferred", "cv0", "cv1", "cv_ge2"], rows)

summary = {}
for v in ("A", "C", "C2", "C2D"):
    if v not in D:
        continue
    d = D[v]
    summary[v] = dict(
        building_m2=round(float(ar[d["lab"] == 1].sum()), 1),
        roof_building_m2=round(float(ar[G["roof"] & (d["lab"] == 1)].sum()), 1),
        ground_building_m2=round(float(ar[G["ground"] & (d["lab"] == 1)].sum()), 1),
        feet_building_m2=round(float(ar[G["ground"] & d2[gx, gy] & (d["lab"] == 1)].sum()), 1),
        unknown_m2=round(float(ar[d["lab"] == 0].sum()), 1),
        observed=round(float((d["evi"] == 1).mean()), 4),
        unknown_frac=round(float((d["lab"] == 0).mean()), 4),
        metal_m2=round(float(ar[(d["lab"] > 0) & (np.isin(d["lab"], [CID[c] for c in CLASSES if EM[c] == "itu_metal"]))].sum()), 1),
    )
json.dump(summary, open(f"{R}/ablation_C2/c2_summary.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
