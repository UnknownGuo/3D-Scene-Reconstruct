#!/usr/bin/env python3
"""Reverse-risk check for variant C: how much ground does building steal, by distance to the building base?

Distance is computed on a 1 m XY grid: cells containing building vertical faces in the
lowest 12 m above ground are seeded, then dilated by 2/5/10 m (Chebyshev).
No scipy: dilation via explicit offsets.
"""
import csv
import json
import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"
V = json.load(open(VOCAB, encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(V["classes"], key=lambda c: c["class_id"])]
NAME = {0: "unknown", **{i + 1: c for i, c in enumerate(CLASSES)}}
CID = {c: i + 1 for i, c in enumerate(CLASSES)}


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

A = np.load(f"{PILOT}/miniA_04_mesh_attributes.npz")
B_ = np.load(f"{PILOT}/ablation_no_smooth/miniA_04_mesh_attributes.npz")
C_ = np.load(f"{R}/ablation_C/miniA_04_mesh_attributes.npz")
D_ = np.load(f"{R}/ablation_D/miniA_04_mesh_attributes.npz")
Cn = np.load(f"{R}/ablation_C/nosmooth/miniA_04_mesh_attributes.npz")
L = {"A": A["label_id"].astype(int), "B": B_["label_id"].astype(int),
     "C": C_["label_id"].astype(int), "C_nosmooth": Cn["label_id"].astype(int),
     "D": D_["label_id"].astype(int)}

# 1 m grid
x0, y0 = fc[:, 0].min(), fc[:, 1].min()
nx = int(np.ceil(fc[:, 0].max() - x0)) + 1
ny = int(np.ceil(fc[:, 1].max() - y0)) + 1
gx = np.clip(np.floor(fc[:, 0] - x0).astype(int), 0, nx - 1)
gy = np.clip(np.floor(fc[:, 1] - y0).astype(int), 0, ny - 1)

base = (L["A"] == CID["building_facade_concrete"]) & (nz < 0.5) & \
       (fc[:, 2] > zg + 0.5) & (fc[:, 2] < zg + 12.0)
seed = np.zeros((nx, ny), bool)
seed[gx[base], gy[base]] = True
print("seed cells", int(seed.sum()), "grid", nx, ny, "z_ground", round(zg, 2))


def dilate(m, r):
    out = m.copy()
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy > r * r + 1e-9:
                continue
            src = np.roll(np.roll(m, dx, axis=0), dy, axis=1)
            out |= src
    return out


d2, d5, d10 = dilate(seed, 2), dilate(seed, 5), dilate(seed, 10)
band = np.full(len(fc), "far>10m", dtype="<U8")
band[d10[gx, gy]] = "5-10m"
band[d5[gx, gy]] = "2-5m"
band[d2[gx, gy]] = "0-2m"

G = {}
G["roof"] = (nz > 0.8) & (fc[:, 2] >= -58.0)
G["facade"] = (nz < 0.5) & (fc[:, 2] > zg + 2.0)
G["ground"] = (nz > 0.8) & (fc[:, 2] <= zg + 2.0)
G["other"] = ~(G["roof"] | G["facade"] | G["ground"])

rows = []
for v, lab in L.items():
    for g, m in G.items():
        bb = m & (lab == CID["building_facade_concrete"])
        rows.append([v, g, "ALL", int(m.sum()), round(float(ar[m].sum()), 1),
                     int(bb.sum()), round(float(ar[bb].sum()), 1)])
        if g in ("ground", "other"):
            for bn in ("0-2m", "2-5m", "5-10m", "far>10m"):
                mm = m & (band == bn)
                b2 = mm & (lab == CID["building_facade_concrete"])
                rows.append([v, g, bn, int(mm.sum()), round(float(ar[mm].sum()), 1),
                             int(b2.sum()), round(float(ar[b2].sum()), 1)])

with open(f"{R}/ablation_C/risk_feet_ground.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "group", "dist_to_building_base", "faces", "area_m2",
                "building_faces", "building_area_m2"])
    w.writerows(rows)
print("wrote risk_feet_ground.csv", len(rows))

# ground group class losses A -> C
rows2 = []
for g in ("ground", "other", "roof"):
    for cid in range(0, len(CLASSES) + 1):
        mm = G[g] & (L["A"] == cid)
        mc = G[g] & (L["C"] == cid)
        if not (mm.any() or mc.any()):
            continue
        rows2.append([g, NAME[cid], round(float(ar[mm].sum()), 1), round(float(ar[mc].sum()), 1),
                      round(float(ar[mc].sum() - ar[mm].sum()), 1)])
with open(f"{R}/ablation_C/group_class_shift_A_to_C.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "class", "A_area_m2", "C_area_m2", "delta_m2"])
    w.writerows(rows2)

summary = {
    "building_area_by_group": {v: {g: round(float(ar[G[g] & (lab == CID["building_facade_concrete"])].sum()), 1)
                                   for g in G} for v, lab in L.items()},
    "building_gain_A_to_C": {g: round(float(ar[G[g] & (L["C"] == CID["building_facade_concrete"])].sum()
                                           - ar[G[g] & (L["A"] == CID["building_facade_concrete"])].sum()), 1)
                             for g in G},
    "ground_building_by_band": {v: {bn: round(float(ar[G["ground"] & (band == bn) & (lab == CID["building_facade_concrete"])].sum()), 1)
                                    for bn in ("0-2m", "2-5m", "5-10m", "far>10m")} for v, lab in L.items()},
    "band_rule": "1 m XY grid; seeded by building vertical faces z in (ground+0.5, ground+12); Chebyshev dilation 2/5/10 m",
}
json.dump(summary, open(f"{R}/ablation_C/risk_summary.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
