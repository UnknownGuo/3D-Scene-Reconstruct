#!/usr/bin/env python3
"""Height-only cross-check of the roof/ground split (ignores normal noise)."""
import csv
import json
import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
V = json.load(open(f"{PILOT}/gate/gate2/01_scene_vocab.json", encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(V["classes"], key=lambda c: c["class_id"])]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
NAME = {0: "unknown", **{i + 1: c for i, c in enumerate(CLASSES)}}


def lean(path):
    Vv, Ff = [], []
    for line in open(path, errors="ignore"):
        if line[:2] == "v ":
            a = line.split(); Vv.append((float(a[1]), float(a[2]), float(a[3])))
        elif line[:2] == "f ":
            a = line.split(); Ff.append((int(a[1].split("/")[0]) - 1, int(a[2].split("/")[0]) - 1,
                                         int(a[3].split("/")[0]) - 1))
    return np.asarray(Vv), np.asarray(Ff)


Vv, Ff = lean(f"{PILOT}/terra/MINIA/MINIA.obj")
fn = np.cross(Vv[Ff[:, 1]] - Vv[Ff[:, 0]], Vv[Ff[:, 2]] - Vv[Ff[:, 0]])
ar = np.linalg.norm(fn, axis=1) / 2
nz = np.abs(fn[:, 2]) / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
fc = Vv[Ff].mean(1)
zg = float(np.percentile(Vv[:, 2], 1.0))

L = {
    "A": np.load(f"{PILOT}/miniA_04_mesh_attributes.npz")["label_id"].astype(int),
    "B": np.load(f"{PILOT}/ablation_no_smooth/miniA_04_mesh_attributes.npz")["label_id"].astype(int),
    "C": np.load(f"{R}/ablation_C/miniA_04_mesh_attributes.npz")["label_id"].astype(int),
    "C_nosmooth": np.load(f"{R}/ablation_C/nosmooth/miniA_04_mesh_attributes.npz")["label_id"].astype(int),
    "D": np.load(f"{R}/ablation_D/miniA_04_mesh_attributes.npz")["label_id"].astype(int),
}
# height bands only (no normal test)
ROOF = fc[:, 2] >= -58.0
LOW = fc[:, 2] <= zg + 2.0
MID = ~(ROOF | LOW)

rows = []
for v, lab in L.items():
    for bname, m in (("roof_z_ge_-58", ROOF), ("low_z_le_ground+2", LOW), ("mid", MID)):
        rows.append([v, bname, "ALL", int(m.sum()), round(float(ar[m].sum()), 1)])
        for cid in range(0, len(CLASSES) + 1):
            mm = m & (lab == cid)
            if ar[mm].sum() >= 1.0:
                rows.append([v, bname, NAME[cid], int(mm.sum()), round(float(ar[mm].sum()), 1)])
with open(f"{R}/ablation_C/height_band_composition.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "height_band", "class", "faces", "area_m2"])
    w.writerows(rows)
print("wrote height_band_composition.csv")
for bname, m in (("roof_z_ge_-58", ROOF), ("low_z_le_ground+2", LOW)):
    print(f"\n[{bname}] area={ar[m].sum():.1f}")
    for v in ("A", "B", "C", "D"):
        b = m & (L[v] == 1)
        print(f"  {v}: building {ar[b].sum():8.1f} ({100*ar[b].sum()/ar[m].sum():5.1f}%)  "
              f"unknown {ar[m & (L[v]==0)].sum():8.1f}")
