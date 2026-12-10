#!/usr/bin/env python3
"""Compare baseline A, variant C (roof gate), variant D (min 2 view frames).

Produces CSV tables only; no conclusions. All geometry from the same MINIA.obj
and the same face order (checked via face_order_sha1).
"""
import csv
import json
import os
from collections import Counter

import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"
VOCAB = f"{PILOT}/gate/gate2/01_scene_vocab.json"
OBJ = f"{PILOT}/terra/MINIA/MINIA.obj"

VARIANTS = {
    "A": f"{PILOT}/miniA_04_mesh_attributes.npz",
    "B": f"{PILOT}/ablation_no_smooth/miniA_04_mesh_attributes.npz",
    "C": f"{R}/ablation_C/miniA_04_mesh_attributes.npz",
    "C_nosmooth": f"{R}/ablation_C/nosmooth/miniA_04_mesh_attributes.npz",
    "D": f"{R}/ablation_D/miniA_04_mesh_attributes.npz",
    "D_nosmooth": f"{R}/ablation_D/nosmooth/miniA_04_mesh_attributes.npz",
    "D_pre": f"{R}/ablation_D/pre_smooth/miniA_04_mesh_attributes.npz",
}

VOCAB_JSON = json.load(open(VOCAB, encoding="utf-8"))
CLASSES = [c["label"] for c in sorted(VOCAB_JSON["classes"], key=lambda c: int(c["class_id"]))]
EM = {c["label"]: c["default_em_material"] for c in VOCAB_JSON["classes"]}
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
NAME = {0: "unknown", **{i + 1: c for i, c in enumerate(CLASSES)}}
MATS = sorted(set(EM.values()))


def lean_obj(path):
    V, Fc = [], []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line[:2] == "v ":
                a = line.split(); V.append((float(a[1]), float(a[2]), float(a[3])))
            elif line[:2] == "f ":
                a = line.split()
                Fc.append((int(a[1].split("/")[0]) - 1, int(a[2].split("/")[0]) - 1,
                           int(a[3].split("/")[0]) - 1))
    return np.asarray(V, np.float64), np.asarray(Fc, np.int64)


V, F = lean_obj(OBJ)
NF = len(F)
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
ar = np.linalg.norm(fn, axis=1) / 2.0
n = fn / np.maximum(np.linalg.norm(fn, axis=1)[:, None], 1e-12)
fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
nz = np.abs(n[:, 2])
z_ground = float(np.percentile(V[:, 2], 1.0))

# ---- face groups (documented in README/report) ----
ROOF_Z = -58.0
G = {}
G["roof"] = (nz > 0.8) & (fc[:, 2] >= ROOF_Z)
G["facade"] = (nz < 0.5) & (fc[:, 2] > z_ground + 2.0)
G["ground"] = (nz > 0.8) & (fc[:, 2] <= z_ground + 2.0)
G["other"] = ~(G["roof"] | G["facade"] | G["ground"])
assert sum(int(m.sum()) for m in G.values()) == NF

# sensitivity cuts for the roof definition
ROOF_SENS = {
    "z>=-60": (nz > 0.8) & (fc[:, 2] >= -60.0),
    "z>=-58": G["roof"],
    "z>=-56": (nz > 0.8) & (fc[:, 2] >= -56.0),
    "nz>0.5,z>=-58": (nz > 0.5) & (fc[:, 2] >= ROOF_Z),
}

D = {}
for k, p in VARIANTS.items():
    if not os.path.exists(p):
        continue
    z = np.load(p)
    D[k] = dict(
        lab=z["label_id"].astype(np.int32),
        evi=z["evidence_type"].astype(np.int32),
        cv=z["class_view_count"].astype(np.int32),
        sm=z["smoothed"].astype(np.int32),
        dem=z["demoted_class_id"].astype(np.int32) if "demoted_class_id" in z else np.zeros(NF, np.int32),
        sha=str(z["face_order_sha1"]),
    )
    assert D[k]["sha"] == str(np.load(VARIANTS["A"])["face_order_sha1"]), k
print("loaded variants:", list(D))

mat = np.array([EM.get(c, "unknown") for c in CLASSES])


def matlab(lab):
    out = np.full(len(lab), "unknown", dtype="<U28")
    m = lab > 0
    out[m] = mat[lab[m] - 1]
    return out


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def class_table(v):
    d = D[v]
    rows = []
    for cid in range(0, len(CLASSES) + 1):
        m = d["lab"] == cid
        rows.append([NAME[cid], int(m.sum()), round(float(ar[m].sum()), 1),
                     int((m & (d["evi"] == 1)).sum()), int((m & (d["evi"] == 2)).sum()),
                     int((m & (d["evi"] == 0)).sum()), int((m & (d["sm"] == 1)).sum())])
    tot = sum(r[1] for r in rows)
    assert tot == NF
    return rows


def evi_table(v):
    d = D[v]
    rows = []
    for e, nm in ((0, "unknown"), (1, "observed"), (2, "inferred")):
        m = d["evi"] == e
        rows.append([nm, int(m.sum()), round(float(ar[m].sum()), 1),
                     round(100 * float(m.mean()), 2)])
    return rows


def transition(v1, v2, path, key_path):
    a, b = D[v1]["lab"], D[v2]["lab"]
    M = np.zeros((len(CLASSES) + 1, len(CLASSES) + 1), np.int64)
    A = np.zeros_like(M, dtype=np.float64)
    np.add.at(M, (a, b), 1)
    np.add.at(A, (a, b), ar)
    rows = []
    for i in range(len(CLASSES) + 1):
        for j in range(len(CLASSES) + 1):
            if M[i, j]:
                rows.append([NAME[i], NAME[j], int(M[i, j]), round(float(A[i, j]), 1)])
    write_csv(path, [f"{v1}_class", f"{v2}_class", "faces", "area_m2"], rows)
    key = sorted([r for r in rows if r[0] != r[1]], key=lambda r: -r[3])[:40]
    write_csv(key_path, [f"{v1}_class", f"{v2}_class", "faces", "area_m2"],
              [["** changed pairs ranked by area **", "", "", ""]] + key)
    return M, A


stage = {}
# ---------- per-variant class / evidence tables ----------
allc = []
for v in D:
    for r in class_table(v):
        allc.append([v] + r)
write_csv(f"{R}/material_summary/class_stats_all_variants.csv",
          ["variant", "class", "faces", "area_m2", "observed_faces", "inferred_faces",
           "unknown_faces", "smoothed_faces"], allc)

alle = []
for v in D:
    for r in evi_table(v):
        alle.append([v] + r)
write_csv(f"{R}/material_summary/evidence_stats_all_variants.csv",
          ["variant", "evidence", "faces", "area_m2", "pct_of_faces"], alle)

# ---------- group composition ----------
# tidy: group summary + group x class
gsum, gcls = [], []
for v in D:
    d = D[v]
    for g, m in G.items():
        gsum.append([v, g, int(m.sum()), round(float(ar[m].sum()), 1),
                     int((m & (d["evi"] == 1)).sum()), int((m & (d["evi"] == 2)).sum()),
                     int((m & (d["evi"] == 0)).sum())])
        for cid in range(0, len(CLASSES) + 1):
            mm = m & (d["lab"] == cid)
            if mm.any():
                gcls.append([v, g, NAME[cid], int(mm.sum()), round(float(ar[mm].sum()), 1),
                             round(100 * float(ar[mm].sum() / max(ar[m].sum(), 1e-9)), 2)])
write_csv(f"{R}/material_summary/group_summary.csv",
          ["variant", "group", "faces", "area_m2", "observed", "inferred", "unknown"], gsum)
write_csv(f"{R}/material_summary/group_by_class.csv",
          ["variant", "group", "class", "faces", "area_m2", "pct_of_group_area"], gcls)

# roof sensitivity
rows = []
for nm, m in ROOF_SENS.items():
    for v in ("A", "B", "C", "C_nosmooth", "D"):
        if v not in D:
            continue
        d = D[v]
        b = m & (d["lab"] == CID["building_facade_concrete"])
        rows.append([nm, v, int(m.sum()), round(float(ar[m].sum()), 1),
                     int(b.sum()), round(float(ar[b].sum()), 1),
                     round(100 * float(ar[b].sum() / max(ar[m].sum(), 1e-9)), 2)])
write_csv(f"{R}/ablation_C/roof_definition_sensitivity.csv",
          ["roof_rule", "variant", "faces", "area_m2", "building_faces", "building_area_m2",
           "building_pct_of_group_area"], rows)

# ---------- transitions ----------
M_AC, Ar_AC = transition("A", "C", f"{R}/ablation_C/transition_A_to_C_full.csv",
                         f"{R}/ablation_C/transition_A_to_C_key.csv")
M_CD, Ar_CD = transition("C", "D", f"{R}/ablation_D/transition_C_to_D_full.csv",
                         f"{R}/ablation_D/transition_C_to_D_key.csv")
if "B" in D:
    transition("B", "A", f"{R}/baseline_repro/transition_B_to_A_full.csv",
               f"{R}/baseline_repro/transition_B_to_A_key.csv")

# ---------- near-building ground risk (楼脚/道路交界) ----------
try:
    from scipy.spatial import cKDTree
    b = D["A"]["lab"] == CID["building_facade_concrete"]
    bv = b & (nz < 0.5) & (fc[:, 2] > z_ground + 1.0) & (fc[:, 2] < z_ground + 12.0)
    tree = cKDTree(fc[bv])
    dist, _ = tree.query(fc, k=1, workers=8)
    near = (dist < 2.0) & G["ground"]
    rows = []
    for v in ("A", "C", "D"):
        if v not in D:
            continue
        for nm, m in (("feet_ground_<2m", near), ("ground_all", G["ground"])):
            dd = D[v]
            bb = m & (dd["lab"] == CID["building_facade_concrete"])
            rows.append([v, nm, int(m.sum()), round(float(ar[m].sum()), 1),
                         int(bb.sum()), round(float(ar[bb].sum()), 1),
                         round(100 * float(ar[bb].sum() / max(ar[m].sum(), 1e-9)), 2)])
    write_csv(f"{R}/ablation_C/risk_feet_ground.csv",
              ["variant", "region", "faces", "area_m2", "building_faces",
               "building_area_m2", "building_pct"], rows)
    np.save(f"{R}/ablation_C/_dist_to_building_base.npy", dist.astype(np.float32))
except Exception as e:  # pragma: no cover
    print("WARN scipy/kdtree failed:", e)

# ---------- material level (stage 4) ----------
write_csv(f"{R}/material_summary/material_map.csv",
          ["class_id", "class", "default_em_material"],
          [[CID[c], c, EM[c]] for c in CLASSES] + [[0, "unknown", "unknown"]])

rows = []
for v in D:
    ml = matlab(D[v]["lab"])
    for mname in MATS + ["unknown"]:
        m = ml == mname
        rows.append([v, mname, int(m.sum()), round(float(ar[m].sum()), 1),
                     round(100 * float(ar[m].sum() / ar.sum()), 2)])
write_csv(f"{R}/material_summary/material_by_variant.csv",
          ["variant", "material", "faces", "area_m2", "pct_of_total_area"], rows)


def mat_trans(v1, v2, path):
    a, b = matlab(D[v1]["lab"]), matlab(D[v2]["lab"])
    mats = MATS + ["unknown"]
    idx = {m: i for i, m in enumerate(mats)}
    M = np.zeros((len(mats), len(mats)), np.int64)
    A = np.zeros_like(M, dtype=np.float64)
    np.add.at(M, ([idx[x] for x in a], [idx[x] for x in b]), 1)
    np.add.at(A, ([idx[x] for x in a], [idx[x] for x in b]), ar)
    rows = []
    for i, mi in enumerate(mats):
        for j, mj in enumerate(mats):
            if M[i, j]:
                rows.append([mi, mj, int(M[i, j]), round(float(A[i, j]), 1)])
    write_csv(path, [f"{v1}_material", f"{v2}_material", "faces", "area_m2"], rows)
    cross = sum(r[3] for r in rows if r[0] != r[1] and "unknown" not in (r[0], r[1]))
    tounk = sum(r[3] for r in rows if r[1] == "unknown" and r[0] != "unknown")
    fromunk = sum(r[3] for r in rows if r[0] == "unknown" and r[1] != "unknown")
    intra = sum(r[3] for r in rows if r[0] == r[1])
    return dict(cross_material_area=round(float(cross), 1),
                area_to_unknown=round(float(tounk), 1),
                area_from_unknown=round(float(fromunk), 1),
                unchanged_area=round(float(intra), 1))


mt = {}
mt["A_to_C"] = mat_trans("A", "C", f"{R}/material_summary/material_transition_A_to_C.csv")
mt["C_to_D"] = mat_trans("C", "D", f"{R}/material_summary/material_transition_C_to_D.csv")
json.dump(mt, open(f"{R}/material_summary/material_transition_summary.json", "w"),
          ensure_ascii=False, indent=2)
print(json.dumps(mt, ensure_ascii=False, indent=2))

# ---------- D: demoted faces ----------
if "D" in D:
    rows = []
    for cid in np.unique(D["D"]["dem"][D["D"]["dem"] > 0]):
        m = D["D"]["dem"] == cid
        rows.append([NAME[int(cid)], int(m.sum()), round(float(ar[m].sum()), 1),
                     int((m & G["roof"]).sum()), round(float(ar[m & G["roof"]].sum()), 1),
                     int((m & G["ground"]).sum()), round(float(ar[m & G["ground"]].sum()), 1),
                     int((m & G["facade"]).sum()), round(float(ar[m & G["facade"]].sum()), 1)])
    write_csv(f"{R}/ablation_D/demoted_by_class.csv",
              ["class", "faces", "area_m2", "roof_faces", "roof_area_m2",
               "ground_faces", "ground_area_m2", "facade_faces", "facade_area_m2"], rows)
    m0 = D["D"]["lab"] == 0
    print("D unknown faces/area:", int(m0.sum()), round(float(ar[m0].sum()), 1))

# ---------- small-class evidence sanity ----------
rows = []
for c in ("car", "pedestrian_bridge", "traffic_utility_pole", "street_lamp",
          "metal_fence_railing", "construction_site_fence"):
    cid = CID[c]
    for v in ("A", "B", "C", "C_nosmooth", "D"):
        if v not in D:
            continue
        d = D[v]
        m = d["lab"] == cid
        if not m.any():
            rows.append([c, v, 0, 0.0, 0, 0, 0, 0, 0, 0])
            continue
        cv = d["cv"][m]
        rows.append([c, v, int(m.sum()), round(float(ar[m].sum()), 1),
                     int((d["evi"][m] == 1).sum()), int((d["evi"][m] == 2).sum()),
                     int((cv == 0).sum()), int((cv == 1).sum()), int((cv == 2).sum()),
                     int((cv >= 3).sum())])
write_csv(f"{R}/ablation_D/small_class_evidence.csv",
          ["class", "variant", "faces", "area_m2", "observed", "inferred",
           "cv_eq_0", "cv_eq_1", "cv_eq_2", "cv_ge_3"], rows)

# ---------- roof composition (baseline vs C vs D) ----------
rows = []
for v in ("A", "B", "C", "C_nosmooth", "D"):
    if v not in D:
        continue
    d = D[v]
    m = G["roof"]
    for cid in range(0, len(CLASSES) + 1):
        mm = m & (d["lab"] == cid)
        if mm.any():
            rows.append([v, NAME[cid], int(mm.sum()), round(float(ar[mm].sum()), 1),
                         round(100 * float(ar[mm].sum() / ar[m].sum()), 2),
                         int((mm & (d["evi"] == 1)).sum()), int((mm & (d["evi"] == 2)).sum()),
                         int((mm & (d["sm"] == 1)).sum())])
write_csv(f"{R}/ablation_C/roof_composition.csv",
          ["variant", "class", "faces", "area_m2", "pct_roof_area", "observed", "inferred",
           "smoothed"], rows)

meta = dict(
    faces=NF, total_area=round(float(ar.sum()), 2), z_ground=round(z_ground, 3),
    groups={k: dict(faces=int(v.sum()), area_m2=round(float(ar[v].sum()), 1)) for k, v in G.items()},
    roof_rule="|nz|>0.8 and face-centre z >= -58.0",
    facade_rule="|nz|<0.5 and z > z_ground+2.0",
    ground_rule="|nz|>0.8 and z <= z_ground+2.0",
    other_rule="remainder (includes 0.5<=|nz|<=0.8 band)",
    variants={k: os.path.relpath(p, REPO) for k, p in VARIANTS.items() if k in D},
)
json.dump(meta, open(f"{R}/material_summary/geometry_groups.json", "w"),
          ensure_ascii=False, indent=2)
print(json.dumps(meta, ensure_ascii=False, indent=2))
