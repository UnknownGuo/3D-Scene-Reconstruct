import csv
import json
import sys

import numpy as np

sys.path.insert(0, "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/scripts")
import fullA_export as X  # noqa: E402

npz = sys.argv[1]
out = sys.argv[2]
blocks, V, F = X.load_region("A")
z = np.load(npz)
lab = z["label_id"].astype(np.int32)
evi = z["evidence_type"].astype(np.int32)
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
area = np.linalg.norm(fn, axis=1) / 2
nz = np.abs(fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12))
fc = V[F].mean(1)
zrel = fc[:, 2].astype(np.float64) - X.local_ground(fc)
vocab = json.load(open(X.VOCAB, encoding="utf-8"))
classes = [c["label"] for c in vocab["classes"]]

tot = float(area.sum())
res = {"faces": int(len(F)), "vertices": int(len(V)), "area_m2": round(tot, 1),
       "evidence_area": {}, "classes": [], "zrel_bands": {}}
for k, nm in ((0, "unknown"), (1, "observed"), (2, "inferred")):
    m = evi == k
    res["evidence_area"][nm] = dict(faces=int(m.sum()), area_m2=round(float(area[m].sum()), 1),
                                    pct=round(100 * float(area[m].sum()) / tot, 2))
for i, c in enumerate(classes, 1):
    m = lab == i
    if m.any():
        res["classes"].append(dict(id=i, name=c, faces=int(m.sum()),
                                   area_m2=round(float(area[m].sum()), 1),
                                   pct=round(100 * float(area[m].sum()) / tot, 3),
                                   observed_pct=round(100 * float(area[m & (evi == 1)].sum() / max(area[m].sum(), 1e-9)), 1)))
res["classes"].sort(key=lambda d: -d["area_m2"])
edges = [(0, 1.5), (1.5, 3), (3, 6), (6, 10), (10, 20), (20, 50), (50, 1e9)]
for lo, hi in edges:
    m = (zrel >= lo) & (zrel < hi)
    res["zrel_bands"][f"{lo}-{hi}"] = dict(
        area_m2=round(float(area[m].sum()), 1),
        building_pct=round(100 * float(area[m & (lab == 1)].sum() / max(area[m].sum(), 1e-9)), 2),
        unknown_pct=round(100 * float(area[m & (lab == 0)].sum() / max(area[m].sum(), 1e-9)), 2))
# 按子网格（材质）统计证据面积
key = np.empty(len(F), dtype=object)
EM = {c["label"]: c["default_em_material"] for c in vocab["classes"]}
for i, c in enumerate(classes, 1):
    m = lab == i
    if m.any():
        key[m] = EM[c]
is_unk = lab == 0
unk_high = is_unk & ((nz < 0.5) | (zrel >= 2.5))
key[unk_high] = "unknown_wall_or_high"
key[is_unk & ~unk_high] = "unknown_low_flat"
res["submesh_area"] = {}
for name in ("itu_concrete", "itu_glass", "itu_metal", "itu_wood",
             "itu_medium_dry_ground", "itu_very_dry_ground", "itu_water",
             "unknown_wall_or_high", "unknown_low_flat"):
    m = key == name
    if not m.any():
        continue
    a = float(area[m].sum())
    res["submesh_area"][name] = dict(
        area_m2=round(a, 2),
        observed_pct=round(100 * float(area[m & (evi == 1)].sum()) / a, 2),
        inferred_pct=round(100 * float(area[m & (evi == 2)].sum()) / a, 2),
        unknown_pct=round(100 * float(area[m & (evi == 0)].sum()) / a, 2))
json.dump(res, open(out, "w"), ensure_ascii=False, indent=2)
print(json.dumps(res["submesh_area"], ensure_ascii=False, indent=1))
print(json.dumps(res["evidence_area"], ensure_ascii=False))
print(json.dumps(res["classes"][:10], ensure_ascii=False, indent=1))
print(json.dumps(res["zrel_bands"], ensure_ascii=False))
