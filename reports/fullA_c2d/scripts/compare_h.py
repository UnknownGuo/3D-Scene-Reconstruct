import json
import sys

import numpy as np

sys.path.insert(0, "/home/guo/data/南航读博/19.code/3D-Scene-Construct/reports/pilot_miniA_3d/ablation_roofgate/scripts")
import fullA_export as X  # noqa: E402

S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
runs = {"h3": f"{S}/fullA_c2d/h3/A_04_mesh_attributes.npz",
        "h4.5": f"{S}/fullA_c2d/h45/A_04_mesh_attributes.npz",
        "h6": f"{S}/fullA_c2d/h6/A_04_mesh_attributes.npz"}

print("loading mesh...", flush=True)
blocks, V, F = X.load_region("A")
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
area = np.linalg.norm(fn, axis=1) / 2
nz = np.abs(fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12))
fc = V[F].mean(1)
zrel = fc[:, 2].astype(np.float64) - X.local_ground(fc)
print("faces", len(F), "area", round(float(area.sum()), 1), flush=True)

vocab = json.load(open(X.VOCAB, encoding="utf-8"))
classes = [c["label"] for c in vocab["classes"]]
BID = classes.index("building_facade_concrete") + 1
bands = [(-99, 0.0), (0.0, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, 20.0), (20.0, 1e9)]
print(f"{'run':5} {'building_m2':>11} {'bld_pct':>7} {'unk_m2':>10} {'unk_pct':>7}   "
      f"building area by zrel band (|nz|>0.5):")
for k, p in runs.items():
    lab = np.load(p)["label_id"].astype(np.int32)
    b = lab == BID
    u = lab == 0
    row = f"{k:5} {area[b].sum():11.0f} {100*area[b].sum()/area.sum():7.2f} " \
          f"{area[u].sum():10.0f} {100*area[u].sum()/area.sum():7.2f}   "
    seg = []
    horiz = nz > 0.5
    for lo, hi in bands:
        m = b & horiz & (zrel >= lo) & (zrel < hi)
        seg.append(f"[{lo:g},{hi:g})={area[m].sum():.0f}")
    print(row + " ".join(seg), flush=True)
