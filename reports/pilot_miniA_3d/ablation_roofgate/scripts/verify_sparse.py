#!/usr/bin/env python3
"""Verify that the sparse vote table reproduces the pre-smoothing argmax (variant B)."""
import json
import os
import numpy as np

REPO = "/home/guo/data/南航读博/19.code/3D-Scene-Construct"
R = f"{REPO}/reports/pilot_miniA_3d/ablation_roofgate"
PILOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem/pilot_miniA_3d"

S = np.load(f"{R}/sparse_votes/vote_sparse.npz")
CLASSES = [str(c) for c in S["classes"]]
fid = S["face_id"].astype(np.int64)
cls = S["class_id"].astype(np.int64)
w = S["w_sum"].astype(np.float64)
rej = S["gate_rejected"].astype(np.int64)
frames = S["frame_id"]
NF = 850876
print("rows", len(fid), "accepted", int((rej == 0).sum()), "rejected", int((rej == 1).sum()))
print("distinct frames", len(np.unique(frames)))

acc = rej == 0
print("\nrejected rows by class (row count, not ray count):")
for c in np.unique(cls[~acc]):
    m = (~acc) & (cls == c)
    print(f"  {CLASSES[int(c)-1]:28s} rows={int(m.sum()):7d}  n_px={int(S['n_px'][m].sum()):9d}  w={float(w[m].sum()):10.1f}")

W = np.zeros((NF, len(CLASSES) + 1), np.float64)
C = np.zeros((NF, len(CLASSES) + 1), np.int32)
for c in np.unique(cls[acc]):
    m = acc & (cls == c)
    W[:, int(c)] = np.bincount(fid[m], weights=w[m], minlength=NF)
    C[:, int(c)] = np.bincount(fid[m], minlength=NF)

lab = np.argmax(W, axis=1).astype(np.int32)
wbest = W[np.arange(NF), lab]
W2 = W.copy(); W2[np.arange(NF), lab] = -1
w2 = W2.max(axis=1)
conf = (wbest / np.maximum(wbest + w2, 1e-12))
ccnt = C[np.arange(NF), lab]
del W, W2

B = np.load(f"{PILOT}/ablation_no_smooth/miniA_04_mesh_attributes.npz")
lb = B["label_id"].astype(np.int32)
print("\nlabel mismatches:", int((lab != lb).sum()))
if (lab != lb).any():
    mm = lab != lb
    from collections import Counter
    cc = Counter(zip(lb[mm].tolist(), lab[mm].tolist()))
    print("  (B -> recomputed) top:", [(CLASSES[a-1] if a > 0 else "unknown",
                                        CLASSES[b-1] if b > 0 else "unknown", n)
                                       for (a, b), n in cc.most_common(10)])
    dw = np.abs(wbest[mm] - B["weight_best"][mm].astype(np.float64))
    print("  weight abs diff on mismatches: max", float(dw.max()), "rel", float((dw / np.maximum(np.abs(wbest[mm]), 1e-9)).max()))

print("weight_best max abs diff:", float(np.abs(wbest - B["weight_best"].astype(np.float64)).max()))
print("class_view_count mismatches:", int((ccnt != B["class_view_count"].astype(np.int32)).sum()))
print("confidence max abs diff:", float(np.abs(conf - B["confidence"].astype(np.float64)).max()))

# 门控拒票 ray-level totals from the table vs gate3_vote stats
sa = json.load(open(f"{PILOT}/miniA_04_stats.json"))["normal_gate_rejected_votes"]
rej_rays = {CLASSES[int(c)-1]: int(S["n_px"][(~acc) & (cls == c)].sum()) for c in np.unique(cls[~acc])}
print("\nrejected ray counts vs gate3_vote.py stats:")
ok = True
for k, v in sa.items():
    got = rej_rays.get(k, 0)
    flag = "OK" if got == v else "DIFF"
    if got != v:
        ok = False
    print(f"  {k:28s} table={got:>9d} stats={v:>9d} {flag}")
print("all gate counts reproduced:", ok)

out = dict(rows=int(len(fid)), accepted_rows=int(acc.sum()), rejected_rows=int((~acc).sum()),
           label_mismatches=int((lab != lb).sum()),
           class_view_mismatches=int((ccnt != B["class_view_count"].astype(np.int32)).sum()),
           group_gate_counts_reproduced=bool(ok),
           weight_best_max_abs_diff=float(np.abs(wbest - B["weight_best"].astype(np.float64)).max()),
           rejected_rays_by_class=rej_rays)
json.dump(out, open(f"{R}/sparse_votes/verify_sparse.json", "w"), ensure_ascii=False, indent=2)
print("\nwrote", f"{R}/sparse_votes/verify_sparse.json")
