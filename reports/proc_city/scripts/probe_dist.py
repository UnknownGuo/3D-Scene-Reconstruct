import json
import numpy as np
ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
bl = json.load(open(f"{ROOT}/fullA_build/buildings_split.json"))["buildings"]
C = np.array([[np.mean([p[0] for p in b["poly"]]), np.mean([p[1] for p in b["poly"]])] for b in bl])
for key in ("A","B"):
    if key not in poses: continue
    v = poses[key]
    P = np.array([fr["C"][:2] for fr in v["frames"].values()])
    d = np.linalg.norm(P[:,None,:] - C[None,:,:], axis=2).min(1)
    print(key, "n", len(P), "nearest-building dist p1/p10/p50", np.round(np.percentile(d,[1,10,50]),1))
    print("   cameras inside site bbox:", int(((P[:,0]>112)&(P[:,0]<381)&(P[:,1]>-262)&(P[:,1]<241)).sum()))
    print("   camera xy p05/p95", np.round(np.percentile(P,[5,95],axis=0),0).tolist())
