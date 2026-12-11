import json
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
S = np.array([246.0, -10.0, -60.0])   # 场地中心（建筑 bbox 中心，略高于地面）

for key in ("A", "B"):
    if key not in poses:
        continue
    v = poses[key]
    items = list(v["frames"].items())[:600]
    print("== split", key, "frames", len(items))
    for conv, fn in (("R@d", lambda R, d: R @ d),
                     ("R.T@d", lambda R, d: R.T @ d),
                     ("-R@d", lambda R, d: -(R @ d)),
                     ("-R.T@d", lambda R, d: -(R.T @ d))):
        angs = []
        for fname, fr in items:
            R = np.array(fr["R_wc"], float)
            C = np.array(fr["C"], float)
            w = fn(R, np.array([0.0, 0.0, 1.0]))
            w /= np.linalg.norm(w)
            tgt = S - C
            tgt /= np.linalg.norm(tgt)
            angs.append(np.degrees(np.arccos(np.clip(np.dot(w, tgt), -1, 1))))
        angs = np.array(angs)
        print(f"  {conv:8s} mean {angs.mean():6.1f} deg   p10 {np.percentile(angs,10):6.1f}  p90 {np.percentile(angs,90):6.1f}")
