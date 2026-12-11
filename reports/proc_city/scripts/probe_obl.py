import json
import numpy as np
ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
for key in ("A", "B"):
    if key not in poses: continue
    v = poses[key]; ws = []
    for fn, fr in v["frames"].items():
        R = np.array(fr["R_wc"], float)
        w = R @ np.array([0.0, 0.0, 1.0]) if False else R.T @ np.array([0.0, 0.0, 1.0])
        w = w / np.linalg.norm(w)
        ws.append(w)
    ws = np.array(ws)
    tilt = np.degrees(np.arccos(np.clip(-ws[:, 2], -1, 1)))
    print(key, "n", len(ws), "tilt p10/50/90", np.round(np.percentile(tilt, [10, 50, 90]), 1),
          "| oblique>25deg:", int((tilt > 25).sum()), "| nadir<10deg:", int((tilt < 10).sum()))
    # 方位角分布
    az = np.degrees(np.arctan2(ws[:, 1], ws[:, 0]))
    hist, edges = np.histogram(az, bins=8, range=(-180, 180))
    print("   az hist", hist.tolist())
