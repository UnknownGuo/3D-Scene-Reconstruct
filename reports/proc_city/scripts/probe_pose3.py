import json
import numpy as np

ROOT = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
poses = json.load(open(f"{ROOT}/gate3/poses_local.json"))
v = poses["A"]
Rc = np.array(v["chain_R"], float)
tc = np.array(v["chain_t"], float)
bl = json.load(open(f"{ROOT}/fullA_build/buildings_split.json"))["buildings"]
xs = [p[0] for b in bl for p in b["poly"]]
ys = [p[1] for b in bl for p in b["poly"]]
print("bbox x", round(min(xs), 1), round(max(xs), 1), "y", round(min(ys), 1), round(max(ys), 1))

GROUND = -110.0
items = list(v["frames"].items())
print("total frames A", len(items))

def report(tag, hits):
    ok = sum(1 for h in hits if h is not None and min(xs) - 40 < h[0] < max(xs) + 40 and min(ys) - 40 < h[1] < max(ys) + 40)
    print(f"{tag:28s} in-bbox {ok}/{len(hits)}")
    return ok


for use_chain in (False, True):
    for conv in ("R@d", "R.T@d"):
        hits = []
        zdown = 0
        for fn, fr in items[:400]:
            R = np.array(fr["R_wc"], float)
            C = np.array(fr["C"], float)
            if use_chain:
                C = Rc.T @ (C - tc)
            ray_cam = np.array([0.0, 0.0, 1.0])
            # 相机光轴在世界中的方向
            w = R.T @ ray_cam if conv == "R@d" else R @ ray_cam
            if w[2] < 0:
                zdown += 1
            if abs(w[2]) < 1e-6:
                hits.append(None); continue
            t = (GROUND - C[2]) / w[2]
            if t <= 0:
                hits.append(None); continue
            P = C + t * w
            hits.append((P[0], P[1]))
        n = report(f"chain={use_chain} {conv} (down {zdown}/{len(hits)})", hits)
