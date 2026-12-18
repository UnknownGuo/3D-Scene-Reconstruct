#!/usr/bin/env python3
"""Post-review evidence computations (desensitized numbers only).

E1: B-frozen 160 vs 140 sealed A-test photos — metadata collision
    (same batch + |dt|<=3s + dist<=0.6m) and distance distribution.
E2: three-site split coverage: direction mix, 30m-grid >=3-view modeling
    coverage inside block rect, holdout-to-nearest-modeling baseline,
    dev_seen counts.
"""
import csv, json, math, re
from collections import defaultdict
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
GATE = Path.home() / "data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/sfm_branch/gate1"
FRAMES = Path.home() / "data2/colmap_dense/m1/frames.csv"


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def ts_of(name):
    m = re.match(r"DJI_(\d{14})_", name)
    return int(m.group(1)) if m else None


def e1():
    frz = json.loads((PIPE / "runs/b_block/freeze/freeze_v1.json").read_text())
    audit_b = {r["file"]: r for r in csv.DictReader(open(GATE / "B/01_rtk_audit.csv"))}
    audit_a = {r["file"]: r for r in csv.DictReader(open(GATE / "A/01_rtk_audit.csv"))}
    sealed = [r["relative_path"] for r in csv.DictReader(open(FRAMES)) if r["split"] == "test"]
    bf = frz["photos"]
    print(f"E1: B-frozen n={len(bf)}, sealed n={len(sealed)}")
    collisions = []
    dists = []
    for s in sealed:
        sa = audit_a.get(s)
        if sa is None:
            continue
        ts_s = ts_of(s.split("/")[-1])
        sx, sy = fnum(sa["local_x"]), fnum(sa["local_y"])
        dmin = 1e9
        for p in bf:
            if p["rel_path"].split("/")[0] != s.split("/")[0]:
                continue
            ts_p = ts_of(p["rel_path"].split("/")[-1])
            d = math.hypot(p["x"] - sx, p["y"] - sy)
            dmin = min(dmin, d)
            if ts_p is not None and ts_s is not None and abs(ts_p - ts_s) <= 3 and d <= 0.6:
                collisions.append((s.split("/")[-1], p["rel_path"].split("/")[-1], round(d, 2), abs(ts_p - ts_s)))
        if dmin < 1e9:
            dists.append(dmin)
    dists.sort()
    n = len(dists)
    print(f"  metadata collisions (same batch, <=3s, <=0.6m): {len(collisions)}")
    if collisions:
        for c in collisions[:5]:
            print("   ", c)
    print(f"  sealed->B-frozen min dist: min={dists[0]:.1f} p10={dists[n//10]:.1f} "
          f"median={dists[n//2]:.1f} p90={dists[9*n//10]:.1f} max={dists[-1]:.1f} m (n={n})")
    far = sum(1 for d in dists if d > 300)
    print(f"  sealed photos with NO B-frozen photo within 300 m: {len(sealed)-n + far}")
    return {"collisions": len(collisions), "dmin_median": dists[n // 2]}


def e2(site):
    frz = json.loads((PIPE / f"runs/{site}/freeze/freeze_v1.json").read_text())
    res = json.loads((PIPE / f"runs/{site}/t05_r1/result.json").read_text())
    reg = {q["rel_path"].replace("/", "__") for q in frz["photos"] if q["group"] == "modeling"} - set(res.get("unregistered", []))
    ph = frz["photos"]
    mod = [p for p in ph if p["group"] == "modeling" and p["rel_path"].replace("/", "__") in reg]
    hold = [p for p in ph if p["group"] == "holdout"]
    bak = [p for p in ph if p["group"] == "backup"]
    seen = [p for p in ph if p.get("dev_seen_thumb")]
    dev = [p for p in ph if p.get("dev_check")]
    trial = [p for p in ph if p.get("trial")]
    # direction mix by 90° bins
    def dirs(lst):
        c = defaultdict(int)
        for p in lst:
            c[int(((p["gimbal_yaw"] or 0) % 360) // 90 * 90)] += 1
        return dict(sorted(c.items()))
    # 30m-grid >=3 distinct yaw-bins coverage inside rect by modeling cameras
    rect = frz.get("rect_xy_m") or frz.get("rect_xy_m_local") or frz.get("rect_xy_m_audit_frame")
    x0, x1, y0, y1 = rect
    cells = defaultdict(lambda: defaultdict(set))
    for p in mod:
        k = (int(p["x"] // 30), int(p["y"] // 30))
        if x0 <= p["x"] <= x1 and y0 <= p["y"] <= y1:
            cells[k][int(((p["gimbal_yaw"] or 0) % 360) // 90 * 90)].add(round(p["gimbal_yaw"]))
    cov3 = sum(1 for v in cells.values() if len(v) >= 3)
    cov2 = sum(1 for v in cells.values() if len(v) >= 2)
    print(f"\nE2 [{site}]: modeling_reg={len(mod)} holdout={len(hold)} backup={len(bak)} "
          f"dev_check={len(dev)} dev_seen={len(seen)} trial={len(trial)}")
    print(f"  modeling dirs={dirs(mod)}")
    print(f"  holdout dirs={dirs(hold)}")
    print(f"  backup dirs={dirs(bak)}")
    print(f"  30m cells with >=3 view directions: {cov3}/{len(cells)}  (>=2: {cov2}/{len(cells)})")
    # holdout -> nearest modeling camera baseline
    db = sorted(min(math.hypot(h["x"] - m["x"], h["y"] - m["y"]) for m in mod) for h in hold)
    print(f"  holdout->nearest modeling cam: min={db[0]:.0f} median={db[len(db)//2]:.0f} max={db[-1]:.0f} m")
    # near-dup integrity across all three sets
    groups = defaultdict(set)
    for p in ph:
        groups[p["cycle"]].add(p["group"])
    split = [g for g, s in groups.items() if len(s) > 1]
    print(f"  cycles split across groups: {len(split)}")


for site in ("reservoir", "village_farm", "b_block"):
    e2(site)
e1()
