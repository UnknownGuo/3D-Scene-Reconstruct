#!/usr/bin/env python3
"""阶段 5 结果核算：人工标注 vs A/C2/C2D（按层面积加权，不计“看不清/几何破碎”）。"""
import csv, json, os, collections
import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(D, "blank_labels.csv")
SAMPLE = os.path.join(D, "sample_faces.csv")
STRATA = os.path.join(D, "strata_summary.csv")
OUT = os.path.join(D, "eval_results")
os.makedirs(OUT, exist_ok=True)

EM = {
 "building_facade_concrete": "itu_concrete", "asphalt_road": "itu_concrete",
 "sidewalk_pavement": "itu_concrete", "brick_compound_wall": "itu_concrete",
 "pedestrian_bridge": "itu_concrete", "sports_court": "itu_concrete",
 "building_facade_glass": "itu_glass",
 "balcony_railing_metal": "itu_metal", "rooftop_structures": "itu_metal",
 "car": "itu_metal", "street_lamp": "itu_metal", "traffic_utility_pole": "itu_metal",
 "metal_fence_railing": "itu_metal", "construction_site_fence": "itu_metal",
 "tree_canopy": "itu_wood", "shrub_hedge": "itu_wood",
 "grass_lawn": "itu_medium_dry_ground", "farmland_plot": "itu_very_dry_ground",
 "bare_soil_land": "itu_very_dry_ground", "water_pond": "itu_water",
}
EM[""] = "unknown"
EM["看不清"] = "na"
EM["几何破碎"] = "na"

rows = list(csv.DictReader(open(LAB, encoding="utf-8")))
samp = {r["face_id"]: r for r in csv.DictReader(open(SAMPLE, encoding="utf-8"))}
strat_area = {r["stratum"]: float(r["available_area_m2"]) for r in csv.DictReader(open(STRATA, encoding="utf-8"))}

def mat(x):
    return EM.get(x or "unknown", "unknown")

recs = []
for r in rows:
    s = samp[r["face_id"]]
    recs.append(dict(face=r["face_id"], stratum=r["stratum"], area=float(s["area_m2"]),
                     human=r["human_label"], judge=r["judgeability"],
                     A=s["label_A"], C2=s["label_C2"], C2D=s["label_C2D"]))

valid = [r for r in recs if r["judge"] == "可判断"]
print(f"总样本 {len(recs)}；有效（可判断）{len(valid)}；"
      f"看不清 {sum(1 for r in recs if r['judge']=='看不清')}；"
      f"几何破碎 {sum(1 for r in recs if r['judge']=='几何破碎')}")

def acc(variant, subset):
    """层内面积加权准确率 + Wilson 95% CI（按样本面数）。"""
    out = {}
    for st in sorted({r["stratum"] for r in subset}):
        ss = [r for r in subset if r["stratum"] == st]
        if not ss:
            continue
        a = sum(r["area"] for r in ss if r["human"] == r[variant])
        w = sum(r["area"] for r in ss)
        n = len(ss); k = sum(1 for r in ss if r["human"] == r[variant])
        p = k / n if n else 0
        ci = 1.96 * (p * (1 - p) / n) ** 0.5 if n else 0
        out[st] = dict(area_acc=round(100 * a / w, 2) if w else None,
                       face_acc=round(100 * p, 1), n=n, ci95=round(100 * ci, 1),
                       sample_area=round(w, 3))
    return out

res = {}
for v in ("A", "C2", "C2D"):
    res[v] = acc(v, valid)
    # 按层面积加权汇总
    num = sum(res[v][st]["area_acc"] / 100 * strat_area[st] for st in res[v])
    den = sum(strat_area[st] for st in res[v])
    res[v]["_overall_area_weighted"] = round(100 * num / den, 2)

print("\n按层准确率（面积加权，%）")
hdr = f"{'层':18s}" + "".join(f"{v:>22s}" for v in ("A", "C2", "C2D"))
print(hdr)
for st in [k for k in res["A"] if not k.startswith("_")]:
    line = f"{st:18s}"
    for v in ("A", "C2", "C2D"):
        d = res[v].get(st)
        line += f"{d['area_acc']:>10.1f} ({d['n']:>2d})   " if d else " " * 22
    print(line)
print("整体（按层面积加权）:", {v: res[v]["_overall_area_weighted"] for v in ("A", "C2", "C2D")})

# 跨材质
cm = {}
for v in ("A", "C2", "C2D"):
    bad = sum(r["area"] for r in valid if mat(r["human"]) != mat(r[v]) and mat(r["human"]) != "na")
    tot = sum(r["area"] for r in valid if mat(r["human"]) != "na")
    cm[v] = dict(cross_material_area=round(bad, 3), valid_area=round(tot, 3),
                 cross_pct=round(100 * bad / tot, 2) if tot else None)
print("\n跨 EM 材质错误（面积加权，有效样本内）:", json.dumps(cm, ensure_ascii=False))

# 混淆矩阵 C2 vs 人工（面积）
classes = sorted({r["human"] for r in valid} | {r["C2"] for r in valid} | {r["C2D"] for r in valid})
M = {v: collections.defaultdict(float) for v in ("A", "C2", "C2D")}
for r in valid:
    for v in ("A", "C2", "C2D"):
        M[v][(r["human"], r[v])] += r["area"]

def dump_matrix(v, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["human\\pred"] + classes)
        for h in classes:
            w.writerow([h] + [round(M[v].get((h, p), 0.0), 3) for p in classes])
dump_matrix("A", f"{OUT}/confusion_area_A.csv")
dump_matrix("C2", f"{OUT}/confusion_area_C2.csv")
dump_matrix("C2D", f"{OUT}/confusion_area_C2D.csv")

# S3：D 删掉的面，人工到底是不是小类
small = {"car", "pedestrian_bridge", "traffic_utility_pole", "street_lamp",
         "metal_fence_railing", "construction_site_fence"}
s3 = [r for r in valid if r["stratum"] == "S3_demoted"]
print(f"\nS3（C2D 删除面）有效 {len(s3)} 条：")
cnt = collections.Counter()
for r in s3:
    cnt["人工=原小类" if r["human"] in small else
        ("人工=building" if r["human"] == "building_facade_concrete" else "人工=其他")] += 1
print("  ", dict(cnt))
print("  面积占比:", {k: round(100 * sum(r["area"] for r in s3 if (
    ("人工=原小类" if r["human"] in small else ("人工=building" if r["human"] == "building_facade_concrete" else "人工=其他")) == k)) / sum(r["area"] for r in s3), 1) for k in cnt})

# S1：屋顶新增建筑，人工是否建筑
s1 = [r for r in valid if r["stratum"] == "S1_roof_gain"]
c1 = collections.Counter(r["human"] for r in s1)
print(f"\nS1（屋顶 A→C2 变建筑）有效 {len(s1)} 条：", dict(c1.most_common()))

# 材质级准确率（未知的两套假设）
def mat_acc(v, unknown_as):
    num = den = 0.0
    for st, ar in strat_area.items():
        ss = [r for r in valid if r["stratum"] == st]
        if not ss:
            continue
        tot = sum(r["area"] for r in ss); ok = 0.0
        for r in ss:
            pm = mat(r[v])
            if pm == "unknown" and unknown_as == "concrete":
                pm = "itu_concrete"
            if mat(r["human"]) == pm:
                ok += r["area"]
        num += ok / tot * ar; den += ar
    return round(100 * num / den, 2)

matres = {v: {"unknown_as_concrete": mat_acc(v, "concrete"),
              "unknown_kept": mat_acc(v, "keep")} for v in ("A", "C2", "C2D")}
print("\n材质级准确率（层面积加权，%）:", json.dumps(matres, ensure_ascii=False))

with open(f"{OUT}/material_accuracy.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "unknown_as_concrete_pct", "unknown_kept_pct"])
    for v in ("A", "C2", "C2D"):
        w.writerow([v, matres[v]["unknown_as_concrete"], matres[v]["unknown_kept"]])

json.dump(dict(n_total=len(recs), n_valid=len(valid), by_variant=res, cross_material=cm,
               material_accuracy=matres, s3=dict(cnt), s1=dict(c1)),
          open(f"{OUT}/eval_summary.json", "w"), ensure_ascii=False, indent=2)
print("\n写出:", OUT)
