#!/usr/bin/env python3
"""Independent audit of the v4 30-frame + 4 regression-frame outputs.

Reads only finished artifacts under stage1_sem/pilot_v4/ and the read-only
flat v3.0 npz files under stage1_sem/pilot_30/seg/.  Writes
v4_34_audit.json and exits non-zero on any failure.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_layers

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V = os.path.join(S, "pilot_v4")
FLAT = os.path.join(S, "pilot_30", "seg")
FROZEN = os.path.join(REPO, "docs", "pilot30_frozen")
VOCAB = os.path.join(REPO, "configs", "01_scene_vocab_v4.json")
VOCAB_SHA = "a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a"
METRICS = ["BG", "building_facade_concrete", "building_facade_glass",
           "balcony_railing_metal", "asphalt_road", "rooftop_structures",
           "sidewalk_pavement", "grass_lawn", "bare_soil_land"]
CLS_INDEX = {name: i for i, name in render_layers.NAMES.items()}


def label_metrics(lm):
    bc = np.bincount(lm.ravel(), minlength=21)
    n = lm.size
    return {"BG": round(float(bc[0] / n * 100), 3),
            **{name: round(float(bc[i] / n * 100), 3) for name, i in CLS_INDEX.items()}}


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    errors = []
    redline_errors = []
    def check(ok, message):
        if not ok:
            errors.append(message)

    fps_frozen = read_rows(os.path.join(FROZEN, "pilot_30_frames.csv"))
    cmp_frozen = read_rows(os.path.join(FROZEN, "pilot_compare_frames.csv"))
    fps_sum = read_rows(os.path.join(V, "pilot_v4_30_summary.csv"))
    cmp_sum = read_rows(os.path.join(V, "pilot_v4_4_regression_summary.csv"))
    fps_rows = [r for r in fps_sum if r["global_index"] != "AVERAGE"]
    avg_row = [r for r in fps_sum if r["global_index"] == "AVERAGE"][0]

    check(len(fps_frozen) == 30 and [r["global_index"] for r in fps_frozen] == [r["global_index"] for r in fps_rows],
          f"30-frame list mismatch: frozen={len(fps_frozen)} output={len(fps_rows)}")
    check([r["global_index"] for r in cmp_frozen] == [r["global_index"] for r in cmp_sum],
          "4-frame regression list mismatch")

    # 30-frame averages recomputed from per-frame rows
    num_cols = [c for c in fps_rows[0] if c not in ("region", "global_index", "source", "failure_reason")]
    avg_diff = {}
    for c in num_cols:
        want = round(float(np.mean([float(r[c]) for r in fps_rows])), 4)
        got = float(avg_row[c])
        avg_diff[c] = round(abs(want - got), 6)
        check(abs(want - got) <= 1e-3, f"30-frame average mismatch {c}: want {want} got {got}")

    # per-frame BG equality, CSV<->NPZ, label metrics, redlines
    bg_checks = []
    csv_checks = []
    label_now = {}
    redlines = {}
    man_err = json.load(open(os.path.join(FROZEN, "error_manifest.json"), encoding="utf-8"))["pre_registered"]
    all_rows = [("fps30", r) for r in fps_rows] + [("compare", r) for r in cmp_sum]
    for scope, r in all_rows:
        gi, reg = r["global_index"], r["region"]
        npz = os.path.join(V, "seg", reg, f"seg_{gi}.npz")
        check(os.path.exists(npz), f"missing npz {npz}")
        z = np.load(npz)
        p, lab = z["parent_class_map"], z["label_map"]
        pbg, lbg = (p == 0), (lab == 0)
        equal = bool(np.array_equal(pbg, lbg))
        bg_checks.append({"global_index": gi, "region": reg, "equal": equal,
                          "parent_bg": int(pbg.sum()), "label_bg": int(lbg.sum())})
        check(equal, f"BG mask mismatch g{gi}")

        # CSV counts == NPZ counts, for all three layers
        counts_csv = read_rows(os.path.join(V, "render", f"{reg}_{gi}_counts.csv"))
        got = {}
        for x in counts_csv:
            got.setdefault(x["layer"], {})[x["class"]] = int(x["pixels"])
        for layer, arr in (("parent", z["parent_class_map"]), ("part", z["part_class_map"]), ("label", lab)):
            bc = np.bincount(arr.ravel(), minlength=21)
            exp = {render_layers.NAMES[i]: int(bc[i]) for i in range(1, 21) if bc[i] > 0}
            ok = got.get(layer, {}) == exp
            csv_checks.append({"global_index": gi, "layer": layer, "ok": ok})
            check(ok, f"CSV/NPZ mismatch g{gi} {layer}")
        label_now[gi] = label_metrics(lab)

    # same-caliber table vs flat v3.0
    same = read_rows(os.path.join(V, "v4_vs_flat_label_same_caliber_30avg_4frames.csv"))
    same_map = {(x["scope"], x["frame"], x["source"]): x for x in same}
    same_diff = {}
    for scope, r in all_rows:
        gi, reg = r["global_index"], r["region"]
        flat = np.load(os.path.join(FLAT, reg, f"seg_{gi}.npz"))["label_map"]
        met_flat, met_v4 = label_metrics(flat), label_now[gi]
        for source, met in (("flat_v3", met_flat), ("v4_label", met_v4)):
            row = same_map.get((scope, gi, source))
            check(row is not None, f"missing same-caliber row {scope} g{gi} {source}")
            if row:
                d = {c: round(abs(float(row[c]) - met[c]), 4) for c in METRICS}
                same_diff[f"{scope}_{gi}_{source}"] = d
                check(all(v <= 0.001 for v in d.values()), f"same-caliber mismatch {scope} g{gi} {source}: {d}")
    for direction in ("flat_v3", "v4_label"):
        row = same_map[("fps30_mean", "AVERAGE", direction)]
        rr = [same_map[("fps30", r["global_index"], direction)] for r in fps_rows]
        for c in METRICS:
            want = round(float(np.mean([float(x[c]) for x in rr])), 3)
            check(abs(want - float(row[c])) <= 1e-3, f"same-caliber 30 mean {direction} {c}: {want} vs {row[c]}")

    # pre-registered redlines for 4 regression frames
    for r in cmp_sum:
        gi = r["global_index"]
        met = label_now[gi]
        rules = man_err[gi]["red_line"]
        reasons = []
        def chk(key, op, label):
            val = met[label] / 100.0
            good = (val >= key) if op == ">=" else (val <= key)
            reasons.append({"metric": label, "value": round(val, 6), "op": op,
                            "threshold": key, "pass": bool(good)})
        if "concrete_min" in rules: chk(rules["concrete_min"], ">=", "building_facade_concrete")
        if "glass_max" in rules: chk(rules["glass_max"], "<=", "building_facade_glass")
        if "rooftop_max" in rules: chk(rules["rooftop_max"], "<=", "rooftop_structures")
        if "BG_max" in rules: chk(rules["BG_max"], "<=", "BG")
        status = "PASS" if all(x["pass"] for x in reasons) else "FAIL"
        redlines[gi] = {"status": status, "metrics": met, "rules": reasons}
        if status != "PASS":
            redline_errors.append(f"pre-registered redline FAIL g{gi}: {reasons}")
    written_red = json.load(open(os.path.join(V, "redline_status.json"), encoding="utf-8"))
    if written_red.get("all_pass") is not True:
        redline_errors.append("redline_status.json all_pass is not true")
    for gi, v in redlines.items():
        if written_red["redlines"].get(gi, {}).get("status") != v["status"]:
            redline_errors.append(f"redline_status.json mismatch g{gi}")

    # boundary recheck statistics: 30-frame mean and 4-frame per-frame
    boundary = {"fps30": {"dropped": int(sum(int(r["boundary_dropped"]) for r in fps_rows)),
                          "recheck_crops": int(sum(int(r["boundary_recheck_crops"]) for r in fps_rows)),
                          "frames_with_drop": [r["global_index"] for r in fps_rows if int(r["boundary_dropped"]) > 0]},
                "compare": [{"global_index": r["global_index"], "dropped": int(r["boundary_dropped"]),
                             "recheck_crops": int(r["boundary_recheck_crops"])} for r in cmp_sum]}

    # render and compare image coverage
    missing_render = []
    for r in fps_rows + cmp_sum:
        for layer in ("parent", "part", "label"):
            p = os.path.join(V, "render", f"{r['region']}_{r['global_index']}_{layer}.jpg")
            if not os.path.exists(p):
                missing_render.append(p)
    check(not missing_render, f"missing render images: {missing_render[:3]}")
    missing_cmp = []
    for r in cmp_sum:
        for layer in ("parent", "part", "label"):
            p = os.path.join(V, "compare", f"compare_{r['global_index']}_{layer}.jpg")
            if not os.path.exists(p):
                missing_cmp.append(p)
    check(not missing_cmp, f"missing compare images: {missing_cmp[:3]}")

    meta = json.load(open(os.path.join(V, "v4_34_run_meta.json"), encoding="utf-8"))
    check(meta.get("frames") == 34 and meta.get("fps30") == 30 and meta.get("compare") == 4, "run meta counts wrong")
    check(meta.get("gpu_peak_mib", 0) > 0, "GPU peak not recorded")
    check(meta.get("elapsed_sec", 0) > 0, "elapsed not recorded")
    sha = hashlib.sha256(open(VOCAB, "rb").read()).hexdigest()
    check(sha == VOCAB_SHA, f"vocab SHA mismatch {sha}")
    check(meta.get("vocab_sha256") == VOCAB_SHA, "run meta vocab SHA mismatch")
    diag = json.load(open(os.path.join(V, "v4_local_diagnostics.json"), encoding="utf-8"))
    for gi in ("1673", "3101"):
        check(gi in diag["frames"] and diag["frames"][gi].get("status") == "run",
              f"local ROI diagnostics missing for g{gi}")

    out = {"ok": not errors, "gate_pass": (not errors) and (not redline_errors),
           "consistency_ok": not errors, "redline_all_pass": not redline_errors,
           "errors": errors, "redline_errors": redline_errors,
           "frames": {"fps30": len(fps_rows), "compare": len(cmp_sum), "total": len(all_rows)},
           "bg_checks": bg_checks, "csv_checks": csv_checks,
           "average_max_abs_diff": max(avg_diff.values()) if avg_diff else None,
           "same_caliber_max_abs_diff": max((v for d in same_diff.values() for v in d.values()), default=None),
           "redlines": redlines, "boundary": boundary,
           "render_images": len(fps_rows + cmp_sum) * 3, "compare_images": len(cmp_sum) * 3,
           "run_meta": meta}
    json.dump(out, open(os.path.join(V, "v4_34_audit.json"), "w"), ensure_ascii=False, indent=2)
    print("V4_34_AUDIT", json.dumps({"ok": out["ok"], "gate_pass": out["gate_pass"],
          "consistency_ok": out["consistency_ok"],
          "redline_all_pass": out["redline_all_pass"], "errors": errors[:10], "redline_errors": redline_errors[:10],
          "redlines": {k: v["status"] for k, v in redlines.items()},
          "boundary": boundary, "gpu_peak_mib": meta.get("gpu_peak_mib"),
          "elapsed_sec": meta.get("elapsed_sec")}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
