#!/usr/bin/env python3
"""Finalize v4 30+4 reporting from completed per-frame outputs.

Inference already ran for all 34 frames.  This script only re-reads the
finished npz/meta/render artifacts and writes the summary, redline, checks,
tracking and run-meta files.  It never runs the model and never touches
stage1_sem/pilot_30/.
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time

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
COLS = ["region", "global_index", "source", "parent_BG_ratio", "part_ratio_full",
        "part_ratio_of_parent", "unknown_pixels", "area_prior_warnings", "actual_rejects",
        "failure_reason", "total_instances", "part_parent_instances", "part_candidates",
        "part_outside_pixels", "raw_parent_candidates", "deduped_parent_candidates",
        "valid_parent_instances", "tiny_parent_instances", "crop_parent_instances",
        "total_crops", "skipped_tiny", "elongated_instances", "boundary_dropped",
        "boundary_recheck_crops", "recheck_raw", "recheck_after_dedup",
        "recheck_won_pixels", "fullscreen_parent_candidates"]


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label_metrics(lm):
    bc = np.bincount(lm.ravel(), minlength=21)
    n = lm.size
    return {"BG": round(float(bc[0] / n * 100), 3),
            **{name: round(float(bc[i] / n * 100), 3) for name, i in CLS_INDEX.items()}}


def main():
    t0 = time.time()
    frozen = read_rows(os.path.join(FROZEN, "pilot_30_frames.csv"))
    frozen_cmp = read_rows(os.path.join(FROZEN, "pilot_compare_frames.csv"))
    all_spec = [("fps30", r) for r in frozen] + [("compare", r) for r in frozen_cmp]

    rows, metas = [], {}
    for scope, spec in all_spec:
        gi, reg = spec["global_index"], spec["region"]
        mp = os.path.join(V, "seg", reg, f"seg_{gi}_meta.json")
        meta = json.load(open(mp, encoding="utf-8"))
        st = meta["stats"]
        rec = {"region": reg, "global_index": gi, "source": scope}
        for c in COLS[3:]:
            rec[c] = st[c]
        rows.append(rec)
        metas[gi] = meta
    fps = [r for r in rows if r["source"] == "fps30"]
    cmp = [r for r in rows if r["source"] == "compare"]

    # 30-frame summary + numeric-only average
    with open(os.path.join(V, "pilot_v4_30_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader(); w.writerows(fps)
        av = {"region": "A+B", "global_index": "AVERAGE", "source": "fps30", "failure_reason": "-"}
        for c in [c for c in COLS[3:] if c != "failure_reason"]:
            av[c] = round(float(np.mean([float(x[c]) for x in fps])), 4)
        w.writerow(av)
    with open(os.path.join(V, "pilot_v4_4_regression_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader(); w.writerows(cmp)

    # same-caliber label metrics vs read-only flat v3.0
    same = []
    for scope, spec in all_spec:
        gi, reg = spec["global_index"], spec["region"]
        v4_lm = np.load(os.path.join(V, "seg", reg, f"seg_{gi}.npz"))["label_map"]
        flat_lm = np.load(os.path.join(FLAT, reg, f"seg_{gi}.npz"))["label_map"]
        for source, lm in (("flat_v3", flat_lm), ("v4_label", v4_lm)):
            same.append({"scope": scope, "frame": gi, "region": reg, "source": source, **label_metrics(lm)})
    for direction in ("flat_v3", "v4_label"):
        rr = [x for x in same if x["scope"] == "fps30" and x["source"] == direction]
        met = {"scope": "fps30_mean", "frame": "AVERAGE", "region": "A+B", "source": direction}
        for c in METRICS:
            met[c] = round(float(np.mean([x[c] for x in rr])), 3)
        same.append(met)
    same_cols = ["scope", "frame", "region", "source"] + METRICS
    with open(os.path.join(V, "v4_vs_flat_label_same_caliber_30avg_4frames.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=same_cols, extrasaction="ignore")
        w.writeheader(); w.writerows(same)

    # BG equality and CSV<->NPZ, all 34 frames
    bg_checks, csv_checks = [], []
    for scope, spec in all_spec:
        gi, reg = spec["global_index"], spec["region"]
        z = np.load(os.path.join(V, "seg", reg, f"seg_{gi}.npz"))
        p, lab = z["parent_class_map"], z["label_map"]
        pbg, lbg = (p == 0), (lab == 0)
        bg_checks.append({"region": reg, "global_index": gi, "source": scope,
                          "parent_bg": int(pbg.sum()), "label_bg": int(lbg.sum()),
                          "pixels": int(lab.size), "equal": bool(np.array_equal(pbg, lbg))})
        counts = read_rows(os.path.join(V, "render", f"{reg}_{gi}_counts.csv"))
        got = {}
        for x in counts:
            got.setdefault(x["layer"], {})[x["class"]] = int(x["pixels"])
        for layer, arr in (("parent", z["parent_class_map"]), ("part", z["part_class_map"]), ("label", lab)):
            bc = np.bincount(arr.ravel(), minlength=21)
            exp = {render_layers.NAMES[i]: int(bc[i]) for i in range(1, 21) if bc[i] > 0}
            csv_checks.append({"region": reg, "global_index": gi, "layer": layer,
                               "ok": got.get(layer, {}) == exp})
    assert all(x["equal"] for x in bg_checks)
    assert all(x["ok"] for x in csv_checks)

    # pre-registered redlines: manifest keys are strings
    man_err = json.load(open(os.path.join(FROZEN, "error_manifest.json"), encoding="utf-8"))["pre_registered"]
    red = {}
    for r in cmp:
        gi = r["global_index"]
        met = label_metrics(np.load(os.path.join(V, "seg", r["region"], f"seg_{gi}.npz"))["label_map"])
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
        red[gi] = {"status": "PASS" if all(x["pass"] for x in reasons) else "FAIL",
                   "metrics": met, "rules": reasons}
    json.dump({"redlines": red, "all_pass": all(v["status"] == "PASS" for v in red.values())},
              open(os.path.join(V, "redline_status.json"), "w"), ensure_ascii=False, indent=2)

    json.dump({"checks_bg": bg_checks, "render_checks": csv_checks,
               "all_bg_equal": all(x["equal"] for x in bg_checks),
               "all_render_ok": all(x["ok"] for x in csv_checks)},
              open(os.path.join(V, "v4_34_checks.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({r["global_index"]: metas[r["global_index"]]["part_crops"] for r in rows},
              open(os.path.join(V, "part_crop_tracking_34.json"), "w"), ensure_ascii=False, indent=2)

    logp = os.path.join(V, "logs", "v4_34.log")
    peaks = [float(x) for x in re.findall(r"peak=([0-9.]+)MiB", open(logp, encoding="utf-8").read())]
    mtime = os.stat(logp).st_mtime
    birth = float(subprocess.check_output(["stat", "-c", "%W", logp]).decode().strip())
    if birth <= 0:
        birth = mtime - 1.0
        birth_source = "mtime_fallback"
    else:
        birth_source = "log_birthtime"
    boundary = {
        "fps30": {"dropped": int(sum(int(r["boundary_dropped"]) for r in fps)),
                  "recheck_crops": int(sum(int(r["boundary_recheck_crops"]) for r in fps)),
                  "frames_with_drop": [r["global_index"] for r in fps if int(r["boundary_dropped"]) > 0]},
        "compare": [{"global_index": r["global_index"], "region": r["region"],
                     "dropped": int(r["boundary_dropped"]),
                     "recheck_crops": int(r["boundary_recheck_crops"])} for r in cmp]}
    meta_out = {"frames": len(rows), "fps30": len(fps), "compare": len(cmp),
                "gpu_peak_mib": max(peaks) if peaks else None,
                "elapsed_sec": round(mtime - birth, 1),
                "elapsed_source": birth_source,
                "finalize_sec": round(time.time() - t0, 1),
                "vocab_path": VOCAB,
                "vocab_sha256": hashlib.sha256(open(VOCAB, "rb").read()).hexdigest(),
                "output_dir": V, "flat_baseline_read_only": os.path.join(S, "pilot_30"),
                "area_status": "unknown", "area_reject_disabled": True,
                "actual_rejects_total": int(sum(int(r["actual_rejects"]) for r in rows)),
                "boundary": boundary,
                "note": "inference completed for all 34 frames; finalize re-reads npz/meta/render only"}
    assert meta_out["frames"] == 34 and meta_out["vocab_sha256"] == VOCAB_SHA
    json.dump(meta_out, open(os.path.join(V, "v4_34_run_meta.json"), "w"), ensure_ascii=False, indent=2)
    print("FINALIZE_OK", json.dumps({"redlines": {k: v["status"] for k, v in red.items()},
          "avg_max_dropped": max(int(r["boundary_dropped"]) for r in fps),
          "gpu_peak_mib": meta_out["gpu_peak_mib"], "elapsed_sec": meta_out["elapsed_sec"],
          "finalize_sec": meta_out["finalize_sec"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
