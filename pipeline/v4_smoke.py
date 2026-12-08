#!/usr/bin/env python3
"""v4 2-frame real smoke: g3173 + g3101, parent/part maps, render, diagnostics."""
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402
from adapters.grounding_sam2 import GroundingSam2Adapter  # noqa: E402
from hierarchy_v4 import load_v4, run_parent_layer, run_part_layer, frame_stats  # noqa: E402
import render_layers  # noqa: E402

V4 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "configs", "01_scene_vocab_v4.json")
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
OUT = os.path.join(S, "pilot_v4")
FRAMES = [("B", "3173"), ("A", "3101")]


def load_manifest():
    p = os.path.join(S, "photo_split_manifest.csv")
    return {r["global_index"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}


def load_rgb(path, max_side=2048):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    s = min(1.0, float(max_side) / max(h, w))
    if s < 1.0:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), bgr


def diag_roi(roi_norm, parent_maps, part_maps, p_cands, q_cands):
    H, W = parent_maps["parent_class_map"].shape
    x0 = int(round(roi_norm[0] * W)); y0 = int(round(roi_norm[1] * H))
    x1 = int(round(roi_norm[2] * W)); y1 = int(round(roi_norm[3] * H))
    p = parent_maps["parent_class_map"][y0:y1, x0:x1]
    q = part_maps["part_class_map"][y0:y1, x0:x1]
    inst = parent_maps["parent_instance_map"][y0:y1, x0:x1]
    lab = part_maps["label_map"][y0:y1, x0:x1]
    pc = {str(k): int((p == k).sum()) for k in range(1, 21) if (p == k).any()}
    qc = {str(k): int((q == k).sum()) for k in range(1, 21) if (q == k).any()}
    lc = {str(k): int((lab == k).sum()) for k in range(1, 21) if (lab == k).any()}
    p_src = []
    for c in p_cands:
        b = c["box"]
        if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
            continue
        p_src.append({"class_id": int(c["class_id"]), "score": round(float(c["score"]), 4),
                      "box": [round(float(v), 1) for v in b], "origin": c.get("source", "unknown")})
    q_src = []
    for c in q_cands:
        b = list(c["box"])
        tr = c.get("transform") or {}
        ow = (tr.get("orig_wh") or [W, H])[0]
        scale = float(W) / max(float(ow), 1.0)  # 8K part boxes -> 2048 map coords
        b = [v * scale for v in b]
        if b[2] < x0 or b[0] > x1 or b[3] < y0 or b[1] > y1:
            continue
        q_src.append({"class_id": int(c["class_id"]), "score": round(float(c["score"]), 4),
                      "parent_instance_id": int(c.get("parent_instance_id", 0)),
                      "outside_pixels": int(c.get("outside_pixels", 0))})
    # pairwise overlap among parent candidates in ROI
    overlaps = []
    for i in range(len(p_cands)):
        for j in range(i + 1, len(p_cands)):
            a = p_cands[i]["mask"][y0:y1, x0:x1]
            b = p_cands[j]["mask"][y0:y1, x0:x1]
            inter = int((a & b).sum())
            if inter > 0:
                overlaps.append({"a": int(p_cands[i]["class_id"]), "b": int(p_cands[j]["class_id"]),
                                 "pixels": inter})
    overlaps.sort(key=lambda x: -x["pixels"])
    return {"roi_px": [x0, y0, x1, y1], "parent_winner_pixels": pc,
            "part_winner_pixels": qc, "label_winner_pixels": lc,
            "parent_instance_ids": [int(v) for v in np.unique(inst) if v],
            "parent_candidates_in_roi": p_src, "part_candidates_in_roi": q_src,
            "parent_overlaps_top": overlaps[:10]}


def side_by_side(old_path, new_path, out_path, label_old, label_new, width=900):
    old = Image.open(old_path).convert("RGB"); new = Image.open(new_path).convert("RGB")
    old = old.resize((width, int(old.height * width / old.width)))
    new = new.resize((width, int(new.height * width / new.width)))
    H = max(old.height, new.height)
    c = Image.new("RGB", (width * 2, H + 30), (245, 245, 245))
    c.paste(old, (0, 30)); c.paste(new, (width, 30))
    d = ImageDraw.Draw(c)
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20)
    except Exception:
        font = ImageFont.load_default()
    d.text((6, 5), label_old, fill=(160, 30, 30), font=font)
    d.text((width + 6, 5), label_new, fill=(20, 120, 40), font=font)
    c.save(out_path, quality=88)
    return c


def main():
    cfg = load_config()
    try:
        import torch
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch = None
    os.makedirs(os.path.join(OUT, "seg", "A"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "seg", "B"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "render"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "compare"), exist_ok=True)
    vocab, classes, parents, parts = load_v4(V4)
    man = load_manifest()
    adapter = GroundingSam2Adapter(cfg)
    diag = json.load(open(os.path.join(OUT, "v4_local_diagnostics.json"), encoding="utf-8"))
    rows = []
    tracks = {}
    for region, gi in FRAMES:
        r = man[gi]
        path = os.path.join(cfg["project"]["photo_root"], r["flight"], r["filename"])
        img2048, _ = load_rgb(path, 2048)
        bgr8 = cv2.imread(path)
        img8k = cv2.cvtColor(bgr8, cv2.COLOR_BGR2RGB)
        print(f"[{region} g{gi}] parent layer {img2048.shape}", flush=True)
        pm = run_parent_layer(img2048, adapter, parents, cfg.get("gate3", {}).get("segment", {}),
                              model_size=1024, image8k=img8k, recheck_budget=1)
        print(f"[{region} g{gi}] parent instances {len(pm['instance_meta'])} "
              f"recheck {pm.get('recheck_raw')}/{pm.get('recheck_after_dedup')}", flush=True)
        qm = run_part_layer(img8k, pm, adapter, parts, cfg.get("gate3", {}).get("segment", {}),
                            model_size=1024)
        stats = frame_stats(pm, qm, parents, parts, area_status="unknown")
        npz = os.path.join(OUT, "seg", region, f"seg_{gi}.npz")
        np.savez_compressed(
            npz,
            parent_class_map=pm["parent_class_map"],
            parent_instance_map=pm["parent_instance_map"],
            parent_conf_map=pm["parent_conf_map"],
            part_class_map=qm["part_class_map"],
            part_conf_map=qm["part_conf_map"],
            part_parent_instance_map=qm["part_parent_instance_map"],
            label_map=qm["label_map"],
            label_conf_map=qm["label_conf_map"],
            parent_instance_meta=np.array(json.dumps(pm["instance_meta"], ensure_ascii=False)),
        )
        meta = {"region": region, "global_index": int(gi), "stats": stats,
                "parent_instance_meta": pm["instance_meta"],
                "parent_rejected": pm["rejected"],
                "part_outside": qm["outside"],
                "part_crops": qm["crops"],
                "backend_input_wh": next((c.get("backend_input_wh") for c in qm["crops"]
                                          if c.get("backend_input_wh")), None)}
        json.dump(meta, open(os.path.join(OUT, "seg", region, f"seg_{gi}_meta.json"), "w"),
                  ensure_ascii=False, indent=2)
        render_layers.render(npz, img2048, os.path.join(OUT, "render"), f"{region}_{gi}")
        rows.append({"region": region, "global_index": int(gi),
                     "parent_BG": stats["parent_BG_ratio"],
                     "part_ratio_full": stats["part_ratio_full"],
                     "part_ratio_of_parent": stats["part_ratio_of_parent"],
                     "unknown_pixels": stats["unknown_pixels"],
                     "area_prior_warnings": stats["area_prior_warnings"],
                     "actual_rejects": stats["actual_rejects"],
                     "failure_reason": stats["failure_reason"],
                     "parent_instances": stats["total_instances"],
                     "part_parent_instances": stats["part_parent_instances"],
                     "part_candidates": stats["part_candidates"],
                     "part_outside_pixels": stats["part_outside_pixels"],
                     "raw_parent_candidates": stats["raw_parent_candidates"],
                     "deduped_parent_candidates": stats["deduped_parent_candidates"],
                     "valid_parent_instances": stats["valid_parent_instances"],
                     "tiny_parent_instances": stats["tiny_parent_instances"],
                     "crop_parent_instances": stats["crop_parent_instances"],
                     "total_crops": stats["total_crops"],
                     "skipped_tiny": stats["skipped_tiny"],
                     "elongated_instances": stats["elongated_instances"],
                     "boundary_dropped": stats["boundary_dropped"],
                     "boundary_recheck_crops": stats["boundary_recheck_crops"],
                     "recheck_raw": stats["recheck_raw"],
                     "recheck_after_dedup": stats["recheck_after_dedup"],
                     "recheck_won_pixels": stats["recheck_won_pixels"],
                     "fullscreen_parent_candidates": stats["fullscreen_parent_candidates"]})
        # local diagnostics
        if gi in diag["frames"]:
            roi = diag["frames"][gi]["roi_norm"]
            res = diag_roi(roi, pm, qm, pm["candidates"], qm["candidates"])
            diag["frames"][gi].update({"status": "run", "result": res})
        # compare v3 flat vs v4 parent/part/label
        old = os.path.join(S, "pilot_30", "seg", region, f"seg_{gi}_overlay.jpg")
        for layer in ("parent", "part", "label"):
            new = os.path.join(OUT, "render", f"{region}_{gi}_{layer}.jpg")
            if os.path.exists(old) and os.path.exists(new):
                side_by_side(old, new, os.path.join(OUT, "compare", f"compare_{gi}_{layer}.jpg"),
                             f"OLDFLAT v3.0 g{gi} {region}", f"NEW v4 {layer} g{gi} {region}")
        tracks[str(gi)] = qm["crops"]
        print(f"[{region} g{gi}] done BG={stats['parent_BG_ratio']} parts={stats['part_ratio_full']}", flush=True)
    # summary CSV
    cols = ["region", "global_index", "parent_BG", "part_ratio_full", "part_ratio_of_parent",
            "unknown_pixels", "area_prior_warnings", "actual_rejects", "failure_reason",
            "parent_instances", "part_parent_instances", "part_candidates", "part_outside_pixels",
            "raw_parent_candidates", "deduped_parent_candidates", "valid_parent_instances",
            "tiny_parent_instances", "crop_parent_instances", "total_crops", "skipped_tiny",
            "elongated_instances", "boundary_dropped", "boundary_recheck_crops", "recheck_raw", "recheck_after_dedup", "recheck_won_pixels",
            "fullscreen_parent_candidates"]
    with open(os.path.join(OUT, "pilot_v4_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    json.dump(diag, open(os.path.join(OUT, "v4_local_diagnostics.json"), "w"),
              ensure_ascii=False, indent=2)
    json.dump(tracks, open(os.path.join(OUT, "part_crop_tracking.json"), "w"),
              ensure_ascii=False, indent=2)
    import hashlib
    vocab_sha = hashlib.sha256(open(V4, "rb").read()).hexdigest()
    gpu_peak = None
    if torch is not None:
        try:
            gpu_peak = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        except Exception:
            gpu_peak = None
    json.dump({"frames": rows, "frames_run": [int(g) for _, g in FRAMES],
               "vocab_path": V4, "vocab_sha256": vocab_sha,
               "vocab_source": "reused v4.0 from commit 71316d4 (no window experiment)",
               "gpu_peak_mib": gpu_peak,
               "output_dir_boundary": OUT,
               "area_status": "unknown", "note": "no depth map in 2D smoke; physical area unknown"},
              open(os.path.join(OUT, "v4_smoke_report.json"), "w"), ensure_ascii=False, indent=2)
    print("V4_SMOKE_DONE", rows, flush=True)


if __name__ == "__main__":
    main()
