#!/usr/bin/env python3
"""Generic trace replay for one parent instance's L2 crops.

No L1 re-run. Reuses parent maps from existing npz. Uses original model/vocab/
thresholds/preprocessing. Trace switch and inputs come from a JSON config; no
frame-ID business special-cases. Outputs go to a separate diagnostic directory.
"""
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config  # noqa: E402
from transforms import RoiTransform  # noqa: E402
from hierarchy_v4 import load_v4  # noqa: E402


def bbox_pixels(mask):
    m = np.asarray(mask, bool)
    n = int(m.sum())
    if n == 0:
        return {"bbox": None, "pixels": 0}
    ys, xs = np.where(m)
    return {"bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "pixels": n}


def main():
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
    out = cfg["output_dir"]; os.makedirs(out, exist_ok=True)
    # verify original vocab hash
    sha = hashlib.sha256(open(cfg["vocab_path"], "rb").read()).hexdigest()
    assert sha == cfg["vocab_sha256"], (sha, cfg["vocab_sha256"])
    v, classes, parents, parts = load_v4(cfg["vocab_path"])
    z = np.load(cfg["npz_path"])
    pcls = z["parent_class_map"]; pinst = z["parent_instance_map"]; q = z["part_class_map"]
    lab = z["label_map"]; conf = z["part_conf_map"]
    pid = int(cfg["parent_instance_id"])
    pm = pinst == pid
    assert pm.any(), "parent instance not found"
    pcid = int(np.bincount(pcls[pm]).argmax())
    part_ids = [cid for cid, c in parts.items() if int(c["parent_class_id"]) == pcid]
    part_ids.sort()
    thresholds = {cid: float(parts[cid]["threshold"]) for cid in part_ids}
    tracking = json.load(open(cfg["part_crop_tracking"], encoding="utf-8"))[cfg["global_index"]]
    crops = [c for c in tracking if int(c["parent_instance_id"]) == pid]
    assert len(crops) == len(cfg["crop_rois"]) if "crop_rois" in cfg else True
    man = {r["global_index"]: r for r in csv.DictReader(open(cfg["manifest"], encoding="utf-8"))}
    r = man[cfg["global_index"]]
    img = cv2.imread(os.path.join(cfg["photo_root"], r["flight"], r["filename"]))
    H8, W8 = img.shape[:2]
    Hp, Wp = pcls.shape

    gcfg = load_config()
    dtype = cfg.get("dtype", gcfg["gate3"]["segment"]["dtype"])
    autocast = dtype == "fp16"
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    sam = SAM2ImagePredictor(build_sam2(
        gcfg["project"]["sam2_cfg"], gcfg["project"]["sam2_ckpt"], device="cuda"))

    candidates = []
    for c in crops:
        seg = int(c.get("segment_index", 0)); roi = [int(v) for v in c["roi8k"]]
        tf = RoiTransform.from_roi(W8, H8, roi, int(cfg["model_size"]), pad=False)
        model = tf.to_model_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        Hm, Wm = model.shape[:2]
        assert [Wm, Hm] == list(c.get("transform", {}).get("model_wh", [Wm, Hm]))
        pil = Image.fromarray(model)
        prompts = [" . ".join(parts[cid]["phrases"]) + " ." for cid in part_ids]
        inputs = proc(images=[pil] * len(part_ids), text=prompts, return_tensors="pt",
                      padding=True, truncation=True).to("cuda")
        if autocast:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                model_out = gd(**inputs)
        else:
            with torch.no_grad():
                model_out = gd(**inputs)
        res_list = proc.post_process_grounded_object_detection(
            model_out, input_ids=inputs.input_ids,
            threshold=min(thresholds.values()),
            text_threshold=float(cfg.get("txt_threshold", 0.25)),
            target_sizes=[(Hm, Wm)] * len(part_ids))
        backend_wh = [int(inputs["pixel_values"].shape[-2]), int(inputs["pixel_values"].shape[-1])]
        sam.set_image(model)
        for cid, res in zip(part_ids, res_list):
            labels_text = res.get("text_labels", [])
            boxes = res["boxes"].tolist(); scores = res["scores"].tolist()
            for bi, (b, sc) in enumerate(zip(boxes, scores)):
                if sc < thresholds[cid]:
                    continue
                cid_str = f"g{cfg['global_index']}_p{pid}_seg{seg}_c{cid}_b{bi}"
                mk, iou, _ = sam.predict(box=np.asarray(b, np.float32), multimask_output=False)
                raw_model = mk[0] > 0
                full8k = tf.mask_to_orig(raw_model, (H8, W8))
                crop8k = full8k[roi[1]:roi[3], roi[0]:roi[2]]
                m2048 = cv2.resize(full8k.astype(np.uint8), (Wp, Hp),
                                   interpolation=cv2.INTER_NEAREST) > 0
                clipped = m2048 & pm
                out_px = int((m2048 & (~pm)).sum())
                candidates.append({
                    "candidate_id": cid_str, "segment_index": seg, "roi8k": roi,
                    "class_id": cid, "class_label": parts[cid]["label"],
                    "matched_text": labels_text[bi] if bi < len(labels_text) else "",
                    "score": float(sc), "raw_box_model_xyxy": [float(v) for v in b],
                    "model_wh": [Hm, Wm], "backend_input_wh": backend_wh,
                    "coord": {"gdinobox": "model_input_xyxy", "sam2_box": "model_input_xyxy same as GDINO box",
                              "sam2_raw_mask": "model_input_mask", "crop": "8K crop xy",
                              "full": "8K full-image xy", "map": "2048 map xy"},
                    "transform": tf.meta(),
                    "stages": {
                        "gdinobox": {"coord": "model_input_xyxy", "bbox": [float(v) for v in b],
                                      "pixels": None, "score": float(sc), "matched_text": labels_text[bi] if bi < len(labels_text) else ""},
                        "sam2_raw_mask_model": {"coord": "model_input_mask", **bbox_pixels(raw_model), "shape": list(raw_model.shape)},
                        "mask_crop8k": {"coord": "8K crop", **bbox_pixels(crop8k), "shape": list(crop8k.shape)},
                        "mask_full8k": {"coord": "8K full", **bbox_pixels(full8k), "shape": list(full8k.shape)},
                        "mask2048": {"coord": "2048 map", **bbox_pixels(m2048), "shape": list(m2048.shape)},
                        "parent_clipped": {"coord": "2048 map", **bbox_pixels(clipped), "shape": list(clipped.shape), "outside_pixels": out_px},
                    },
                    "mask_model": raw_model, "mask_crop8k": crop8k, "mask_full8k": full8k,
                    "mask2048": m2048, "clipped2048": clipped, "outside_pixels": out_px,
                })
    # cross-segment union/intersection/exclusive on 2048 full grid
    seg0 = np.zeros((Hp, Wp), bool); seg1 = np.zeros((Hp, Wp), bool)
    for c in candidates:
        (seg0 if c["segment_index"] == 0 else seg1)[:] |= c["mask2048"]
    inter = seg0 & seg1; union = seg0 | seg1; only0 = seg0 & ~seg1; only1 = seg1 & ~seg0
    # replay arbitration for this parent instance
    best_p = np.zeros((Hp, Wp), np.uint8); best_s = np.zeros((Hp, Wp), np.float32)
    rc = np.zeros((Hp, Wp), np.uint8); rconf = np.zeros((Hp, Wp), np.float16); rpp = np.zeros((Hp, Wp), np.uint32)
    for c in candidates:
        cid = c["class_id"]; prio = int(parts[cid]["priority"]); sc = c["score"]
        upd = c["clipped2048"] & ((prio > best_p) | ((prio == best_p) & (sc > best_s)))
        if upd.any():
            rc[upd] = cid; rconf[upd] = np.float16(sc); rpp[upd] = pid
            best_p[upd] = prio; best_s[upd] = sc
    replay_label = pcls.copy(); replay_conf = z["parent_conf_map"].copy()
    partmask = rc > 0
    replay_label[partmask] = rc[partmask]; replay_conf[partmask] = rconf[partmask]
    for c in candidates:
        c["stages"]["final_arbitration"] = {
            "coord": "2048 map", "won_pixels": int((c["clipped2048"] & (rc == c["class_id"])).sum()),
            "class_map_pixels": int((rc == c["class_id"]).sum())}
    # reproduction checks
    orig5 = (q == 5) & pm; replay5 = (rc == 5) & pm
    orig3 = (q == 3) & pm; replay3 = (rc == 3) & pm
    check = {
        "rooftop_original_pixels": int(orig5.sum()), "rooftop_replay_pixels": int(replay5.sum()),
        "rooftop_intersection": int((orig5 & replay5).sum()), "rooftop_union": int((orig5 | replay5).sum()),
        "rooftop_equal": bool(np.array_equal(orig5, replay5)),
        "class3_original_pixels": int(orig3.sum()), "class3_replay_pixels": int(replay3.sum()),
        "class3_equal": bool(np.array_equal(orig3, replay3)),
        "label_equal_on_parent": bool(np.array_equal(replay_label[pm], lab[pm])),
        "part_class_equal_on_parent": bool(np.array_equal(rc[pm], q[pm])),
    }
    # save masks
    keys = {}
    for c in candidates:
        base = c["candidate_id"]
        keys[base + "_model"] = c["mask_model"]
        keys[base + "_crop8k"] = c["mask_crop8k"]
        keys[base + "_full8k"] = c["mask_full8k"]
        keys[base + "_m2048"] = c["mask2048"]
        keys[base + "_clipped2048"] = c["clipped2048"]
    np.savez_compressed(os.path.join(out, "trace_masks.npz"), **keys)
    # strip arrays from json
    for c in candidates:
        for k in ["mask_model", "mask_crop8k", "mask_full8k", "mask2048", "clipped2048"]:
            c.pop(k, None)
    meta = {"config": cfg, "parent_instance_id": pid, "parent_class_id": pcid,
            "part_class_ids": part_ids, "parent_pixels": int(pm.sum()),
            "candidates": candidates, "cross_segment_2048": {
                "seg0": bbox_pixels(seg0), "seg1": bbox_pixels(seg1),
                "intersection": bbox_pixels(inter), "union": bbox_pixels(union),
                "seg0_exclusive": bbox_pixels(only0), "seg1_exclusive": bbox_pixels(only1)},
            "reproduction_check": check,
            "earliest_stage": None}
    json.dump(meta, open(os.path.join(out, "trace_candidates.json"), "w"), ensure_ascii=False, indent=2)
    # per-stage CSV
    rows = []
    for c in candidates:
        for stage, v in c["stages"].items():
            rows.append({"candidate_id": c["candidate_id"], "stage": stage,
                         "coord": v.get("coord", ""), "bbox": json.dumps(v.get("bbox")),
                         "pixels": v.get("pixels", v.get("won_pixels")), "score": c["score"],
                         "matched_text": c["matched_text"]})
    with open(os.path.join(out, "trace_stage_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["candidate_id", "stage", "coord", "bbox", "pixels", "score", "matched_text"])
        w.writeheader(); w.writerows(rows)
    # candidate visuals: raw box and clipped mask on crop
    for c in candidates:
        x0, y0, x1, y1 = c["roi8k"]; crop = img[y0:y1, x0:x1].copy()
        # raw mask model -> crop for visualization
        raw_full = RoiTransform.from_roi(W8, H8, c["roi8k"], int(cfg["model_size"]), pad=False).mask_to_orig(
            np.load(os.path.join(out, "trace_masks.npz"))[c["candidate_id"] + "_model"], (H8, W8))
        raw_crop = raw_full[y0:y1, x0:x1]
        raw_crop = cv2.resize(raw_crop.astype(np.uint8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST) > 0
        vis = crop.copy(); vis[raw_crop] = (0.35 * np.array([255, 40, 40]) + 0.65 * vis[raw_crop]).astype(np.uint8)
        b = c["raw_box_model_xyxy"]
        # box in model -> crop: model box -> orig -> crop
        bo = RoiTransform.from_roi(W8, H8, c["roi8k"], int(cfg["model_size"]), pad=False).box_to_orig(b)
        cv2.rectangle(vis, (int(bo[0] - x0), int(bo[1] - y0)), (int(bo[2] - x0), int(bo[3] - y0)), (0, 255, 255), 4)
        cv2.putText(vis, f"{c['candidate_id']} {c['matched_text']} {c['score']:.4f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(out, f"trace_{c['candidate_id']}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # decide earliest anomaly from stages
    for c in candidates:
        box = c["stages"]["gdinobox"]; raw = c["stages"]["sam2_raw_mask_model"]
        Wc = c["roi8k"][2] - c["roi8k"][0]; Hc = c["roi8k"][3] - c["roi8k"][1]
        if box["bbox"] is not None:
            bw = (box["bbox"][2] - box["bbox"][0]) / max(c["model_wh"][1], 1)
            bh = (box["bbox"][3] - box["bbox"][1]) / max(c["model_wh"][0], 1)
            if bw > 0.8 or bh > 0.8:
                meta["earliest_stage"] = "gdinobox: box covers >80% of model crop before SAM2"
    if meta["earliest_stage"] is None:
        meta["earliest_stage"] = "sam2_raw_mask_model: inspect raw mask; GDINO box below 80%"
    json.dump(meta, open(os.path.join(out, "trace_candidates.json"), "w"), ensure_ascii=False, indent=2)
    print("TRACE_DONE", json.dumps({"check": check, "earliest": meta["earliest_stage"],
                                    "cross": meta["cross_segment_2048"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
