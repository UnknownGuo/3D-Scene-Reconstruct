#!/usr/bin/env python3
"""Minimal point diagnostics for g1673 L1 grass loss and g1734/g2132 rooftop overfire.

Read-only: loads original config/vocab, reads existing parent maps, runs only
the requested single-frame/single-crop replays, writes under pilot_v4/diag2_trace/.
No production file, threshold, vocab or redline is modified.
"""
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config
from adapters.grounding_sam2 import (GroundingSam2Adapter, RealGroundingSam2Backend,
                                     Detection)
from hierarchy_v4 import load_v4, dedup_candidates, tile_rois, boundary_decision
from v4_smoke import load_rgb
import render_layers

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V = os.path.join(S, "pilot_v4")
OUT = os.path.join(V, "diag2_trace")
VOCAB = os.path.join(REPO, "configs", "01_scene_vocab_v4.json")
VOCAB_SHA = "a6d446de75584d624f455893fd22a4520dddf73b6427935d5c0eb15ca8e4469a"
os.makedirs(OUT, exist_ok=True)


class TracingBackend(RealGroundingSam2Backend):
    """Same GDINO/SAM2 I/O, plus text_labels and per-call detections."""

    def detect(self, model_rgb, prompts, thresholds, chunk=3):
        H, W = model_rgb.shape[:2]
        pil = self.Image.fromarray(model_rgb)
        cids = list(prompts.keys())
        out, last, all_dets = [], [], []
        for i in range(0, len(cids), chunk):
            part = cids[i:i + chunk]
            txt = [prompts[c] for c in part]
            inputs = self.proc(images=[pil] * len(part), text=txt,
                               return_tensors="pt", padding=True, truncation=True).to("cuda")
            self.last_input_wh = [int(inputs["pixel_values"].shape[-2]),
                                  int(inputs["pixel_values"].shape[-1])]
            if self.autocast:
                with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16):
                    res = self.gd(**inputs)
            else:
                with self.torch.no_grad():
                    res = self.gd(**inputs)
            res_list = self.proc.post_process_grounded_object_detection(
                res, input_ids=inputs.input_ids,
                threshold=min(thresholds[c] for c in part),
                text_threshold=float(os.environ.get("SEG_TXT_TH", 0.25)),
                target_sizes=[(H, W)] * len(part))
            for c, r in zip(part, res_list):
                labels = r.get("text_labels")
                if labels is None:
                    labels = r.get("labels")
                if labels is None:
                    labels = [""] * len(r["boxes"])
                for b, sc, tl in zip(r["boxes"].tolist(), r["scores"].tolist(), labels):
                    item = {"class_id": int(c), "score": float(sc),
                            "box_model": [float(v) for v in b],
                            "matched_text": str(tl),
                            "backend_input_wh": list(self.last_input_wh),
                            "above_threshold": bool(sc >= thresholds[c])}
                    all_dets.append(item)
                    if sc >= thresholds[c]:
                        d = Detection(c, [float(v) for v in b], float(sc), phrase=str(tl))
                        out.append(d)
                        last.append(item)
        self.last_dets = last
        self.last_all_dets = all_dets
        return out


def bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def counts_in(mask, roi, n=21):
    x0, y0, x1, y1 = roi
    bc = np.bincount(mask[y0:y1, x0:x1].ravel(), minlength=n)
    tot = int((x1 - x0) * (y1 - y0))
    return {"BG": int(bc[0]), "grass": int(bc[9]), "bare": int(bc[11]),
            "building": int(bc[1]), "pixels": tot}


def dedup_with_trace(cands, iou_thr=0.65):
    kept = []
    for cid in sorted({c["class_id"] for c in cands}):
        cc = sorted([c for c in cands if c["class_id"] == cid], key=lambda x: -x["score"])
        k = []
        for c in cc:
            best = 0.0
            for h in k:
                ix0 = max(c["box"][0], h["box"][0]); iy0 = max(c["box"][1], h["box"][1])
                ix1 = min(c["box"][2], h["box"][2]); iy1 = min(c["box"][3], h["box"][3])
                inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
                ua = (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1])
                ub = (h["box"][2] - h["box"][0]) * (h["box"][3] - h["box"][1])
                best = max(best, inter / max(ua + ub - inter, 1e-9))
            if best <= iou_thr:
                k.append(c); kept.append(c)
    return kept


def trace_parent(image, adapter, parents, tag, full_ms, tile_ms):
    H, W = image.shape[:2]
    classes = {cid: c["phrases"] for cid, c in parents.items()}
    thresholds = {cid: float(c["threshold"]) for cid, c in parents.items()}
    sources = [("full", [0, 0, W, H], full_ms)]
    sources += [("tile", r, tile_ms) for r in tile_rois(W, H, 2, 0.60)]
    raw = []; all_dets = []
    for name, roi, ms in sources:
        recs = adapter.detect_and_segment_roi(image, roi, classes, thresholds, ms)
        dets = getattr(adapter.backend, "last_dets", [])
        for d in getattr(adapter.backend, "last_all_dets", []):
            d = dict(d); d["source"] = name; d["source_roi"] = roi; d["model_size_requested"] = ms
            all_dets.append(d)
        for i, r in enumerate(recs):
            r["source"] = name; r["source_roi"] = roi
            r["model_size_requested"] = ms
            r["matched_text"] = dets[i]["matched_text"] if i < len(dets) else ""
            r["mask_px"] = int(r["mask"].sum())
            r["mask_bbox"] = bbox(r["mask"])
            r["raw_index"] = len(raw)
            raw.append(r)
    dedup = dedup_with_trace(raw)
    kept_ids = {id(c) for c in dedup}
    passed_ids = set()
    rejected, passed = [], []
    for c in dedup:
        frac = float(c["mask"].sum()) / (H * W)
        if frac > float(parents[c["class_id"]]["area_cap"]):
            rejected.append({"class_id": int(c["class_id"]), "score": float(c["score"]),
                             "matched_text": c.get("matched_text", ""), "frac": round(frac, 6),
                             "cap": float(parents[c["class_id"]]["area_cap"]),
                             "source": c["source"], "mask_px": c["mask_px"],
                             "mask_bbox": c["mask_bbox"]})
        else:
            c["frac"] = frac; passed.append(c); passed_ids.add(id(c))
    best_prio = np.zeros((H, W), np.uint8); best_score = np.zeros((H, W), np.float32)
    parent_class = np.zeros((H, W), np.uint8)
    for c in passed:
        cid = c["class_id"]; prio = int(parents[cid]["priority"]); sc = float(c["score"])
        upd = c["mask"] & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
        c["won_px"] = int(upd.sum())
        parent_class[upd] = cid; best_prio[upd] = prio; best_score[upd] = sc
    grass = []
    for c in raw:
        if c["class_id"] != 9:
            continue
        grass.append({
            "source": c["source"], "score": round(float(c["score"]), 6),
            "matched_text": c.get("matched_text", ""),
            "box_model": [round(float(v), 2) for v in c["box_model"]],
            "box_2048": [round(float(v), 2) for v in c["box"]],
            "model_wh": c["model_wh"], "backend_input_wh": c["backend_input_wh"],
            "mask_px": c["mask_px"], "mask_bbox": c["mask_bbox"],
            "mask_frac": round(c["mask_px"] / (H * W), 6),
            "kept_in_dedup": id(c) in kept_ids,
            "passed_area_cap": id(c) in passed_ids,
            "won_px": c.get("won_px", 0),
        })
    # recompute arbitration flags for grass in passed
    for g in grass:
        pass
    roi = [1186, 493, 1956, 1203]
    roi_counts = counts_in(parent_class, roi)
    np.savez_compressed(os.path.join(OUT, f"parent_{tag}_map.npz"),
                        parent_class_map=parent_class)
    raw_rows = []
    for c in raw:
        raw_rows.append({"source": c["source"], "class_id": int(c["class_id"]),
                         "score": round(float(c["score"]), 6),
                         "matched_text": c.get("matched_text", ""),
                         "box_model": [round(float(v), 2) for v in c["box_model"]],
                         "box_2048": [round(float(v), 2) for v in c["box"]],
                         "model_wh": c["model_wh"], "backend_input_wh": c["backend_input_wh"],
                         "mask_px": c["mask_px"], "mask_bbox": c["mask_bbox"],
                         "mask_frac": round(c["mask_px"] / (H * W), 6),
                         "kept_in_dedup": id(c) in kept_ids,
                         "passed_area_cap": id(c) in passed_ids,
                         "won_px": c.get("won_px", 0)})
    data = {"tag": tag, "full_model_size": full_ms, "tile_model_size": tile_ms,
            "image_wh": [W, H], "raw_count": len(raw), "dedup_count": len(dedup),
            "passed_count": len(passed), "rejected": rejected,
            "grass_candidates": grass, "raw_candidates": raw_rows,
            "all_gdino_detections": all_dets,
            "roi_2048": roi, "roi_counts": roi_counts,
            "final_class_pixels": {str(k): int((parent_class == k).sum())
                                   for k in range(1, 21) if (parent_class == k).any()}}
    json.dump(data, open(os.path.join(OUT, f"parent_{tag}.json"), "w"),
              ensure_ascii=False, indent=2)
    print("PARENT_TRACE", tag, json.dumps({"full_ms": full_ms, "tile_ms": tile_ms,
          "raw": len(raw), "dedup": len(dedup), "passed": len(passed),
          "grass_raw": len(grass), "roi": roi_counts,
          "grass_final": int((parent_class == 9).sum())}, ensure_ascii=False), flush=True)
    return data


def trace_part(image8k, parent_maps, adapter, parts, gi, reg, parent_id, crop_roi8k,
               roi2048, tag):
    Hp, Wp = parent_maps["parent_class_map"].shape
    pm = parent_maps["parent_instance_map"] == parent_id
    pcid = int(np.bincount(parent_maps["parent_class_map"][pm]).argmax())
    classes = {cid: c["phrases"] for cid, c in parts.items()
               if int(c["parent_class_id"]) == pcid}
    thresholds = {cid: float(parts[cid]["threshold"]) for cid in classes}
    recs = adapter.detect_and_segment_roi(image8k, crop_roi8k, classes, thresholds, 1024)
    dets = getattr(adapter.backend, "last_dets", [])
    x0, y0, x1, y1 = crop_roi8k
    cands = []
    for i, r in enumerate(recs):
        m8 = r["mask"]
        crop_m = m8[y0:y1, x0:x1]
        m2048 = cv2.resize(m8.astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
        inside = m2048 & pm
        out_px = int((m2048 & (~pm)).sum())
        cb = bbox(crop_m)
        sides = {"x0": x0 > 0, "y0": y0 > 0, "x1": x1 < image8k.shape[1], "y1": y1 < image8k.shape[0]}
        touch = []
        if cb is not None:
            ct = 2
            if sides["x0"] and cb[0] <= ct: touch.append("x0")
            if sides["y0"] and cb[1] <= ct: touch.append("y0")
            if sides["x1"] and cb[2] >= (x1 - x0) - ct: touch.append("x1")
            if sides["y1"] and cb[3] >= (y1 - y0) - ct: touch.append("y1")
        cands.append({
            "class_id": int(r["class_id"]), "score": float(r["score"]),
            "matched_text": dets[i]["matched_text"] if i < len(dets) else "",
            "box_model": [round(float(v), 2) for v in r["box_model"]],
            "box_8k": [round(float(v), 2) for v in r["box"]],
            "model_wh": r["model_wh"], "backend_input_wh": r["backend_input_wh"],
            "model_box_frac": [round(float(r["box_model"][2] - r["box_model"][0]) / max(r["model_wh"][0], 1), 4),
                               round(float(r["box_model"][3] - r["box_model"][1]) / max(r["model_wh"][1], 1), 4)],
            "raw_mask_px_8k": int(m8.sum()),
            "raw_mask_bbox_crop": cb,
            "mask_crop_frac": round(float(crop_m.sum()) / max(crop_m.size, 1), 6),
            "inside_parent_px": int(inside.sum()),
            "outside_parent_px": out_px,
            "parent_coverage": round(float(inside.sum()) / max(int(pm.sum()), 1), 6),
            "inside_bbox_2048": bbox(inside),
            "boundary_sides": {s: bool(sides[s]) for s in touch},
            "touches_artificial": bool(touch),
        })
    # arbitration among the crop candidates
    best_prio = np.zeros((Hp, Wp), np.uint8); best_score = np.zeros((Hp, Wp), np.float32)
    part_class = np.zeros((Hp, Wp), np.uint8)
    for c, r in zip(cands, recs):
        cid = c["class_id"]; prio = int(parts[cid]["priority"]); sc = float(c["score"])
        m2048 = cv2.resize(r["mask"].astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
        sel = m2048 & pm
        upd = sel & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
        c["won_px"] = int(upd.sum())
        part_class[upd] = cid; best_prio[upd] = prio; best_score[upd] = sc
    roof_final = int((part_class == 5).sum())
    roof_cands = [c for c in cands if c["class_id"] == 5]
    roof_cands.sort(key=lambda c: -c["inside_parent_px"])
    # save 2048 masks for largest roof candidate and final part map
    if roof_cands:
        idx = next(i for i, c in enumerate(cands) if c is roof_cands[0])
        m2048 = cv2.resize(recs[idx]["mask"].astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
        np.savez_compressed(os.path.join(OUT, f"part_{tag}_masks.npz"),
                            raw2048=m2048, clipped2048=(m2048 & pm), part_class_map=part_class)
    rx0, ry0, rx1, ry1 = roi2048
    final_label = parent_maps["parent_class_map"].copy()
    final_label[part_class > 0] = part_class[part_class > 0]
    rbc = np.bincount(final_label[ry0:ry1, rx0:rx1].ravel(), minlength=21)
    roi_counts = {"BG": int(rbc[0]), **{render_layers.NAMES[i]: int(rbc[i]) for i in range(1, 21) if rbc[i] > 0}}
    data = {"tag": tag, "frame": gi, "region": reg, "parent_instance_id": parent_id,
            "parent_pixels": int(pm.sum()), "crop_roi8k": crop_roi8k,
            "roi_2048": roi2048, "candidates": cands,
            "roof_final_px": roof_final,
            "roof_final_coverage_of_parent": round(float(roof_final) / max(int(pm.sum()), 1), 6),
            "roi_label_counts": roi_counts,
            "roi_roof_part_px": int((part_class[ry0:ry1, rx0:rx1] == 5).sum()),
            "original_parent_pixels": int(pm.sum()),
            "original_parent_roof_px": int(((parent_maps.get("part_class_map") == 5) & pm).sum()) if "part_class_map" in parent_maps else None,
            }
    json.dump(data, open(os.path.join(OUT, f"part_{tag}.json"), "w"),
              ensure_ascii=False, indent=2)
    print("PART_TRACE", tag, json.dumps({"parent": parent_id, "cands": len(cands),
          "roof_final_px": roof_final, "roof_cov": data["roof_final_coverage_of_parent"],
          "matched": [(c["class_id"], c["matched_text"], c["score"],
                       c["inside_parent_px"], c["parent_coverage"],
                       c["model_box_frac"], c["touches_artificial"]) for c in cands]},
          ensure_ascii=False), flush=True)
    return data


def main():
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    cfg = load_config()
    v, classes, parents, parts = load_v4(VOCAB)
    import hashlib
    assert hashlib.sha256(open(VOCAB, "rb").read()).hexdigest() == VOCAB_SHA
    adapter = GroundingSam2Adapter(cfg, backend=TracingBackend(cfg))
    man = {r["global_index"]: r for r in csv.DictReader(
        open(os.path.join(S, "photo_split_manifest.csv"), encoding="utf-8"))}

    # g1673 L1 full-image resolution: 1024 baseline vs 2048 full-image only
    m = man["1673"]
    p = os.path.join(cfg["project"]["photo_root"], m["flight"], m["filename"])
    img2048, bgr = load_rgb(p, 2048)
    trace_parent(img2048, adapter, parents, "g1673_full1024", 1024, 1024)
    trace_parent(img2048, adapter, parents, "g1673_full2048", 2048, 1024)

    # g1734 / g2132 target parent-instance crops
    for gi, reg, pid in (("1734", "A", 2), ("2132", "B", 1)):
        m = man[gi]; p = os.path.join(cfg["project"]["photo_root"], m["flight"], m["filename"])
        bgr = cv2.imread(p); im8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        z = np.load(os.path.join(V, "seg", reg, f"seg_{gi}.npz"))
        pmaps = {"parent_class_map": z["parent_class_map"],
                 "parent_instance_map": z["parent_instance_map"],
                 "part_class_map": z["part_class_map"]}
        if gi == "1734":
            crop = [4904, 0, 8192, 5460]; roi = [1300, 0, 2048, 1365]
        else:
            crop = [0, 0, 2608, 5460]; roi = [0, 0, 593, 1365]
        trace_part(im8, pmaps, adapter, parts, gi, reg, pid, crop, roi, f"g{gi}_p{pid}")

    meta = {"frames": ["1673", "1734", "2132"], "traces": 4,
            "gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
            "elapsed_sec": round(time.time() - t0, 1), "vocab_sha256": VOCAB_SHA,
            "base_commit": os.popen("git -C %s rev-parse --short HEAD" % REPO).read().strip(),
            "note": "single-frame parent 1024/2048 and single-crop part replays only; no batch"}
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), ensure_ascii=False, indent=2)
    print("DIAG2_DONE", json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
