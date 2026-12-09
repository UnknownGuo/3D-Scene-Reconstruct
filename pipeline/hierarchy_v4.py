#!/usr/bin/env python3
"""Hierarchical v4 segmentation: parent layer + part layer, independent persistence.

Business code: no model-specific calls, no scene/frame/class special cases.
Adapter handles model I/O and coordinate transforms.
"""
import json
import os
from collections import defaultdict

import cv2
import numpy as np


def load_v4(path):
    v = json.load(open(path, encoding="utf-8"))
    classes = {c["class_id"]: c for c in v["classes"]}
    parents = {cid: c for cid, c in classes.items() if c["layer"] == "parent"}
    parts = {cid: c for cid, c in classes.items() if c["layer"] == "part"}
    return v, classes, parents, parts


def iou(a, b):
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-9)


def dedup_candidates(cands, iou_thr=0.65):
    out = []
    for cid in sorted({c["class_id"] for c in cands}):
        cc = sorted([c for c in cands if c["class_id"] == cid],
                    key=lambda x: -x["score"])
        kept = []
        for c in cc:
            if all(iou(c["box"], k["box"]) <= iou_thr for k in kept):
                kept.append(c)
        out.extend(kept)
    return out


def tile_rois(W, H, n=2, frac=0.60):
    starts = np.linspace(0.0, 1.0 - frac, n) if n > 1 else [0.0]
    out = []
    for y in starts:
        for x in starts:
            out.append([int(round(x * W)), int(round(y * H)),
                        int(round((x + frac) * W)), int(round((y + frac) * H))])
    return out


def recheck_original_tiles(image8k, adapter, parents, model_size=1024, budget=1):
    """Budgeted 8K GDINO recheck for small parent classes.

    Detection-only: boxes stay in 8K coords and are mapped to 2048 by the
    caller, then segmented once on the full 2048 image.
    """
    H, W = image8k.shape[:2]
    classes = {cid: c["phrases"] for cid, c in parents.items()
               if float(c.get("area_cap", 1.0)) <= 0.10}
    if not classes or budget <= 0:
        return []
    thresholds = {cid: float(parents[cid]["threshold"]) for cid in classes}
    tiles = tile_rois(W, H, 2, 0.50)
    recs = []
    for roi in tiles[-budget:]:
        for r in adapter.detect_roi(image8k, roi, classes, thresholds, model_size):
            r["source"] = "recheck8k"; r["source_roi8k"] = roi
            recs.append(r)
    return recs


def run_parent_layer(image, adapter, parents, cfg, model_size=1024,
                     image8k=None, recheck_budget=0):
    """L1 parent layer: GDINO on full+tiles, one full-image SAM2 pass.

    All GDINO boxes are mapped to the 2048 image, deduplicated there, then
    segmented with a single sam.set_image(image) call.  The 8K recheck is
    detection-only and is mapped into the same 2048 pool.
    """
    H, W = image.shape[:2]
    classes = {cid: c["phrases"] for cid, c in parents.items()}
    thresholds = {cid: float(c["threshold"]) for cid, c in parents.items()}
    sources = [("full", [0, 0, W, H])]
    sources += [("tile", r) for r in tile_rois(W, H, 2, 0.60)]
    candidates = []
    for name, roi in sources:
        recs = adapter.detect_roi(image, roi, classes, thresholds, model_size)
        for r in recs:
            r["source"] = name; r["source_roi"] = roi
        candidates.extend(recs)
    recheck_raw = 0
    if image8k is not None and recheck_budget > 0:
        rr = recheck_original_tiles(image8k, adapter, parents, model_size, recheck_budget)
        recheck_raw = len(rr)
        sx = float(W) / max(float(image8k.shape[1]), 1.0)
        sy = float(H) / max(float(image8k.shape[0]), 1.0)
        for r in rr:
            b = r["box"]
            r["box"] = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
            r["recheck"] = True
        candidates.extend(rr)
    deduped = dedup_candidates(candidates)
    masks = adapter.segment_boxes_full(image, [c["box"] for c in deduped])
    if len(masks) != len(deduped):
        raise RuntimeError(f"full-image SAM2 returned {len(masks)} masks for {len(deduped)} boxes")
    for c, mk in zip(deduped, masks):
        c["mask"] = mk
    recheck_after = int(sum(1 for c in deduped if c.get("recheck")))
    kept, rejected = [], []
    for c in deduped:
        cid = c["class_id"]; spec = parents[cid]
        frac = float(c["mask"].sum()) / (H * W)
        if frac > float(spec["area_cap"]):
            rejected.append({"class_id": cid, "score": c["score"], "frac": frac,
                             "cap": spec["area_cap"], "reason": "area_cap",
                             "source": c.get("source", "")})
            continue
        c["frac"] = frac
        kept.append(c)
    best_prio = np.zeros((H, W), np.uint8)
    best_score = np.zeros((H, W), np.float32)
    parent_class = np.zeros((H, W), np.uint8)
    parent_conf = np.zeros((H, W), np.float16)
    for c in kept:
        cid = c["class_id"]; prio = int(parents[cid]["priority"]); sc = float(c["score"])
        sel = c["mask"]
        upd = sel & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
        if not upd.any():
            continue
        parent_class[upd] = cid
        parent_conf[upd] = np.float16(sc)
        best_prio[upd] = prio
        best_score[upd] = sc
    min_inst = int(cfg.get("min_instance_px", 400))
    inst = np.zeros((H, W), np.uint32)
    instance_meta = []
    next_id = 1
    for cid in sorted(parents):
        m = (parent_class == cid)
        if not m.any():
            continue
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            pix = lab == k
            if not pix.any():
                continue
            iid = next_id; next_id += 1
            inst[pix] = iid
            ys, xs = np.where(pix)
            px = int(pix.sum())
            instance_meta.append({"instance_id": int(iid), "class_id": int(cid),
                                  "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                                  "pixels": px, "tiny": bool(px < min_inst)})
    recheck_won = int(sum(int((c["mask"] & (parent_class == c["class_id"])).sum())
                          for c in kept if c.get("recheck")))
    return {
        "parent_class_map": parent_class,
        "parent_instance_map": inst,
        "parent_conf_map": parent_conf,
        "candidates": kept,
        "rejected": rejected,
        "instance_meta": instance_meta,
        "raw_count": len(candidates),
        "deduped_count": len(deduped),
        "fullscreen_candidates": int(sum(1 for c in kept if c["frac"] > 0.90)),
        "recheck_raw": recheck_raw,
        "recheck_after_dedup": recheck_after,
        "recheck_won_pixels": recheck_won,
        "tiny_parent_instances": int(sum(1 for m in instance_meta if m["tiny"])),
        "min_instance_px": min_inst,
        "sources": [s[0] for s in sources],
    }


def _split_roi8k(roi, aspect_thr=2.5, overlap=0.20):
    x0, y0, x1, y1 = roi
    w, h = x1 - x0, y1 - y0
    if w / max(h, 1) > aspect_thr:
        ov = int(overlap * w); mid = (x0 + x1) // 2
        return [[x0, y0, min(x1, mid + ov), y1], [max(x0, mid - ov), y0, x1, y1]]
    if h / max(w, 1) > aspect_thr:
        ov = int(overlap * h); mid = (y0 + y1) // 2
        return [[x0, y0, x1, min(y1, mid + ov)], [x0, max(y0, mid - ov), x1, y1]]
    return [list(roi)]


def boundary_decision(mask_frac, touches, overlap_ratio, large_fraction=0.5, overlap_min=0.2):
    """Edge contact triggers review only. Drop only if large AND recheck overlap is low."""
    review = bool(touches)
    drop = bool(review and mask_frac >= large_fraction and overlap_ratio < overlap_min)
    return {"review": review, "drop": drop}


def expand_roi(roi, sides, W8, H8, fraction=0.5, max_factor=3.0):
    x0, y0, x1, y1 = [int(v) for v in roi]
    w, h = x1 - x0, y1 - y0
    nx0, ny0, nx1, ny1 = x0, y0, x1, y1
    if sides.get("x0"): nx0 = max(0, int(x0 - fraction * w))
    if sides.get("x1"): nx1 = min(W8, int(x1 + fraction * w))
    if sides.get("y0"): ny0 = max(0, int(y0 - fraction * h))
    if sides.get("y1"): ny1 = min(H8, int(y1 + fraction * h))
    # budget: don't exceed max_factor area
    if (nx1 - nx0) * (ny1 - ny0) > max_factor * w * h:
        # keep the side with the largest expansion; simplest safe fallback: original
        return [x0, y0, x1, y1]
    return [nx0, ny0, nx1, ny1]


def run_part_layer(image8k, parent_maps, adapter, parts, cfg, model_size=1024):
    """Parts are cropped from 8K around every parent class that declares parent_class_id."""
    H8, W8 = image8k.shape[:2]
    Hp, Wp = parent_maps["parent_class_map"].shape
    sx, sy = W8 / Wp, H8 / Hp
    parts_by_parent = defaultdict(list)
    for cid, c in parts.items():
        parts_by_parent[int(c["parent_class_id"])].append(cid)
    min_crop = int(cfg.get("min_crop_px", 400))
    aspect_thr = float(cfg.get("elongated_ratio", 2.5))
    cands, crops, outside = [], [], []
    crop_parent_instances = 0
    total_crops = 0
    skipped_tiny = 0
    elongated = 0
    inst_ids = sorted(set(int(v) for v in np.unique(parent_maps["parent_instance_map"]) if v))
    for iid in inst_ids:
        pm = parent_maps["parent_instance_map"] == iid
        if not pm.any():
            continue
        cls_vals = parent_maps["parent_class_map"][pm]
        if len(cls_vals) == 0:
            continue
        pcid = int(np.bincount(cls_vals).argmax())
        if pcid not in parts_by_parent:
            continue
        pxs = int(pm.sum())
        if pxs < min_crop:
            skipped_tiny += 1
            continue
        ys, xs = np.where(pm)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        mx = max(8, int(0.10 * (x1 - x0))); my = max(8, int(0.10 * (y1 - y0)))
        base = [max(0, int((x0 - mx) * sx)), max(0, int((y0 - my) * sy)),
                min(W8, int((x1 + mx) * sx)), min(H8, int((y1 + my) * sy))]
        segs = _split_roi8k(base, aspect_thr)
        if len(segs) > 1:
            elongated += 1
        crop_parent_instances += 1
        classes = {cid: parts[cid]["phrases"] for cid in parts_by_parent[pcid]}
        thresholds = {cid: float(parts[cid]["threshold"]) for cid in classes}
        for si, roi8 in enumerate(segs):
            recs = adapter.detect_and_segment_roi(image8k, roi8, classes, thresholds, model_size)
            total_crops += 1
            for r in recs:
                r["parent_instance_id"] = int(iid)
                r["parent_class_id"] = int(pcid)
                r["segment_index"] = si
                m8 = r["mask"]
                m = cv2.resize(m8.astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
                inside = m & pm
                out_px = int((m & (~pm)).sum())
                r["mask"] = inside
                r["outside_pixels"] = out_px
                r["crop_roi8k"] = roi8
                crop_m = m8[roi8[1]:roi8[3], roi8[0]:roi8[2]]
                r["mask_crop_frac"] = round(float(crop_m.sum()) / max(crop_m.size, 1), 6)
                sides = {"x0": roi8[0] > 0, "y0": roi8[1] > 0,
                         "x1": roi8[2] < W8, "y1": roi8[3] < H8}
                cb = bbox_pixels(crop_m) if 'bbox_pixels' in globals() else None
                if cb is None:
                    ys2, xs2 = np.where(crop_m)
                    cb = {"bbox": [int(xs2.min()), int(ys2.min()), int(xs2.max()) + 1, int(ys2.max()) + 1], "pixels": int(crop_m.sum())} if crop_m.any() else {"bbox": None, "pixels": 0}
                contact = 2
                touch = []
                if cb["bbox"] is not None:
                    bx0, by0, bx1, by1 = cb["bbox"]
                    if sides["x0"] and bx0 <= contact: touch.append("x0")
                    if sides["y0"] and by0 <= contact: touch.append("y0")
                    if sides["x1"] and bx1 >= (roi8[2] - roi8[0]) - contact: touch.append("x1")
                    if sides["y1"] and by1 >= (roi8[3] - roi8[1]) - contact: touch.append("y1")
                r["boundary_sides"] = {s: bool(sides[s]) for s in touch}
                r["touches_artificial"] = bool(touch)
                r["mask_crop_bbox"] = cb
                if out_px:
                    outside.append({"class_id": int(r["class_id"]),
                                    "parent_instance_id": int(iid), "outside_pixels": out_px})
                cands.append(r)
            crops.append({"parent_instance_id": int(iid), "parent_class_id": int(pcid),
                          "roi8k": roi8, "segment_index": si, "segments": len(segs),
                          "model_size": model_size,
                          "transform": recs[0]["transform"] if recs else None,
                          "backend_input_wh": recs[0].get("backend_input_wh") if recs else None,
                          "new_candidates": len(recs)})
    boundary_rechecks = []
    boundary_dropped = 0
    boundary_recheck_crops = 0
    br = cfg.get("boundary_recheck", {}) if isinstance(cfg, dict) else {}
    if br.get("enabled", False):
        max_rechecks = int(br.get("max_rechecks", 2))
        for c in cands:
            if not c.get("touches_artificial"):
                continue
            if max_rechecks <= 0:
                break
            pcid2 = int(c["parent_class_id"])
            cls2 = {cid: parts[cid]["phrases"] for cid in parts_by_parent[pcid2]}
            th2 = {cid: float(parts[cid]["threshold"]) for cid in cls2}
            roi2 = expand_roi(c["crop_roi8k"], c["boundary_sides"], W8, H8,
                              float(br.get("expand_fraction", 0.5)),
                              float(br.get("max_expand_factor", 3.0)))
            recs2 = adapter.detect_and_segment_roi(image8k, roi2, cls2, th2, model_size)
            boundary_recheck_crops += 1; max_rechecks -= 1
            recheck_items = []
            best_overlap = 0.0
            for r2 in recs2:
                m8r = r2["mask"]
                mr = cv2.resize(m8r.astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
                inside_r = mr & pm
                ov = int((inside_r & c["mask"]).sum())
                ratio = float(ov / max(int(c["mask"].sum()), 1))
                best_overlap = max(best_overlap, ratio)
                ys2, xs2 = np.where(inside_r)
                recheck_items.append({"class_id": int(r2["class_id"]),
                                      "class_label": parts[int(r2["class_id"])]["label"],
                                      "phrase": r2.get("phrase", ""), "score": float(r2["score"]),
                                      "pixels_inside_parent": int(inside_r.sum()),
                                      "overlap_with_original": ov,
                                      "overlap_ratio": round(ratio, 4),
                                      "bbox": [int(xs2.min()), int(ys2.min()), int(xs2.max()) + 1, int(ys2.max()) + 1] if inside_r.any() else None})
            dec = boundary_decision(c["mask_crop_frac"], True, best_overlap,
                                    float(br.get("large_fraction", 0.5)),
                                    float(br.get("overlap_min", 0.2)))
            c["boundary_recheck"] = {"old_roi8k": c["crop_roi8k"], "new_roi8k": roi2,
                                      "sides": c["boundary_sides"], "candidates": recheck_items,
                                      "best_overlap_ratio": round(best_overlap, 4),
                                      "decision": "drop" if dec["drop"] else "keep"}
            if dec["drop"]:
                c["mask"][:] = False
                c["dropped_boundary"] = True
                boundary_dropped += 1
            boundary_rechecks.append(c["boundary_recheck"])
            total_crops += 1
    # part arbitration
    best_prio = np.zeros((Hp, Wp), np.uint8)
    best_score = np.zeros((Hp, Wp), np.float32)
    part_class = np.zeros((Hp, Wp), np.uint8)
    part_conf = np.zeros((Hp, Wp), np.float16)
    part_parent = np.zeros((Hp, Wp), np.uint32)
    for c in cands:
        if c.get("dropped_boundary"):
            continue
        cid = c["class_id"]; prio = int(parts[cid]["priority"]); sc = float(c["score"])
        sel = c["mask"]
        upd = sel & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
        if not upd.any():
            continue
        part_class[upd] = cid
        part_conf[upd] = np.float16(sc)
        part_parent[upd] = int(c["parent_instance_id"])
        best_prio[upd] = prio
        best_score[upd] = sc
    part_mask = part_class > 0
    if part_mask.any():
        assert np.all(part_parent[part_mask] > 0), "part pixel without parent instance id"
        assert np.all(parent_maps["parent_instance_map"][part_mask] == part_parent[part_mask]),             "part pixel outside its parent instance"
    label_map = parent_maps["parent_class_map"].copy()
    label_conf = parent_maps["parent_conf_map"].copy()
    if part_mask.any():
        label_map[part_mask] = part_class[part_mask]
        label_conf[part_mask] = part_conf[part_mask]
    return {
        "part_class_map": part_class,
        "part_conf_map": part_conf,
        "part_parent_instance_map": part_parent,
        "label_map": label_map,
        "label_conf_map": label_conf,
        "candidates": cands,
        "crops": crops,
        "outside": outside,
        "crop_parent_instances": int(crop_parent_instances),
        "total_crops": int(total_crops),
        "skipped_tiny": int(skipped_tiny),
        "elongated_instances": int(elongated),
        "boundary_rechecks": boundary_rechecks,
        "boundary_dropped": int(boundary_dropped),
        "boundary_recheck_crops": int(boundary_recheck_crops),
    }


def frame_stats(parent_maps, part_maps, parents, parts, area_status="unknown"):
    H, W = parent_maps["parent_class_map"].shape
    n = H * W
    pclass = parent_maps["parent_class_map"]
    part = part_maps["part_class_map"]
    part_parent_ids = {int(c["parent_class_id"]) for c in parts.values()}
    part_parent_px = int(sum(int((pclass == pid).sum()) for pid in part_parent_ids))
    part_px = int((part > 0).sum())
    inst_meta = parent_maps.get("instance_meta", [])
    stats = {
        "pixels": int(n),
        "parent_BG_ratio": round(float((pclass == 0).mean()), 6),
        "part_ratio_full": round(float(part_px / n), 6),
        "part_ratio_of_parent": round(float(part_px / max(part_parent_px, 1)), 6),
        "unknown_pixels": int((pclass == 0).sum()),
        "part_parent_pixels": part_parent_px,
        "part_parent_instances": int(len([m for m in inst_meta if m["class_id"] in part_parent_ids])),
        "total_instances": int(len(inst_meta)),
        "tiny_parent_instances": int(sum(1 for m in inst_meta if m.get("tiny"))),
        "crop_parent_instances": int(part_maps.get("crop_parent_instances", 0)),
        "total_crops": int(part_maps.get("total_crops", 0)),
        "skipped_tiny": int(part_maps.get("skipped_tiny", 0)),
        "elongated_instances": int(part_maps.get("elongated_instances", 0)),
        "boundary_dropped": int(part_maps.get("boundary_dropped", 0)),
        "boundary_recheck_crops": int(part_maps.get("boundary_recheck_crops", 0)),
        "raw_parent_candidates": int(parent_maps.get("raw_count", 0)),
        "deduped_parent_candidates": int(parent_maps.get("deduped_count", 0)),
        "valid_parent_instances": int(len(inst_meta)),
        "recheck_raw": int(parent_maps.get("recheck_raw", 0)),
        "recheck_after_dedup": int(parent_maps.get("recheck_after_dedup", 0)),
        "recheck_won_pixels": int(parent_maps.get("recheck_won_pixels", 0)),
        "fullscreen_parent_candidates": int(parent_maps.get("fullscreen_candidates", 0)),
        "part_candidates": int(len(part_maps["candidates"])),
        "part_outside_pixels": int(sum(o["outside_pixels"] for o in part_maps["outside"])),
        "area_status": area_status,
        "area_prior_warnings": 0,
        "actual_rejects": int(len(parent_maps["rejected"])),
        "failure_reason": "depth_unavailable" if area_status == "unknown" else "none",
        "parent_class_pixels": {str(k): int((pclass == k).sum()) for k in parents if (pclass == k).any()},
        "part_class_pixels": {str(k): int((part == k).sum()) for k in parts if (part == k).any()},
    }
    return stats
