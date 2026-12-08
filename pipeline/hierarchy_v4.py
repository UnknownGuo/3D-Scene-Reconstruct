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


def run_parent_layer(image, adapter, parents, cfg, model_size=1024):
    """image: 2048 RGB; returns parent maps + candidates + stats."""
    H, W = image.shape[:2]
    classes = {cid: c["phrases"] for cid, c in parents.items()}
    thresholds = {cid: float(c["threshold"]) for cid, c in parents.items()}
    sources = [("full", [0, 0, W, H])]
    sources += [("tile", r) for r in tile_rois(W, H, 2, 0.60)]
    candidates = []
    for name, roi in sources:
        recs = adapter.detect_and_segment_roi(image, roi, classes, thresholds, model_size)
        for r in recs:
            r["source"] = name; r["source_roi"] = roi
        candidates.extend(recs)
    deduped = dedup_candidates(candidates)
    # area cap filter (geometric image fraction, not physical area prior)
    kept, rejected = [], []
    for c in deduped:
        cid = c["class_id"]; spec = parents[cid]
        frac = float(c["mask"].sum()) / (H * W)
        if frac > float(spec["area_cap"]):
            rejected.append({"class_id": cid, "score": c["score"], "frac": frac,
                             "cap": spec["area_cap"], "reason": "area_cap"})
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
    # parent instances: connected components per parent class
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
            instance_meta.append({"instance_id": int(iid), "class_id": int(cid),
                                  "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                                  "pixels": int(pix.sum())})
    return {
        "parent_class_map": parent_class,
        "parent_instance_map": inst,
        "parent_conf_map": parent_conf,
        "candidates": kept,
        "rejected": rejected,
        "instance_meta": instance_meta,
        "deduped_count": len(deduped),
        "raw_count": len(candidates),
        "fullscreen_candidates": int(sum(1 for c in kept if c["frac"] > 0.90)),
        "sources": [s[0] for s in sources],
    }


def run_part_layer(image8k, parent_maps, adapter, parts, cfg, building_cid=1, model_size=1024):
    """Parts are cropped from the 8192 original around building parent instances."""
    H8, W8 = image8k.shape[:2]
    Hp, Wp = parent_maps["parent_class_map"].shape
    sx, sy = W8 / Wp, H8 / Hp
    classes = {cid: c["phrases"] for cid, c in parts.items()}
    thresholds = {cid: float(c["threshold"]) for cid, c in parts.items()}
    cands, crops, outside = [], [], []
    inst_ids = sorted(set(int(v) for v in np.unique(parent_maps["parent_instance_map"]) if v))
    for iid in inst_ids:
        # only building parent instances have children in this vocab
        pm = parent_maps["parent_instance_map"] == iid
        if not pm.any():
            continue
        # class of this instance
        cls_vals = parent_maps["parent_class_map"][pm]
        if len(cls_vals) == 0 or int(np.bincount(cls_vals).argmax()) != building_cid:
            continue
        ys, xs = np.where(pm)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        # expand 10% in 2048 coords, convert to 8K
        mx = max(8, int(0.10 * (x1 - x0))); my = max(8, int(0.10 * (y1 - y0)))
        rx0 = max(0, int((x0 - mx) * sx)); ry0 = max(0, int((y0 - my) * sy))
        rx1 = min(W8, int((x1 + mx) * sx)); ry1 = min(H8, int((y1 + my) * sy))
        roi8 = [rx0, ry0, rx1, ry1]
        recs = adapter.detect_and_segment_roi(image8k, roi8, classes, thresholds, model_size)
        for r in recs:
            r["parent_instance_id"] = int(iid)
            r["parent_class_id"] = int(building_cid)
            # map 8K mask back to 2048 parent map size
            m8 = r["mask"]
            m = cv2.resize(m8.astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
            inside = m & pm
            out_px = int((m & (~pm)).sum())
            r["mask"] = inside
            r["outside_pixels"] = out_px
            if out_px:
                outside.append({"class_id": int(r["class_id"]),
                                "parent_instance_id": int(iid), "outside_pixels": out_px})
            r["crop_roi8k"] = roi8
            cands.append(r)
        crops.append({"parent_instance_id": int(iid), "roi8k": roi8,
                      "model_size": model_size, "transform": recs[0]["transform"] if recs else None,
                      "backend_input_wh": recs[0].get("backend_input_wh") if recs else None,
                      "new_candidates": len(recs)})
    # part arbitration
    best_prio = np.zeros((Hp, Wp), np.uint8)
    best_score = np.zeros((Hp, Wp), np.float32)
    part_class = np.zeros((Hp, Wp), np.uint8)
    part_conf = np.zeros((Hp, Wp), np.float16)
    part_parent = np.zeros((Hp, Wp), np.uint32)
    for c in cands:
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
    # hard contract: every non-BG part pixel has a parent instance id and lies inside it
    part_mask = part_class > 0
    if part_mask.any():
        assert np.all(part_parent[part_mask] > 0), "part pixel without parent instance id"
        assert np.all(parent_maps["parent_instance_map"][part_mask] == part_parent[part_mask]), \
            "part pixel outside its parent instance"
    # label_map derivative: parts override parents inside parent instance; conf source = winning layer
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
    }


def recheck_original_tiles(image8k, adapter, parents, model_size=1024, budget=1):
    """Budgeted 8K tile recheck for small parent classes; returns new candidates (not merged)."""
    H, W = image8k.shape[:2]
    classes = {cid: c["phrases"] for cid, c in parents.items()
               if float(c.get("area_cap", 1.0)) <= 0.10}
    if not classes or budget <= 0:
        return []
    thresholds = {cid: float(parents[cid]["threshold"]) for cid in classes}
    tiles = tile_rois(W, H, 2, 0.50)
    recs = []
    for roi in tiles[-budget:]:
        for r in adapter.detect_and_segment_roi(image8k, roi, classes, thresholds, model_size):
            r["source"] = "recheck8k"; r["source_roi8k"] = roi
            recs.append(r)
    return recs


def frame_stats(parent_maps, part_maps, parents, parts, area_status="unknown"):
    H, W = parent_maps["parent_class_map"].shape
    n = H * W
    pclass = parent_maps["parent_class_map"]
    part = part_maps["part_class_map"]
    building_px = int((pclass == 1).sum())
    part_px = int((part > 0).sum())
    stats = {
        "pixels": int(n),
        "parent_BG_ratio": round(float((pclass == 0).mean()), 6),
        "part_ratio_full": round(float(part_px / n), 6),
        "part_ratio_of_parent": round(float(part_px / max(building_px, 1)), 6),
        "unknown_pixels": int((pclass == 0).sum()),
        "building_parent_pixels": building_px,
        "building_instances": int(len([m for m in parent_maps["instance_meta"] if m["class_id"] == 1])),
        "total_instances": int(len(parent_maps["instance_meta"])),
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
