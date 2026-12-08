#!/usr/bin/env python3
"""Reproduce the flat v3.0 g1673 grass source with candidate-level tracing.

Uses the frozen flat code path (gate3_segment.py), flat vocab and gate3 config.
Writes only under pilot_v4/diag3/; no production file is modified.
"""
import json, os, sys, time
import cv2, numpy as np, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate3_segment as g3
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

S = "/home/guo/data3/mea_0910_data/丽水/3_场景重构/小区_city_v2/stage1_sem"
V = os.path.join(S, "pilot_v4")
OUT = os.path.join(V, "diag3")
os.makedirs(OUT, exist_ok=True)
ROI = [1186, 493, 1956, 1203]
FLAT = os.path.join(S, "pilot_30", "seg")


def iou(a, b):
    return g3.iou(a, b)


def detect_boxes_trace(rgb, proc, gd, autocast, source, call_meta):
    H, W = rgb.shape[:2]
    pil = Image.fromarray(rgb)
    boxes, labs, scs, recs = [], [], [], []
    for ci in range(0, len(g3.cls_list), g3.CHUNK):
        chunk = g3.cls_list[ci:ci + g3.CHUNK]
        prompts = [g3.PROMPTS[c] + " ." for c in chunk]
        inputs = proc(images=[pil] * len(chunk), text=prompts, return_tensors="pt",
                      padding=True, truncation=True).to("cuda")
        if autocast:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                out = gd(**inputs)
        else:
            with torch.no_grad():
                out = gd(**inputs)
        res_list = proc.post_process_grounded_object_detection(
            out, input_ids=inputs.input_ids,
            threshold=min(g3.THRESH[c] for c in chunk),
            text_threshold=g3.TXT_TH,
            target_sizes=[(H, W)] * len(chunk))
        for c, res in zip(chunk, res_list):
            th = g3.THRESH[c]
            labels = res.get("text_labels")
            if labels is None:
                labels = res.get("labels")
            if labels is None:
                labels = [""] * len(res["boxes"])
            for b, sc, tl in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
                if sc >= th:
                    rec = {"class_label": c, "class_id": int(g3.CID[c]),
                           "score": float(sc), "matched_text": str(tl),
                           "box_input": [float(v) for v in b],
                           "source": source, "backend_input_wh": [int(inputs["pixel_values"].shape[-2]),
                                                                  int(inputs["pixel_values"].shape[-1])],
                           **call_meta}
                    boxes.append([float(v) for v in b]); labs.append(int(g3.CID[c])); scs.append(float(sc))
                    recs.append(rec)
    return boxes, labs, scs, recs


def detect_frame_trace(rgb, proc, gd, autocast):
    H, W = rgb.shape[:2]
    raw = []
    if g3.FULL_IMAGE:
        b, l, s, recs = detect_boxes_trace(rgb, proc, gd, autocast, "full", {"tile_rect": [0, 0, W, H]})
        for bb, rr in zip(b, recs):
            rr["box_2048"] = list(bb)
        raw += recs
    if g3.N_TILES > 1:
        for rect in g3.tile_rects(W, H, g3.N_TILES, g3.TILE_FRAC):
            x0, y0, x1, y1 = rect
            crop = rgb[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            sc = min(1.0, g3.TILE_SIZE / max(ch, cw))
            if sc < 1.0:
                crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
            b, l, s, recs = detect_boxes_trace(crop, proc, gd, autocast, "tile",
                                               {"tile_rect": rect, "tile_scale": sc})
            for bb, rr in zip(b, recs):
                rr["box_2048"] = g3.map_box(bb, rect, crop.shape[1], crop.shape[0])
            raw += recs
    # dedup exactly like g3.dedup_boxes, with trace
    kept = []
    for cid in sorted(set(r["class_id"] for r in raw)):
        idx = [i for i, r in enumerate(raw) if r["class_id"] == cid]
        idx.sort(key=lambda i: -raw[i]["score"])
        k = []
        for i in idx:
            mx = 0.0
            for j in k:
                mx = max(mx, iou(raw[i]["box_2048"], raw[j]["box_2048"]))
            raw[i]["dedup_max_iou"] = round(float(mx), 6)
            if mx <= 0.65:
                k.append(i); kept.append(i)
            else:
                raw[i]["dedup_keep"] = False
    for i in kept:
        raw[i]["dedup_keep"] = True
    kept.sort(key=lambda i: -raw[i]["score"])
    # per-class/max boxes limit exactly like g3.detect_frame
    from collections import Counter
    cnt = Counter(); final = []
    for i in kept:
        c = raw[i]["class_label"]
        if cnt[c] >= g3.MAX_PER_CLASS:
            raw[i]["limit_keep"] = False
            continue
        final.append(i); cnt[c] += 1
        raw[i]["limit_keep"] = True
        if len(final) >= g3.MAX_BOXES:
            break
    for i in range(len(raw)):
        raw[i].setdefault("dedup_keep", False); raw[i].setdefault("limit_keep", False)
    boxes = [raw[i]["box_2048"] for i in final]
    labs = [raw[i]["class_id"] for i in final]
    scs = [raw[i]["score"] for i in final]
    return boxes, labs, scs, raw, final


def main():
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    autocast = g3.DTYPE == "fp16"
    sam = SAM2ImagePredictor(build_sam2(g3.PROJECT["sam2_cfg"], g3.PROJECT["sam2_ckpt"], device="cuda"))
    m = [r for r in __import__("csv").DictReader(open(f"{S}/photo_split_manifest.csv", encoding="utf-8"))
         if r["global_index"] == "1673"][0]
    p = os.path.join(g3.PHOTO_ROOT, m["flight"], m["filename"])
    img0 = cv2.imread(p)
    h0, w0 = img0.shape[:2]
    s = min(1.0, float(g3.IMG_SIZE) / max(h0, w0))
    img = img0 if s >= 1.0 else cv2.resize(img0, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    boxes, labs, scs, raw, final = detect_frame_trace(rgb, proc, gd, autocast)
    # SAM2, same flat path
    sam.set_image(rgb)
    m_list, areas = [], []
    for b in boxes:
        mk, _, _ = sam.predict(box=np.array(b, dtype=np.float32), multimask_output=False)
        mm = mk[0] > 0; m_list.append(mm); areas.append(int(mm.sum()))
    if g3.FINE_CROP:
        m_list, areas = g3.refine_fine_masks(img0, s, boxes, labs, m_list, areas, sam, print, "A", 1673)
    HW = float(H * W)
    # stage: area cap
    cap_ok = []
    for i, cid in enumerate(labs):
        cls = g3.CLASSES[cid - 1]
        frac = areas[i] / HW
        ok = frac <= g3.AREA_CAP[cls]
        cap_ok.append(ok)
        raw[final[i]]["mask_px"] = int(areas[i]); raw[final[i]]["mask_frac"] = round(float(frac), 6)
        raw[final[i]]["area_cap_ok"] = bool(ok)
        raw[final[i]]["roi_mask_px"] = int(m_list[i][ROI[1]:ROI[3], ROI[0]:ROI[2]].sum())
    # building union / roof guard
    building_ids = {g3.CID["building_facade_concrete"], g3.CID["building_facade_glass"]}
    building_union = np.zeros((H, W), bool)
    for i, cid in enumerate(labs):
        if cid in building_ids and cap_ok[i]:
            building_union |= m_list[i]
    b_area = int(building_union.sum())
    keep = []
    for i, cid in enumerate(labs):
        cls = g3.CLASSES[cid - 1]
        raw[final[i]]["roof_guard_ok"] = True
        if not cap_ok[i]:
            continue
        if cls == "rooftop_structures":
            overlap = int((m_list[i] & building_union).sum())
            if b_area == 0 or overlap / max(areas[i], 1) < 0.5 or areas[i] > 0.35 * b_area:
                raw[final[i]]["roof_guard_ok"] = False
                continue
        keep.append(i)
    # arbitration
    best_prio = np.zeros((H, W), np.uint8); best_score = np.zeros((H, W), np.float32)
    label_map = np.zeros((H, W), np.uint8)
    conf_map = np.zeros((H, W), np.float16)
    for i in keep:
        cid = labs[i]; cls = g3.CLASSES[cid - 1]
        prio = g3.PRIORITY[cls]; sc = float(scs[i])
        upd = m_list[i] & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
        raw[final[i]]["won_px"] = int(upd.sum())
        raw[final[i]]["roi_won_px"] = int(upd[ROI[1]:ROI[3], ROI[0]:ROI[2]].sum())
        label_map[upd] = cid; conf_map[upd] = np.float16(sc)
        best_prio[upd] = prio; best_score[upd] = sc
    # green candidates at every stage
    grass = [r for r in raw if r["class_id"] == g3.CID["grass_lawn"]]
    # ROI counts
    bc = np.bincount(label_map[ROI[1]:ROI[3], ROI[0]:ROI[2]].ravel(), minlength=len(g3.CLASSES) + 1)
    roi_counts = {"BG": int(bc[0]), **{g3.CLASSES[i - 1]: int(bc[i]) for i in range(1, len(g3.CLASSES) + 1) if bc[i] > 0}}
    # compare to frozen flat saved at 1024
    flat1024 = np.load(f"{FLAT}/A/seg_1673.npz")["label_map"]
    ours1024 = cv2.resize(label_map, (flat1024.shape[1], flat1024.shape[0]), interpolation=cv2.INTER_NEAREST)
    agree = float((ours1024 == flat1024).mean())
    roi_grass_ours = int((label_map[ROI[1]:ROI[3], ROI[0]:ROI[2]] == g3.CID["grass_lawn"]).sum())
    roi_grass_saved = int((flat1024[int(ROI[1]/2):int(ROI[3]/2), int(ROI[0]/2):int(ROI[2]/2)] == g3.CID["grass_lawn"]).sum())
    np.savez_compressed(f"{OUT}/flat_g1673_label2048.npz", label_map=label_map, conf_map=conf_map)
    data = {"frame": "1673", "flat_path": "gate3_segment.py",
            "img_size": g3.IMG_SIZE, "tiles": g3.N_TILES, "tile_frac": g3.TILE_FRAC,
            "tile_size": g3.TILE_SIZE, "fine_crop": bool(g3.FINE_CROP),
            "fine_classes": sorted(g3.FINE_CLASSES), "roi_2048": ROI,
            "roi_counts": roi_counts, "roi_grass_ours_2048": roi_grass_ours,
            "roi_grass_saved_1024x4": roi_grass_saved, "flat_class_pixels": {str(k): int((label_map == k).sum())
              for k in range(1, len(g3.CLASSES) + 1) if (label_map == k).any()},
            "agreement_with_saved_flat_1024": round(agree, 6),
            "grass_candidates": grass, "all_raw_candidates": raw,
            "gpu_peak_mib": None, "elapsed_sec": None,
            "note": "flat v3.0 path replayed at original 2048 input; saved flat map is 1024, compare at 1024"}
    data["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
    data["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(data, open(f"{OUT}/flat_g1673_trace.json", "w"), ensure_ascii=False, indent=2)
    print("FLAT_TRACE", json.dumps({"roi": roi_counts, "grass": roi_grass_ours,
          "saved_roi_grass": roi_grass_saved, "agree": round(agree, 6),
          "grass_raw": len(grass), "gpu": data["gpu_peak_mib"], "sec": data["elapsed_sec"]},
          ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
