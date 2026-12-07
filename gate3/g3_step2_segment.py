#!/usr/bin/env python3
"""Gate3 Step2 v2 — Grounded-SAM-2 全量分割（labwire 3060）。

相对 v1 的修复（对应 Gate0-3 复核报告 G3-1/G3-2）：
  1. prompt/threshold/area_cap/priority 全部从 `01_scene_vocab.json` 读取，
     不再依赖代码里的覆盖表；缺字段时回退到内置默认值并打印 warning。
  2. 面积上限按类分开：地面 85% / 建筑 50% / 玻璃 35% / 屋顶设备 6% /
     小目标 10% / 汽车 3%；道路不再因为“太大”被整块删除。
  3. 像素归属改为“类别优先级 + 分数”仲裁，不再是“后画覆盖先画”。
     置信度跟随最终标签，不再用 np.maximum 继承旧分数。
  4. 屋顶设备额外门控：必须落在建筑掩码内，且面积不超过建筑掩码的 35%，
     防止 `"rooftop structures"` 整栋楼掩码再次吞掉立面。
  5. 叠图只使用最终 `label_map`（1024）和固定类别调色板；框坐标按同一缩放；
     图上打印 BG 与 Top-5 类别占比。另存 box-only 叠图。
  6. `seg_summary.json` 按区域保存，不再被 B 区覆盖；新增逐类 box/mask/pixel 统计。
  7. 可选 2×2 重叠切片检测（SEG_TILES=2）和细构件 8K 裁剪重分割
     （SEG_FINE_CROP=1），默认关闭，便于先跑稳定基线。

输入：GATE/gate3/{A,B}_02_frames_selected.csv、GATE/gate2/01_scene_vocab.json
输出：SEG_OUT/{A,B}/seg_{gi}.npz / seg_{gi}_overlay.jpg
     SEG_OUT/seg_summary.json / SEG_OUT/run_meta.json
约定：GDINO post_process 必须传 target_sizes；SAM2 用 set_image 一次 + 逐框 predict。
"""
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import cv2
from PIL import Image

os.environ.setdefault("HF_HOME", "/opt/twin/models/hf")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

GATE = os.environ.get("GATE_DIR", "/mnt/d/guomingqi/3D-Scene-Construct")
PHOTO_ROOT = os.environ.get("PHOTO_ROOT", "/home/twin/data/photos")
OUT = os.environ.get("SEG_OUT", "/home/twin/gate3_seg")
VOCAB_PATH = os.environ.get("VOCAB_PATH", f"{GATE}/gate2/01_scene_vocab.json")
VOCAB = json.load(open(VOCAB_PATH))
CLASSES = [c["label"] for c in VOCAB["classes"]]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}
cls_list = list(CID.keys())

# 缺字段时的保守回退；正常应从 JSON 读取（v2.2 已写入）。
DEFAULT_PROMPT = {
    "building_facade_concrete": "building",
    "building_facade_glass": "glass curtain wall",
    "balcony_railing_metal": "balcony railing",
    "asphalt_road": "road",
    "rooftop_structures": "roof equipment . rooftop air conditioner . solar panel . water tank . rooftop structure",
    "sidewalk_pavement": "sidewalk",
    "tree_canopy": "tree",
    "shrub_hedge": "bush",
    "grass_lawn": "grass",
    "farmland_plot": "farmland",
    "bare_soil_land": "bare ground",
    "water_pond": "pond . water surface",
    "car": "car",
    "street_lamp": "street lamp . street light",
    "traffic_utility_pole": "utility pole . traffic pole",
    "brick_compound_wall": "brick wall . compound wall",
    "metal_fence_railing": "metal fence",
    "construction_site_fence": "blue construction fence",
    "pedestrian_bridge": "pedestrian overpass . footbridge",
    "sports_court": "sports court",
}
DEFAULT_TH = {
    "building_facade_concrete": 0.50, "building_facade_glass": 0.60,
    "balcony_railing_metal": 0.45, "asphalt_road": 0.40,
    "rooftop_structures": 0.38, "sidewalk_pavement": 0.40,
    "tree_canopy": 0.34, "shrub_hedge": 0.40, "grass_lawn": 0.35,
    "farmland_plot": 0.50, "bare_soil_land": 0.50, "water_pond": 0.55,
    "car": 0.34, "street_lamp": 0.34, "traffic_utility_pole": 0.34,
    "brick_compound_wall": 0.50, "metal_fence_railing": 0.45,
    "construction_site_fence": 0.34, "pedestrian_bridge": 0.50,
    "sports_court": 0.55,
}
DEFAULT_CAP = {
    "building_facade_concrete": 0.75, "building_facade_glass": 0.35,
    "balcony_railing_metal": 0.05, "asphalt_road": 0.85,
    "rooftop_structures": 0.06, "sidewalk_pavement": 0.85,
    "tree_canopy": 0.25, "shrub_hedge": 0.50, "grass_lawn": 0.85,
    "farmland_plot": 0.30, "bare_soil_land": 0.30, "water_pond": 0.10,
    "car": 0.03, "street_lamp": 0.10, "traffic_utility_pole": 0.10,
    "brick_compound_wall": 0.15, "metal_fence_railing": 0.05,
    "construction_site_fence": 0.10, "pedestrian_bridge": 0.10,
    "sports_court": 0.10,
}
DEFAULT_PRIO = {
    "asphalt_road": 12, "sidewalk_pavement": 11, "grass_lawn": 10,
    "farmland_plot": 8, "bare_soil_land": 8, "sports_court": 5,
    "water_pond": 20, "building_facade_concrete": 31, "building_facade_glass": 30,
    "brick_compound_wall": 25, "rooftop_structures": 40,
    "tree_canopy": 45, "shrub_hedge": 44, "pedestrian_bridge": 45,
    "car": 55, "metal_fence_railing": 55, "construction_site_fence": 55,
    "balcony_railing_metal": 60, "street_lamp": 60, "traffic_utility_pole": 60,
}

PROMPTS, THRESH, AREA_CAP, PRIORITY = {}, {}, {}, {}
for c in VOCAB["classes"]:
    lab = c["label"]
    if not c.get("prompt"):
        print(f"[warn] {lab} missing prompt, fallback", flush=True)
    PROMPTS[lab] = c.get("prompt") or DEFAULT_PROMPT[lab]
    THRESH[lab] = float(c.get("threshold", DEFAULT_TH.get(lab, 0.34)))
    AREA_CAP[lab] = float(c.get("area_cap", DEFAULT_CAP.get(lab, 0.10)))
    PRIORITY[lab] = int(c.get("priority", DEFAULT_PRIO.get(lab, 40)))

TXT_TH = float(os.environ.get("SEG_TXT_TH", 0.25))
CHUNK = int(os.environ.get("SEG_CHUNK", 3))
IMG_SIZE = int(os.environ.get("SEG_IMG_SIZE", 2048))
N_TILES = int(os.environ.get("SEG_TILES", 1))
TILE_FRAC = float(os.environ.get("SEG_TILE_FRAC", 0.60))
TILE_SIZE = int(os.environ.get("SEG_TILE_SIZE", 1024))
FINE_CROP = int(os.environ.get("SEG_FINE_CROP", 0))
FINE_CLASSES = {"balcony_railing_metal", "street_lamp", "traffic_utility_pole",
                "metal_fence_railing", "construction_site_fence"}
MAX_PER_CLASS = int(os.environ.get("SEG_MAX_PER_CLASS", 30))
MAX_BOXES = int(os.environ.get("SEG_MAX_BOXES", 120))
RESUME = int(os.environ.get("SEG_RESUME", 0))
LIMIT = int(os.environ.get("SEG_LIMIT", 0))
REGIONS = os.environ.get("SEG_REGIONS", "A,B").split(",")

PALETTE = np.array([
    [0, 0, 0], [180, 180, 185], [120, 190, 235], [235, 180, 120],
    [110, 110, 115], [70, 70, 74], [200, 200, 205], [160, 150, 140],
    [60, 140, 60], [80, 170, 80], [110, 200, 110], [150, 130, 90],
    [130, 110, 80], [60, 110, 200], [220, 60, 60], [250, 210, 60],
    [240, 150, 40], [180, 120, 90], [140, 230, 140], [230, 120, 190],
    [120, 220, 220], [190, 190, 60],
], np.uint8)
assert len(PALETTE) >= len(CLASSES) + 1, "palette too short"


def iou(a, b):
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-9)


def detect_boxes(rgb, proc, gd, autocast):
    """在给定 RGB 图上跑 GDINO，返回 boxes/labs/scores（该图坐标系）。"""
    H, W = rgb.shape[:2]
    pil = Image.fromarray(rgb)
    boxes, labs, scs = [], [], []
    for ci in range(0, len(cls_list), CHUNK):
        chunk = cls_list[ci:ci + CHUNK]
        prompts = [PROMPTS[c] + " ." for c in chunk]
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
            threshold=min(THRESH[c] for c in chunk),
            text_threshold=TXT_TH,
            target_sizes=[(H, W)] * len(chunk))
        for c, res in zip(chunk, res_list):
            th = THRESH[c]
            for b, sc in zip(res["boxes"].tolist(), res["scores"].tolist()):
                if sc >= th:
                    boxes.append([float(v) for v in b])
                    labs.append(CID[c])
                    scs.append(float(sc))
    return boxes, labs, scs


def dedup_boxes(boxes, labs, scs, thr=0.65):
    """同类别按分数降序去重（全图检测 + 切片检测会产生大量重复框）。"""
    keep = []
    for cid in sorted(set(labs)):
        idx = [i for i, l in enumerate(labs) if l == cid]
        idx.sort(key=lambda i: -scs[i])
        kept = []
        for i in idx:
            if all(iou(boxes[i], boxes[j]) <= thr for j in kept):
                kept.append(i)
        keep.extend(kept)
    keep.sort(key=lambda i: -scs[i])
    return [boxes[i] for i in keep], [labs[i] for i in keep], [scs[i] for i in keep]


def tile_rects(W, H, n, frac):
    starts = np.linspace(0.0, 1.0 - frac, n) if n > 1 else [0.0]
    out = []
    for y in starts:
        for x in starts:
            out.append((int(round(x * W)), int(round(y * H)),
                        int(round((x + frac) * W)), int(round((y + frac) * H))))
    return out


def map_box(b, rect, tw, th):
    x0, y0, x1, y1 = rect
    sx = (x1 - x0) / max(tw, 1); sy = (y1 - y0) / max(th, 1)
    return [x0 + b[0] * sx, y0 + b[1] * sy, x0 + b[2] * sx, y0 + b[3] * sy]


def detect_frame(rgb, proc, gd, autocast):
    boxes, labs, scs = [], [], []
    if int(os.environ.get("SEG_FULL", 1)):
        b, l, s = detect_boxes(rgb, proc, gd, autocast)
        boxes += b; labs += l; scs += s
    if N_TILES > 1:
        H, W = rgb.shape[:2]
        for rect in tile_rects(W, H, N_TILES, TILE_FRAC):
            x0, y0, x1, y1 = rect
            crop = rgb[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            sc = min(1.0, TILE_SIZE / max(ch, cw))
            if sc < 1.0:
                crop = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
            b, l, s = detect_boxes(crop, proc, gd, autocast)
            th, tw = crop.shape[:2]
            for bb in b:
                boxes.append(map_box(bb, rect, tw, th))
            labs += l; scs += s
    boxes, labs, scs = dedup_boxes(boxes, labs, scs)
    # 控制每帧框数，避免 SAM2 掩码矩阵爆内存
    order = sorted(range(len(scs)), key=lambda i: -scs[i])
    cnt = Counter(); keep = []
    for i in order:
        c = CLASSES[labs[i] - 1]
        if cnt[c] >= MAX_PER_CLASS:
            continue
        keep.append(i); cnt[c] += 1
        if len(keep) >= MAX_BOXES:
            break
    return [boxes[i] for i in keep], [labs[i] for i in keep], [scs[i] for i in keep]


def refine_fine_masks(img0, s, boxes, labs, m_list, areas, sam, log, tag, gi):
    """对细构件从 8K 原图裁剪重跑 SAM2（可选；补丁2）。"""
    if not FINE_CROP or img0 is None:
        return m_list, areas
    oh, ow = img0.shape[:2]
    for i, (b, cid) in enumerate(zip(boxes, labs)):
        if CLASSES[cid - 1] not in FINE_CLASSES:
            continue
        b0 = np.array(b, dtype=np.float64) / max(s, 1e-6)
        bw = b0[2] - b0[0]; bh = b0[3] - b0[1]
        mx = max(32.0, 0.35 * bw); my = max(32.0, 0.35 * bh)
        x0 = int(max(0, np.floor(b0[0] - mx))); y0 = int(max(0, np.floor(b0[1] - my)))
        x1 = int(min(ow, np.ceil(b0[2] + mx))); y1 = int(min(oh, np.ceil(b0[3] + my)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = img0[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        sc = min(1.0, 1024.0 / max(ch, cw))
        if sc < 1.0:
            crop_s = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
        else:
            crop_s = crop
        sam.set_image(cv2.cvtColor(crop_s, cv2.COLOR_BGR2RGB))
        bc = (b0 - np.array([x0, y0, x0, y0])) * sc
        mk, _, _ = sam.predict(box=np.array(bc, dtype=np.float32), multimask_output=False)
        ms = mk[0] > 0
        m_crop = cv2.resize(ms.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        # 映射回 2048 全图
        gx0 = int(round(x0 * s)); gy0 = int(round(y0 * s))
        gx1 = int(round(x1 * s)); gy1 = int(round(y1 * s))
        gx1 = min(gx1, m_list[i].shape[1]); gy1 = min(gy1, m_list[i].shape[0])
        if gx1 <= gx0 or gy1 <= gy0:
            continue
        mm = cv2.resize(m_crop.astype(np.uint8), (gx1 - gx0, gy1 - gy0),
                        interpolation=cv2.INTER_NEAREST) > 0
        full = m_list[i].copy()
        full[gy0:gy1, gx0:gx1] = mm
        m_list[i] = full
        areas[i] = int(full.sum())
    return m_list, areas


def main():
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    for tag in REGIONS:
        os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    DTYPE = os.environ.get("SEG_DTYPE", "fp32")
    AUTOCAST = DTYPE == "fp16"
    sam = SAM2ImagePredictor(build_sam2(
        os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        os.environ.get("SAM2_CKPT", "/mnt/d/guomingqi/models/sam2.1-hiera-large/sam2.1_hiera_large.pt"),
        device="cuda"))
    print("models loaded", flush=True)
    logf = open(f"{OUT}/logs/segment_progress.log", "a")

    def log(msg):
        logf.write(msg + "\n"); logf.flush()
        print(msg, flush=True)

    summary = {}
    for tag in REGIONS:
        rows = [r for r in csv.DictReader(open(f"{GATE}/gate3/{tag}_02_frames_selected.csv"))]
        if LIMIT > 0:
            rows = rows[:LIMIT]
        log(f"[{tag}] frames={len(rows)} tiles={N_TILES} fine_crop={FINE_CROP}")
        stats = {
            "frames": 0, "pixels_total": 0, "bg_pixels": 0,
            "boxes_total": 0,
            "boxes_by_class": Counter(), "masks_kept_by_class": Counter(),
            "masks_dropped_cap_by_class": Counter(),
            "masks_dropped_roof_guard_by_class": Counter(),
            "pixels_by_class": Counter(),
        }
        for k, r in enumerate(rows):
            gi = int(r["global_index"])
            npz_path = f"{OUT}/{tag}/seg_{gi}.npz"
            if RESUME and os.path.exists(npz_path):
                stats["frames"] += 1
                continue
            rel = r["flight"] + "/" + r["filename"]
            p = os.path.join(PHOTO_ROOT, rel)
            img0 = cv2.imread(p)
            if img0 is None:
                log(f"[{tag}] {gi} MISSING {rel}")
                continue
            h0, w0 = img0.shape[:2]
            s = min(1.0, float(IMG_SIZE) / max(h0, w0))
            img = img0 if s >= 1.0 else cv2.resize(
                img0, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            label_map = np.zeros((H, W), np.uint8)
            conf_map = np.zeros((H, W), np.float16)
            score_map = np.zeros((H, W), np.float16)
            best_prio = np.zeros((H, W), np.uint8)
            best_score = np.zeros((H, W), np.float32)

            boxes, labs, scs = detect_frame(rgb, proc, gd, AUTOCAST)
            stats["boxes_total"] += len(boxes)
            for cid in labs:
                stats["boxes_by_class"][CLASSES[cid - 1]] += 1

            m_list, areas = [], []
            if boxes:
                sam.set_image(rgb)
                for b in boxes:
                    mk, _, _ = sam.predict(box=np.array(b, dtype=np.float32), multimask_output=False)
                    m = mk[0] > 0
                    m_list.append(m); areas.append(int(m.sum()))
                if FINE_CROP:
                    m_list, areas = refine_fine_masks(img0, s, boxes, labs, m_list, areas, sam, log, tag, gi)

            HW = float(H * W)
            cap_ok = []
            for i, cid in enumerate(labs):
                cls = CLASSES[cid - 1]
                frac = areas[i] / HW
                ok = frac <= AREA_CAP[cls]
                cap_ok.append(ok)
                if not ok:
                    stats["masks_dropped_cap_by_class"][cls] += 1

            # 建筑掩码并集：用于屋顶设备门控
            building_ids = {CID["building_facade_concrete"], CID["building_facade_glass"]}
            building_union = np.zeros((H, W), bool)
            for i, cid in enumerate(labs):
                if cid in building_ids and cap_ok[i]:
                    building_union |= m_list[i]
            b_area = int(building_union.sum())

            keep = []
            for i, cid in enumerate(labs):
                if not cap_ok[i]:
                    continue
                cls = CLASSES[cid - 1]
                if cls == "rooftop_structures":
                    # 屋顶设备必须落在建筑上，且不能是整栋楼掩码
                    overlap = int((m_list[i] & building_union).sum())
                    if b_area == 0 or overlap / max(areas[i], 1) < 0.5 or areas[i] > 0.35 * b_area:
                        stats["masks_dropped_roof_guard_by_class"][cls] += 1
                        continue
                keep.append(i)
                stats["masks_kept_by_class"][cls] += 1

            # 像素仲裁：优先级高者赢；同优先级比分数。置信度跟随最终标签。
            for i in keep:
                cid = labs[i]; cls = CLASSES[cid - 1]
                sel = m_list[i]
                prio = PRIORITY[cls]; sc = float(scs[i])
                upd = sel & ((prio > best_prio) | ((prio == best_prio) & (sc > best_score)))
                if not upd.any():
                    continue
                label_map[upd] = cid
                conf_map[upd] = np.float16(sc)
                score_map[upd] = np.float16(sc)
                best_prio[upd] = prio
                best_score[upd] = sc

            # 半分辨率落盘
            lm_s = cv2.resize(label_map, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            cf_s = cv2.resize(conf_map.astype(np.float32), (W // 2, H // 2),
                              interpolation=cv2.INTER_NEAREST).astype(np.float16)
            sc_s = cv2.resize(score_map.astype(np.float32), (W // 2, H // 2),
                              interpolation=cv2.INTER_NEAREST).astype(np.float16)
            np.savez_compressed(npz_path, label_map=lm_s, conf_map=cf_s, score_map=sc_s)

            # 真实叠图：只用最终 lm_s + 固定调色板
            rgb_s = cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            ov = rgb_s.copy()
            mask = lm_s > 0
            if mask.any():
                ov[mask] = (0.45 * PALETTE[lm_s[mask]].astype(np.float32)
                            + 0.55 * ov[mask].astype(np.float32)).astype(np.uint8)
            sx = (W // 2) / float(W); sy = (H // 2) / float(H)
            for i in keep:
                b = boxes[i]; cls = CLASSES[labs[i] - 1]
                x0 = int(round(b[0] * sx)); y0 = int(round(b[1] * sy))
                x1 = int(round(b[2] * sx)); y1 = int(round(b[3] * sy))
                col = tuple(int(v) for v in PALETTE[labs[i]])
                cv2.rectangle(ov, (x0, y0), (x1, y1), col, 1)
                cv2.putText(ov, f"{cls[:22]} {scs[i]:.2f}", (x0, max(12, y0 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            counts = np.bincount(lm_s.ravel(), minlength=len(CLASSES) + 1)
            total_px = int(lm_s.size); bg_px = int(counts[0])
            top = sorted(((counts[j] / total_px, CLASSES[j - 1])
                          for j in range(1, len(CLASSES) + 1) if counts[j] > 0),
                         reverse=True)[:5]
            panel = ov.copy()
            cv2.rectangle(panel, (0, 0), (min(ov.shape[1], 560), 74), (255, 255, 255), -1)
            ov = cv2.addWeighted(panel, 0.62, ov, 0.38, 0)
            lines = [f"BG {bg_px / total_px * 100:.1f}%"] + [
                f"{name} {p * 100:.1f}%" for p, name in top]
            for li, line in enumerate(lines):
                cv2.putText(ov, line, (6, 15 + li * 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (20, 20, 20), 1)
            cv2.imwrite(f"{OUT}/{tag}/seg_{gi}_overlay.jpg",
                        cv2.cvtColor(ov, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

            # 独立 box-only 叠图（便于核查框位）
            if keep:
                ovb = rgb_s.copy()
                for i in keep:
                    b = boxes[i]; cls = CLASSES[labs[i] - 1]
                    x0 = int(round(b[0] * sx)); y0 = int(round(b[1] * sy))
                    x1 = int(round(b[2] * sx)); y1 = int(round(b[3] * sy))
                    col = tuple(int(v) for v in PALETTE[labs[i]])
                    cv2.rectangle(ovb, (x0, y0), (x1, y1), col, 1)
                    cv2.putText(ovb, f"{cls[:22]} {scs[i]:.2f}", (x0, max(12, y0 - 3)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
                cv2.imwrite(f"{OUT}/{tag}/seg_{gi}_overlay_boxes.jpg",
                            cv2.cvtColor(ovb, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 88])

            stats["frames"] += 1
            stats["pixels_total"] += total_px
            stats["bg_pixels"] += bg_px
            for j in range(1, len(CLASSES) + 1):
                if counts[j]:
                    stats["pixels_by_class"][CLASSES[j - 1]] += int(counts[j])
            if (k + 1) % 20 == 0 or k == len(rows) - 1:
                log(f"[{tag}] {k+1}/{len(rows)} gi={gi} boxes={len(boxes)} "
                    f"kept={len(keep)} bg={bg_px/total_px*100:.1f}% "
                    f"elapsed={round(time.time()-t_all)}s")
        # 区域统计
        tot = max(stats["pixels_total"], 1)
        stats["bg_ratio"] = round(stats["bg_pixels"] / tot, 4)
        stats["boxes_by_class"] = dict(stats["boxes_by_class"])
        stats["masks_kept_by_class"] = dict(stats["masks_kept_by_class"])
        stats["masks_dropped_cap_by_class"] = dict(stats["masks_dropped_cap_by_class"])
        stats["masks_dropped_roof_guard_by_class"] = dict(stats["masks_dropped_roof_guard_by_class"])
        stats["pixels_by_class"] = dict(stats["pixels_by_class"])
        stats["pixels_by_class_ratio"] = {
            k: round(v / tot, 4) for k, v in stats["pixels_by_class"].items()}
        summary[tag] = stats
        log(f"[{tag}] done frames={stats['frames']} bg={stats['bg_ratio']}")

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).decode().strip()
    except Exception:
        git_commit = "unknown"
    run_meta = {
        "gate": "Gate3 Step2 segmentation v2",
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit,
        "vocab_path": VOCAB_PATH,
        "classes": CLASSES,
        "prompts": PROMPTS,
        "thresholds": THRESH,
        "area_caps": AREA_CAP,
        "priorities": PRIORITY,
        "txt_threshold": TXT_TH,
        "img_size": IMG_SIZE,
        "tiles": N_TILES,
        "tile_frac": TILE_FRAC,
        "tile_size": TILE_SIZE,
        "full_image": int(os.environ.get("SEG_FULL", 1)),
        "max_per_class": MAX_PER_CLASS,
        "max_boxes": MAX_BOXES,
        "resume": RESUME,
        "fine_crop": bool(FINE_CROP),
        "chunk": CHUNK,
        "dtype": DTYPE,
        "regions": REGIONS,
        "limit": LIMIT,
    }
    json.dump({"classes": CLASSES, "regions": summary, "run_meta": run_meta},
              open(f"{OUT}/seg_summary.json", "w"), ensure_ascii=False, indent=2)
    json.dump(run_meta, open(f"{OUT}/run_meta.json", "w"), ensure_ascii=False, indent=2)
    print("[done]", round(time.time() - t_all, 1), "s", flush=True)


if __name__ == "__main__":
    main()
