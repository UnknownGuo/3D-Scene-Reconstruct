#!/usr/bin/env python3
"""Gate3 Step2 — Grounded-SAM-2 全量分割（5090 twin）。

输入：/mnt/d/guomingqi/3D-Scene-Construct/gate3/{A,B}_02_frames_selected.csv（Gate3 Step1）
     /mnt/d/guomingqi/3D-Scene-Construct/gate2/01_scene_vocab.json（词表）
输出：/home/twin/gate3_seg/{A,B}/
     seg_{global_index}.npz   label_map(uint8, 1024半分辨率, 0=背景, i+1=词表第i类)
                              conf_map(float16) boxscore_map(float16)
     seg_{global_index}_overlay.jpg  叠图(1024)
     seg_summary.json
约定：GDINO post_process 必须传 target_sizes（框才落到像素坐标）；
     SAM2 逐框 predict（set_image 一次，embedding 复用）。
"""
import csv
import json
import os
import sys
import time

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
VOCAB = json.load(open(f"{GATE}/gate2/01_scene_vocab.json"))
CLASSES = [c["label"] for c in VOCAB["classes"]]
CID = {c: i + 1 for i, c in enumerate(CLASSES)}  # 1..21
cls_list = list(CID.keys())
PROMPT = {c["label"]: c.get("prompt", c["label"].replace("_", " ")) for c in VOCAB["classes"]}
# 少数类给更友好的英文 prompt（词表覆盖层）
PROMPT.update({
    "building_facade_concrete": "building",
    "building_facade_glass": "glass building",
    "balcony_railing_metal": "balcony railing",
    "rooftop_solar_heater": "solar water heater",
    "rooftop_ac_unit": "air conditioner outdoor unit",
    "rooftop_stairwell": "stairwell on roof",
    "asphalt_road": "road",
    "bike_lane_painted": "bike lane",
    "sidewalk_pavement": "sidewalk",
    "tree_canopy": "tree",
    "shrub_hedge": "bush",
    "grass_lawn": "grass",
    "farmland_plot": "farmland",
    "bare_soil_land": "bare ground",
    "water_pond": "pond",
    "car": "car",
    "street_lamp": "street lamp",
    "traffic_utility_pole": "pole",
    "brick_compound_wall": "wall",
    "metal_fence_railing": "fence",
    "construction_site_fence": "blue construction fence",
    "pedestrian_bridge": "bridge",
    "sports_court": "sports court",
})
CHUNK = int(os.environ.get("SEG_CHUNK", 4))
TXT_TH = 0.25
# 按类分阈值：大尺度类提高（防"整片街区一块掩码"），水面最严（防反光屋顶误检），精细类适中
TH_LARGE = 0.50
TH_FINE = 0.34
TH_WATER = 0.55
LARGE_CLASSES = {"building_facade_concrete", "building_facade_glass", "asphalt_road",
                 "bike_lane_painted", "sidewalk_pavement", "grass_lawn", "farmland_plot",
                 "bare_soil_land", "sports_court", "shrub_hedge", "brick_compound_wall"}
def box_th(cls):
    if cls == "water_pond":
        return TH_WATER
    return TH_LARGE if cls in LARGE_CLASSES else TH_FINE


def main():
    t_all = time.time()
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    DTYPE = torch.float16 if os.environ.get("SEG_DTYPE", "fp32") == "fp16" else torch.float32
    if DTYPE == torch.float16:
        gd = gd.half()
    sam = SAM2ImagePredictor(build_sam2(os.environ.get("SAM2_CFG", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        os.environ.get("SAM2_CKPT", "/mnt/d/guomingqi/models/sam2.1-hiera-large/sam2.1_hiera_large.pt"), device="cuda"))
    print("models loaded", flush=True)
    logf = open(f"{OUT}/logs/segment_progress.log", "a")
    def log(msg):
        logf.write(msg + "\n"); logf.flush()
    for tag in ("A", "B"):
        rows = [r for r in csv.DictReader(open(f"{GATE}/gate3/{tag}_02_frames_selected.csv"))]
        print(f"[{tag}] frames={len(rows)}", flush=True)
        stats = {"frames": 0, "boxes_total": 0, "masks_px": 0}
        for k, r in enumerate(rows):
            gi = int(r["global_index"])
            if os.path.exists(f"{OUT}/{tag}/seg_{gi}.npz"):
                stats["frames"] += 1
                continue
            rel = r["flight"] + "/" + r["filename"]
            p = os.path.join(PHOTO_ROOT, rel)
            img = cv2.imread(p)
            if img is None:
                log(f"{tag} {gi} MISSING {rel}")
                continue
            h, w = img.shape[:2]
            s = float(os.environ.get("SEG_IMG_SIZE", 2048)) / max(h, w)
            if s < 1.0:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            label_map = np.zeros((H, W), np.uint8)
            conf_map = np.zeros((H, W), np.float16)
            score_map = np.zeros((H, W), np.float16)
            pil = Image.fromarray(rgb)
            BOX_TH_C = {c: box_th(c) for c in cls_list}
            boxes_all, labs_all, scs_all = [], [], []
            # 分块批量 GDINO（CHUNK 个 prompt 一次前向）
            for ci in range(0, len(cls_list), CHUNK):
                chunk = cls_list[ci:ci + CHUNK]
                prompts = [PROMPT[c] + " ." for c in chunk]
                inputs = proc(images=[pil] * len(chunk), text=prompts, return_tensors="pt",
                              padding=True, truncation=True).to("cuda")
                if DTYPE == torch.float16:
                    inputs = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inputs.items()}
                with torch.no_grad():
                    out = gd(**inputs)
                res_list = proc.post_process_grounded_object_detection(
                    out, input_ids=inputs.input_ids, threshold=min(BOX_TH_C[c] for c in chunk),
                    text_threshold=TXT_TH, target_sizes=[(H, W)] * len(chunk))
                for c, res in zip(chunk, res_list):
                    th = BOX_TH_C[c]
                    for b, sc in zip(res["boxes"].tolist(), res["scores"].tolist()):
                        if sc >= th:
                            boxes_all.append(b); labs_all.append(CID[c]); scs_all.append(float(sc))
            # SAM2 逐框
            if boxes_all:
                sam.set_image(rgb)
                m_stack = np.zeros((len(boxes_all), H, W), bool)
                for i, b in enumerate(boxes_all):
                    mk, iou, _ = sam.predict(box=np.array(b, dtype=np.float32), multimask_output=False)
                    m_stack[i] = mk[0] > 0
                # 掩码面积上限：防巨块吞没（纳迪尔下 GDINO 常把半幅画面框成一个大目标）
                HW = float(H * W)
                keep = []
                for i in range(len(boxes_all)):
                    frac = float(m_stack[i].sum()) / HW
                    cap = 0.10 if labs_all[i] in (CID["water_pond"],) or CLASSES[labs_all[i]-1] not in LARGE_CLASSES else 0.30
                    if frac <= cap:
                        keep.append(i)
                # 细小前景优先：面积大先画，小后画覆盖
                order = sorted(keep, key=lambda i: -int(m_stack[i].sum()))
                for i in order:
                    sel = m_stack[i]
                    label_map[sel] = labs_all[i]
                    conf_map[sel] = np.maximum(conf_map[sel], np.float16(scs_all[i]))
                    score_map[sel] = np.float16(scs_all[i])
                stats["masks_px"] += int(m_stack[keep].sum()) if keep else 0
            # 半分辨率落盘
            lm_s = cv2.resize(label_map, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            cf_s = cv2.resize(conf_map.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST).astype(np.float16)
            sc_s = cv2.resize(score_map.astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST).astype(np.float16)
            np.savez_compressed(f"{OUT}/{tag}/seg_{gi}.npz", label_map=lm_s, conf_map=cf_s, score_map=sc_s)
            # 叠图（1024 半分辨率）
            ov = rgb.copy()
            rng = np.random.default_rng(gi)
            for i in range(len(boxes_all)):
                c = tuple(int(v) for v in rng.integers(60, 255, 3))
                sel = m_stack[i]
                ov[sel] = (0.45 * np.array(c) + 0.55 * ov[sel]).astype(np.uint8)
                x0, y0, x1, y1 = [int(v / 2) for v in boxes_all[i]]
                cv2.rectangle(ov, (x0, y0), (x1, y1), c, 1)
                cv2.putText(ov, CLASSES[labs_all[i] - 1][:18], (x0, max(14, y0 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
            cv2.imwrite(f"{OUT}/{tag}/seg_{gi}_overlay.jpg",
                        cv2.cvtColor(ov, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
            stats["frames"] += 1
            stats["boxes_total"] += len(boxes_all)
            if (k + 1) % 20 == 0 or k == len(rows) - 1:
                log(f"{tag} {k+1}/{len(rows)} gi={gi} boxes={len(boxes_all)} elapsed={round(time.time()-t_all)}s")
    json.dump({"classes": CLASSES, "stats": stats}, open(f"{OUT}/seg_summary.json", "w"), ensure_ascii=False, indent=2)
    print("[done]", round(time.time() - t_all, 1), "s", flush=True)


if __name__ == "__main__":
    main()
