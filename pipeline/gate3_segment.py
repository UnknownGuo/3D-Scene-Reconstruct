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
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ClassTable, class_tables, ensure_dir, load_config, load_vocab, vocab_digest  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config()
PROJECT = CFG["project"]
PATHS = CFG["paths"]
SCFG = CFG["gate3"]["segment"]
GATE = os.environ.get("GATE_DIR", PROJECT["stage1_sem"])
PHOTO_ROOT = os.environ.get("PHOTO_ROOT", PROJECT["photo_root"])
OUT = os.environ.get("SEG_OUT", PATHS["pilot_seg"])
VOCAB_PROFILE = os.environ.get("SEG_VOCAB_PROFILE", SCFG.get("vocab_profile", "macro7"))
if VOCAB_PROFILE not in ("macro7", "legacy20"):
    raise ValueError("unknown segmentation vocabulary profile")
if VOCAB_PROFILE == "macro7":
    VOCAB_PATH = os.environ.get("SEG_VOCAB", os.path.join(REPO, "configs", "scene_vocab_macro7.json"))
    if not os.path.isabs(VOCAB_PATH):
        VOCAB_PATH = os.path.join(REPO, VOCAB_PATH)
else:
    VOCAB_PATH = os.environ.get("VOCAB_PATH", os.path.join(GATE, "gate2", "01_scene_vocab.json"))
VOCAB = load_vocab(VOCAB_PATH)
TABLE = ClassTable(VOCAB)
_PROBLEMS = TABLE.validate(require_contiguous=(VOCAB_PROFILE == "macro7"),
                           require_rgb=(VOCAB_PROFILE == "macro7"))
if VOCAB_PROFILE == "macro7":
    if TABLE.classes != list(CFG["gate2"]["macro7"]["expected_classes"]) or \
            TABLE.ids != [int(v) for v in CFG["gate2"]["macro7"]["class_ids"]]:
        _PROBLEMS.append("vocab != configs/default.yaml macro7 expected order")
if _PROBLEMS:
    raise ValueError("segmentation vocabulary preflight failed: " + "; ".join(_PROBLEMS))
CLASSES, CID, PROMPTS, THRESH, AREA_CAP, PRIORITY = (
    TABLE.classes, TABLE.cid, TABLE.prompts, TABLE.thresholds, TABLE.caps, TABLE.priorities)
ID2LABEL = TABLE.id2label
ENABLED = TABLE.enabled
PALETTE = TABLE.palette()
cls_list = [c for c in TABLE.classes if ENABLED[c]]

TXT_TH = float(os.environ.get("SEG_TXT_TH", SCFG["txt_threshold"]))
CHUNK = int(os.environ.get("SEG_CHUNK", SCFG["chunk"]))
IMG_SIZE = int(os.environ.get("SEG_IMG_SIZE", SCFG["img_size"]))
N_TILES = int(os.environ.get("SEG_TILES", SCFG["tiles"]))
TILE_FRAC = float(os.environ.get("SEG_TILE_FRAC", SCFG["tile_frac"]))
TILE_SIZE = int(os.environ.get("SEG_TILE_SIZE", SCFG["tile_size"]))
FULL_IMAGE = int(os.environ.get("SEG_FULL", 1 if SCFG.get("full_image", True) else 0))
FINE_CROP = int(os.environ.get("SEG_FINE_CROP", 1 if SCFG.get("fine_crop", False) else 0))
FINE_CLASSES = set(SCFG.get("fine_classes", []))
MAX_PER_CLASS = int(os.environ.get("SEG_MAX_PER_CLASS", SCFG["max_per_class"]))
MAX_BOXES = int(os.environ.get("SEG_MAX_BOXES", SCFG["max_boxes"]))
RESUME = int(os.environ.get("SEG_RESUME", 0))
LIMIT = int(os.environ.get("SEG_LIMIT", 0))
REGIONS = os.environ.get("SEG_REGIONS", "A" if VOCAB_PROFILE == "macro7" else "A,B").split(",")
DTYPE = os.environ.get("SEG_DTYPE", SCFG.get("dtype", "fp16"))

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
    if FULL_IMAGE:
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


def load_selected_frames(tag):
    """Read the same frozen selection the voter consumes (R03)."""
    path = os.environ.get("SEG_FRAMES") or SCFG.get("frames_selected")
    if path and not os.path.isabs(path):
        path = os.path.join(REPO, path)
    if not path:
        raise ValueError("gate3.segment.frames_selected is not configured")
    rows = [dict(r) for r in csv.DictReader(open(path, encoding="utf-8", newline=""))]
    if not rows:
        raise ValueError(f"frame table is empty: {path}")
    need = ("global_index", "flight", "filename", "split")
    miss = [k for k in need if k not in rows[0]]
    if miss:
        raise ValueError(f"frame table missing columns {miss}: {path}")
    seen = set()
    out = []
    for r in rows:
        gi = int(r["global_index"])
        if gi in seen:
            raise ValueError(f"duplicate global_index {gi} in {path}")
        seen.add(gi)
        if r.get("region", tag) not in (tag, ""):
            continue
        if r["split"] != "train":
            continue
        out.append(r)
    if not out:
        raise ValueError(f"no train rows for region {tag} in {path}")
    return out, path


def preflight():
    """Read-only check: config, vocabulary, frozen selection and photo presence."""
    report = {"vocab_profile": VOCAB_PROFILE, "vocab": os.path.abspath(VOCAB_PATH),
              "vocab_version": TABLE.version, "vocab_sha256": TABLE.digest,
              "classes": CLASSES, "ids": TABLE.ids, "enabled": ENABLED,
              "regions": {}}
    for tag in REGIONS:
        rows, path = load_selected_frames(tag)
        missing_photo = []
        for r in rows:
            p = os.path.join(PHOTO_ROOT, r["flight"], r["filename"])
            if not os.path.exists(p):
                missing_photo.append(os.path.join(r["flight"], r["filename"]))
        report["regions"][tag] = {"frame_table": path, "frames": len(rows),
                                  "missing_photos": len(missing_photo),
                                  "missing_sample": missing_photo[:10]}
        if missing_photo:
            raise FileNotFoundError(f"[{tag}] {len(missing_photo)} selected photos missing "
                                    f"(first: {missing_photo[0]})")
    return report


def npz_is_current(npz_path, gi, rel, img_shape, model_shape, config_sha, source_sha=None):
    """A resumable cache must prove photo, vocabulary, preprocessing and shape (R10)."""
    jpath = npz_path.replace(".npz", ".json")
    done = npz_path.replace(".npz", ".done.json")
    if not (os.path.exists(npz_path) and os.path.exists(jpath) and os.path.exists(done)):
        return False, "incomplete artifact set"
    try:
        meta = json.load(open(jpath, encoding="utf-8"))
        mark = json.load(open(done, encoding="utf-8"))
        z = np.load(npz_path)
        keys = set(z.files)
        if not {"label_map", "conf_map", "score_map"} <= keys:
            return False, f"npz keys {sorted(keys)}"
        lm = z["label_map"]
        if lm.shape != (model_shape[1] // 2, model_shape[0] // 2):
            return False, "label shape mismatch"
        if any(z[key].shape != lm.shape for key in ("conf_map", "score_map")):
            return False, "confidence shape mismatch"
        if source_sha is not None:
            if meta.get("source_sha256") != source_sha:
                return False, "source content mismatch"
            for key, want in (("global_index", gi), ("image", rel),
                              ("source_sha256", source_sha), ("config_sha256", config_sha)):
                if key not in keys or z[key].item() != want or mark.get(key) != want:
                    return False, f"inconsistent {key}"
        if "classes" not in keys or [str(x) for x in z["classes"].tolist()] != CLASSES:
            return False, "classes mismatch"
        if "vocab_sha256" not in keys or str(z["vocab_sha256"].tolist()[0]) != TABLE.digest:
            return False, "vocab sha mismatch"
        if meta.get("image") != rel or int(meta.get("global_index", -1)) != gi:
            return False, "photo identity mismatch"
        if [int(v) for v in meta.get("source_wh", [])] != list(img_shape):
            return False, "source shape mismatch"
        if [int(v) for v in meta.get("model_wh", [])] != list(model_shape):
            return False, "model shape mismatch"
        if meta.get("vocab_sha256") != TABLE.digest:
            return False, "meta vocab sha mismatch"
        if meta.get("config_sha256") != config_sha:
            return False, "config mismatch"
        if mark.get("npz_sha256") != _sha256_file(npz_path):
            return False, "npz digest mismatch"
        if mark.get("json_sha256") != _sha256_file(jpath):
            return False, "json digest mismatch"
        if mark.get("status") != "complete":
            return False, "completion marker not complete"
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable cache: {e}"
    return True, "ok"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    global torch, AutoProcessor, AutoModelForZeroShotObjectDetection, build_sam2, SAM2ImagePredictor
    t_all = time.time()
    if int(os.environ.get("SEG_PREFLIGHT", 0)):
        print(json.dumps(preflight(), ensure_ascii=False, indent=2))
        return 0
    os.environ.setdefault("HF_HOME", PROJECT["hf_home"])
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    os.makedirs(f"{OUT}/logs", exist_ok=True)
    for tag in REGIONS:
        os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-base", local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
    AUTOCAST = DTYPE == "fp16"
    sam = SAM2ImagePredictor(build_sam2(
        os.environ.get("SAM2_CFG", PROJECT["sam2_cfg"]),
        os.environ.get("SAM2_CKPT", PROJECT["sam2_ckpt"]),
        device="cuda"))
    print("models loaded", flush=True)
    logf = open(f"{OUT}/logs/segment_progress.log", "a")

    def log(msg):
        logf.write(msg + "\n"); logf.flush()
        print(msg, flush=True)

    from transformers.utils import cached_file
    weights = cached_file("IDEA-Research/grounding-dino-base", "model.safetensors",
                          local_files_only=True)
    signature = {
        "config": CFG["_config_sha256"], "code": _sha256_file(__file__),
        "gdino": _sha256_file(weights),
        "sam2": _sha256_file(os.environ.get("SAM2_CKPT", PROJECT["sam2_ckpt"])),
        "sam2_cfg": os.environ.get("SAM2_CFG", PROJECT["sam2_cfg"]),
        "settings": [TXT_TH, CHUNK, IMG_SIZE, N_TILES, TILE_FRAC, TILE_SIZE,
                     FULL_IMAGE, FINE_CROP, MAX_PER_CLASS, MAX_BOXES, DTYPE],
    }
    config_sha = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    summary = {}
    for tag in REGIONS:
        rows, frames_path = load_selected_frames(tag)
        if LIMIT > 0:
            rows = rows[:LIMIT]
        log(f"[{tag}] frames={len(rows)} tiles={N_TILES} fine_crop={FINE_CROP} "
            f"vocab={TABLE.version} frames_csv={frames_path}")
        stats = {
            "frames": 0, "pixels_total": 0, "bg_pixels": 0,
            "boxes_total": 0,
            "frame_table": frames_path,
            "vocab_version": TABLE.version, "vocab_sha256": TABLE.digest,
            "boxes_by_class": Counter(), "masks_kept_by_class": Counter(),
            "masks_dropped_cap_by_class": Counter(),
            "masks_dropped_roof_guard_by_class": Counter(),
            "pixels_by_class": Counter(),
            "resumed_frames": 0, "recomputed_frames": 0, "rejected_caches": 0,
        }
        for k, r in enumerate(rows):
            gi = int(r["global_index"])
            rel = r["flight"] + "/" + r["filename"]
            npz_path = f"{OUT}/{tag}/seg_{gi}.npz"
            p = os.path.join(PHOTO_ROOT, rel)
            img0 = cv2.imread(p)
            if img0 is None:
                raise FileNotFoundError(f"[{tag}] selected photo unreadable: {rel}")
            source_sha = _sha256_file(p)
            h0, w0 = img0.shape[:2]
            s = min(1.0, float(IMG_SIZE) / max(h0, w0))
            H = int(round(h0 * s)) if s < 1.0 else h0
            W = int(round(w0 * s)) if s < 1.0 else w0
            if RESUME and os.path.exists(npz_path):
                ok, why = npz_is_current(npz_path, gi, rel, (w0, h0), (W, H), config_sha, source_sha)
                if ok:
                    z = np.load(npz_path)
                    lm_old = z["label_map"]
                    c_old = np.bincount(lm_old.ravel(), minlength=len(CLASSES) + 1)
                    stats["frames"] += 1; stats["resumed_frames"] += 1
                    stats["pixels_total"] += int(lm_old.size)
                    stats["bg_pixels"] += int(c_old[0])
                    for j in range(1, len(CLASSES) + 1):
                        if c_old[j]:
                            stats["pixels_by_class"][CLASSES[j - 1]] += int(c_old[j])
                    jpath = npz_path.replace(".npz", ".json")
                    meta_old = json.load(open(jpath, encoding="utf-8"))
                    stats["boxes_total"] += int(meta_old.get("boxes", 0))
                    for lab_old in meta_old.get("box_labels", []):
                        stats["boxes_by_class"][lab_old] += 1
                    for lab_old in meta_old.get("kept", []):
                        stats["masks_kept_by_class"][lab_old] += 1
                    for lab_old in meta_old.get("dropped_area_cap", []):
                        stats["masks_dropped_cap_by_class"][lab_old] += 1
                    for lab_old in meta_old.get("dropped_roof_guard", []):
                        stats["masks_dropped_roof_guard_by_class"][lab_old] += 1
                    continue
                stats["rejected_caches"] += 1
                log(f"[{tag}] {gi} resume rejected: {why}")
            stats["recomputed_frames"] += 1
            img = img0 if s >= 1.0 else cv2.resize(
                img0, (W, H), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            label_map = np.zeros((H, W), np.uint8)
            conf_map = np.zeros((H, W), np.float16)
            score_map = np.zeros((H, W), np.float16)
            best_prio = np.zeros((H, W), np.uint8)
            best_score = np.zeros((H, W), np.float32)

            boxes, labs, scs = detect_frame(rgb, proc, gd, AUTOCAST)
            stats["boxes_total"] += len(boxes)
            for cid in labs:
                stats["boxes_by_class"][ID2LABEL[int(cid)]] += 1

            m_list, areas, sam_quality = [], [], []
            if boxes:
                sam.set_image(rgb)
                for b in boxes:
                    mk, quality, _ = sam.predict(box=np.array(b, dtype=np.float32), multimask_output=False)
                    sam_quality.append(float(quality[0]))
                    m = mk[0] > 0
                    m_list.append(m); areas.append(int(m.sum()))
                if FINE_CROP:
                    m_list, areas = refine_fine_masks(img0, s, boxes, labs, m_list, areas, sam, log, tag, gi)

            HW = float(H * W)
            cap_ok = []
            mask_quality = []
            for i, cid in enumerate(labs):
                cls = ID2LABEL[int(cid)]
                frac = areas[i] / HW
                ok = frac <= AREA_CAP[cls]
                cap_ok.append(ok)
                b = boxes[i]
                bw = max(1.0, float(b[2] - b[0])); bh = max(1.0, float(b[3] - b[1]))
                trunc = bool(b[0] <= 0.5 or b[1] <= 0.5 or b[2] >= W - 0.5 or b[3] >= H - 0.5)
                mask_quality.append({"class": cls, "sam_predicted_iou": sam_quality[i], "area_px": int(areas[i]),
                                     "area_fraction": round(float(frac), 6),
                                     "box_wh": [round(bw, 2), round(bh, 2)],
                                     "truncated": trunc,
                                     "score": round(float(scs[i]), 6),
                                     "cap_ok": bool(ok)})
                if not ok:
                    stats["masks_dropped_cap_by_class"][cls] += 1

            building_labels = (("building", "building_facade_concrete", "building_facade_glass")
                               if VOCAB_PROFILE == "macro7"
                               else ("building_facade_concrete", "building_facade_glass"))
            building_ids = {CID[x] for x in building_labels if x in CID}
            building_union = np.zeros((H, W), bool)
            for i, cid in enumerate(labs):
                if cid in building_ids and cap_ok[i]:
                    building_union |= m_list[i]
            b_area = int(building_union.sum())

            keep = []
            dropped_roof = []
            for i, cid in enumerate(labs):
                if not cap_ok[i]:
                    continue
                cls = ID2LABEL[int(cid)]
                if cls == "rooftop_structures":
                    overlap = int((m_list[i] & building_union).sum())
                    if b_area == 0 or overlap / max(areas[i], 1) < 0.5 or areas[i] > 0.35 * b_area:
                        stats["masks_dropped_roof_guard_by_class"][cls] += 1
                        dropped_roof.append(cls)
                        continue
                keep.append(i)
                stats["masks_kept_by_class"][cls] += 1

            for i in keep:
                cid = labs[i]; cls = ID2LABEL[int(cid)]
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

            lm_s = cv2.resize(label_map, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
            cf_s = cv2.resize(conf_map.astype(np.float32), (W // 2, H // 2),
                              interpolation=cv2.INTER_NEAREST).astype(np.float16)
            sc_s = cv2.resize(score_map.astype(np.float32), (W // 2, H // 2),
                              interpolation=cv2.INTER_NEAREST).astype(np.float16)
            tmp_npz = npz_path + ".tmp.npz"
            np.savez_compressed(tmp_npz, global_index=gi, image=rel,
                                config_sha256=config_sha, source_sha256=source_sha,
                                label_map=lm_s, conf_map=cf_s, score_map=sc_s,
                                classes=np.array(CLASSES), vocab_sha256=np.array([TABLE.digest]),
                                vocab_version=np.array([TABLE.version]))
            os.replace(tmp_npz, npz_path)
            counts = np.bincount(lm_s.ravel(), minlength=len(CLASSES) + 1)
            frame_meta = {
                "global_index": gi,
                "image": rel,
                "source_sha256": source_sha,
                "source_wh": [int(w0), int(h0)],
                "model_wh": [int(W), int(H)],
                "label_wh": [int(W // 2), int(H // 2)],
                "scale_to_source": float(1.0 / s) if s > 0 else 1.0,
                "vocab_profile": VOCAB_PROFILE,
                "vocab_path": VOCAB_PATH,
                "vocab_version": TABLE.version,
                "vocab_sha256": TABLE.digest,
                "config_sha256": config_sha,
                "boxes": len(boxes),
                "box_xyxy": [[round(float(v), 2) for v in b] for b in boxes],
                "box_labels": [ID2LABEL[int(cid)] for cid in labs],
                "box_scores": [round(float(v), 6) for v in scs],
                "mask_quality": mask_quality,
                "kept": [ID2LABEL[int(labs[i])] for i in keep],
                "dropped_area_cap": [ID2LABEL[int(labs[i])] for i in range(len(labs)) if not cap_ok[i]],
                "dropped_roof_guard": dropped_roof,
                "pixels_by_class": {ID2LABEL[j]: int(counts[j])
                                    for j in range(1, len(CLASSES) + 1) if counts[j]},
            }
            jpath = npz_path.replace(".npz", ".json")
            tmp_json = jpath + ".tmp"
            json.dump(frame_meta, open(tmp_json, "w"), ensure_ascii=False, indent=2)
            os.replace(tmp_json, jpath)
            done = npz_path.replace(".npz", ".done.json")
            tmp_done = done + ".tmp"
            json.dump({"status": "complete", "global_index": gi, "image": rel,
                       "source_sha256": source_sha,
                       "npz_sha256": _sha256_file(npz_path),
                       "json_sha256": _sha256_file(jpath),
                       "vocab_sha256": TABLE.digest, "config_sha256": config_sha},
                      open(tmp_done, "w"), ensure_ascii=False, indent=2)
            os.replace(tmp_done, done)

            rgb_s = cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            ov = rgb_s.copy()
            mask = lm_s > 0
            if mask.any():
                ov[mask] = (0.45 * PALETTE[lm_s[mask]].astype(np.float32)
                            + 0.55 * ov[mask].astype(np.float32)).astype(np.uint8)
            sx = (W // 2) / float(W); sy = (H // 2) / float(H)
            for i in keep:
                b = boxes[i]; cls = ID2LABEL[int(labs[i])]
                x0 = int(round(b[0] * sx)); y0 = int(round(b[1] * sy))
                x1 = int(round(b[2] * sx)); y1 = int(round(b[3] * sy))
                col = tuple(int(v) for v in PALETTE[labs[i]])
                cv2.rectangle(ov, (x0, y0), (x1, y1), col, 1)
                cv2.putText(ov, f"{cls[:22]} {scs[i]:.2f}", (x0, max(12, y0 - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            total_px = int(lm_s.size); bg_px = int(counts[0])
            top = sorted(((counts[j] / total_px, ID2LABEL[j])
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

            if keep:
                ovb = rgb_s.copy()
                for i in keep:
                    b = boxes[i]; cls = ID2LABEL[int(labs[i])]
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
                    stats["pixels_by_class"][ID2LABEL[j]] += int(counts[j])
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
        "gate": "Gate3 Step2 segmentation v3",
        "config_path": CFG["_config_path"],
        "config_sha256": config_sha, "inference_signature": signature,
        "config": CFG,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": git_commit,
        "vocab_path": VOCAB_PATH,
        "vocab_profile": VOCAB_PROFILE,
        "vocab_version": TABLE.version,
        "vocab_sha256": TABLE.digest,
        "classes": CLASSES,
        "class_ids": TABLE.ids,
        "prompts": PROMPTS,
        "thresholds": THRESH,
        "area_caps": AREA_CAP,
        "priorities": PRIORITY,
        "enabled": ENABLED,
        "txt_threshold": TXT_TH,
        "img_size": IMG_SIZE,
        "tiles": N_TILES,
        "tile_frac": TILE_FRAC,
        "tile_size": TILE_SIZE,
        "full_image": FULL_IMAGE,
        "max_per_class": MAX_PER_CLASS,
        "max_boxes": MAX_BOXES,
        "resume": RESUME,
        "fine_crop": bool(FINE_CROP),
        "chunk": CHUNK,
        "dtype": DTYPE,
        "regions": REGIONS,
        "limit": LIMIT,
        "frame_tables": {tag: summary.get(tag, {}).get("frame_table") for tag in REGIONS},
    }
    tmp = f"{OUT}/run_meta.json.tmp"
    json.dump({"classes": CLASSES, "class_ids": TABLE.ids, "vocab_profile": VOCAB_PROFILE,
               "vocab_version": TABLE.version, "vocab_sha256": TABLE.digest,
               "regions": summary, "run_meta": run_meta},
              open(tmp, "w"), ensure_ascii=False, indent=2)
    os.replace(tmp, f"{OUT}/seg_summary.json")
    tmp = f"{OUT}/run_meta.json.tmp"
    json.dump(run_meta, open(tmp, "w"), ensure_ascii=False, indent=2)
    os.replace(tmp, f"{OUT}/run_meta.json")
    print("[done]", round(time.time() - t_all, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
