#!/usr/bin/env python3
"""T07: seven-class semantics on the modeling pool (base group + B0 probs).

Base group: GroundingDINO-base with the frozen macro7-v1 vocabulary
(pipeline/configs/scene_vocab_macro7.json), whole image + 2 tiles
(1024, frac 0.6), per-class thresholds, chunk 3, fp16.
Masks: SAM 2.1 hiera-large per kept box (vehicle all, other classes
top-5 by score — documented extension of the legacy vehicle-only masks).
B0 group: SegFormer-B0 ADE water-prob and vehicle-prob maps (uint8),
stored alongside for the auxiliary comparison on dev_check windows.

Runs on undistorted T06 images (pixel-aligned with metric cameras).
Output: runs/<site>/t07_r1/seg/<name>.npz + summary.json
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.home() / "data/.cache_pool/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, SegformerForSemanticSegmentation
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

PIPE = Path(__file__).resolve().parent.parent
VOCAB = json.loads((PIPE / "configs/scene_vocab_macro7.json").read_text())["classes"]
SAM_CKPT = "/home/guo/data3/mea_0910_data/_共享/模型权重/sam2.1/sam2.1_hiera_large.pt"
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
B0_DIR = "/home/guo/data3/3D-Reconstruction/coarse/v2/models/ade"
B0_SHA = "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9"
ADE_WATER = {21, 26, 60, 109, 128}
ADE_VEH = {"car", "bus", "truck", "van"}
CHUNK, TXT_TH, TILE_SIZE, TILE_FRAC, N_TILES = 3, 0.25, 1024, 0.6, 2
# v3 method (registered 2026-12-19): generic prompt substitution + threshold
# recalibration for the building class at fine-crop scale, driven by
# cross-scene evidence (village houses 0.30-0.46 at 2x crops, A-zone-large
# slabs calibrated the original 0.45). Applies to ALL sites equally.
PROMPT_OVERRIDE = {
    "building": ("residential building . apartment house . commercial building . "
                 "small house . house with pitched roof . village house"),
    # v4 (2026-12-19): woody prompt substitution — dev-window evidence:
    # crowns at 1600px obliques score 0.21-0.27 on the frozen prompt but
    # 0.49-0.68 with "tree" added at 2x fine crops (all three sites).
    "woody_vegetation": "tree canopy . individual tree . shrub hedge . tree"}
THRESH_OVERRIDE = {"building": 0.30}
MAX_PER_CLASS, MAX_BOXES = 15, 100
MASK_CAP_OTHER = 5
MAX_EDGE = 1600


def tile_rects(w, h, n, frac):
    tw, th = int(w * frac), int(h * frac)
    out = []
    for i in range(n):
        x0 = int((w - tw) * i / max(1, n - 1))
        y0 = int((h - th) * i / max(1, n - 1))
        out.append((x0, y0, x0 + tw, y0 + th))
    return out


def detect(rgb, proc, gd, classes):
    """Whole-image + tiles gdino pass. Returns boxes with class/score."""
    H, W = rgb.shape[:2]
    scales = [(0, 0, W, H, 1.0)]
    for (x0, y0, x1, y1) in tile_rects(W, H, N_TILES, TILE_FRAC):
        scales.append((x0, y0, x1, y1, 1.0))
    fine = [(0, 0, 1.0), (W // 2, 0, 1.0), (0, H // 2, 1.0), (W // 2, H // 2, 1.0)]
    out = []
    with torch.autocast("cuda", dtype=torch.float16):
        phr2cls_all = {}
        for c in classes:
            for phr in c["prompt"].split(" . "):
                phr2cls_all.setdefault(phr.strip().lower(), c)

        def make_matcher(chunk):
            ct = {}
            for c in chunk:
                toks = set()
                for phr in c["prompt"].split(" . "):
                    toks.update(phr.strip().lower().split())
                ct[id(c)] = toks
            def match_label(lab):
                key = str(lab).strip().lower()
                if key in phr2cls_all:
                    c = phr2cls_all[key]
                    return c if id(c) in ct else None
                toks = set(key.split())
                best, bi = 0.0, None
                for cid_, t in ct.items():
                    ov = len(toks.intersection(t)) / max(1, len(toks))
                    if ov > best:
                        best, bi = ov, cid_
                return {id(c): c for c in chunk}.get(bi) if best >= 0.5 and bi else None
            return match_label
        classes_use = []
        for c in classes:
            c = dict(c)
            if c["label"] in PROMPT_OVERRIDE:
                c["prompt"] = PROMPT_OVERRIDE[c["label"]]
            if c["label"] in THRESH_OVERRIDE:
                c["threshold"] = THRESH_OVERRIDE[c["label"]]
            classes_use.append(c)
        classes = classes_use
        for ci in range(0, len(classes), CHUNK):
            chunk = classes[ci:ci + CHUNK]
            texts = " . ".join(c["prompt"] for c in chunk)
            ths = {id(c): max(TXT_TH, c["threshold"]) for c in chunk}
            match_label = make_matcher(chunk)
            passes = list(scales)
            if any(c["label"] in ("building", "vehicle", "woody_vegetation") for c in chunk):
                passes += [(x0, y0, x0 + W // 2, y0 + H // 2, 0.5) for (x0, y0, _) in fine]
            for (x0, y0, x1, y1, sc) in passes:
                if sc == 0.5:  # fine crop: half-size region, 2x upscale
                    cw, ch = W // 2, H // 2
                    x1, y1 = x0 + cw, y0 + ch
                crop = rgb[y0:y1, x0:x1]
                im = Image.fromarray(crop)
                if sc == 0.5:
                    im = im.resize((im.size[0] * 2, im.size[1] * 2), Image.BILINEAR)
                    sx, sy = 0.5, 0.5
                elif max(im.size) > MAX_EDGE:
                    im.thumbnail((MAX_EDGE, MAX_EDGE))
                    sx, sy = (x1 - x0) / im.size[0], (y1 - y0) / im.size[1]
                else:
                    sx, sy = 1.0, 1.0
                inp = proc(images=im, text=[texts], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    res = gd(**inp)
                th_lo = min(ths.values())
                outp = proc.post_process_grounded_object_detection(
                    res, input_ids=inp.input_ids, threshold=th_lo,
                    text_threshold=TXT_TH, target_sizes=[im.size[::-1]])
                t0 = outp[0]
                boxes = t0["boxes"].detach().cpu().numpy()
                scores = t0["scores"].detach().cpu().numpy()
                labels = np.asarray(t0["labels"])
                for b, sc, l in zip(boxes, scores, labels):
                    c = match_label(l)
                    if c is None or sc < ths[id(c)]:
                        continue
                    bx = [x0 + b[0] * sx, y0 + b[1] * sy, x0 + b[2] * sx, y0 + b[3] * sy]
                    out.append({"cls": c["label"], "cid": c["class_id"], "score": float(sc),
                                "box": [round(float(v), 1) for v in bx]})
    # per-class keep-best caps
    kept, cnt = [], {}
    out.sort(key=lambda d: -d["score"])
    for d in out:
        k = d["cls"]
        if cnt.get(k, 0) >= MAX_PER_CLASS or len(kept) >= MAX_BOXES:
            continue
        # crude NMS: drop boxes heavily overlapping a better same-class box
        dup = False
        for e in kept:
            if e["cls"] != k:
                continue
            ix = max(0, min(e["box"][2], d["box"][2]) - max(e["box"][0], d["box"][0]))
            iy = max(0, min(e["box"][3], d["box"][3]) - max(e["box"][1], d["box"][1]))
            inter = ix * iy
            a1 = (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1])
            a2 = (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
            if inter > 0.55 * min(a1, a2):
                dup = True
                break
        if dup:
            continue
        kept.append(d)
        cnt[k] = cnt.get(k, 0) + 1
    return kept


def main(site, dense_dir, out_dir, limit=0, subset=None):
    dense = Path(dense_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    net = "IDEA-Research/grounding-dino-base"
    proc = AutoProcessor.from_pretrained(net, local_files_only=True)
    gd = AutoModelForZeroShotObjectDetection.from_pretrained(net, local_files_only=True).to("cuda").eval()
    pred = SAM2ImagePredictor(build_sam2(SAM_CFG, SAM_CKPT, device="cuda"))
    b0 = SegformerForSemanticSegmentation.from_pretrained(B0_DIR, local_files_only=True,
                                                          use_safetensors=True).eval().to("cuda")
    b0cfg = json.loads((Path(B0_DIR) / "preprocessor_config.json").read_text())
    mean = np.array(b0cfg["image_mean"], "f")
    std = np.array(b0cfg["image_std"], "f")
    veh_ids = [i for i, c in b0.config.id2label.items() if c in ADE_VEH]
    import hashlib
    h = hashlib.sha256((Path(B0_DIR) / "model.safetensors").read_bytes()).hexdigest()
    assert h == B0_SHA, "B0 weight digest mismatch"
    names = sorted(dense.glob("*.JPG"))
    if subset:
        names = [n for n in names if n.name in set(subset)]
    if limit:
        names = names[:limit]
    print(f"[{site}] {len(names)} undistorted images -> {out}")
    stats = {"n": 0, "boxes": 0, "masks": 0, "t_detect_s": 0.0, "t_mask_s": 0.0, "t_b0_s": 0.0,
             "per_image": [], "t0": time.strftime("%FT%T")}
    import cv2
    for k, f in enumerate(names):
        tk = time.time()
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        dets = detect(rgb, proc, gd, VOCAB)
        td = time.time() - tk
        tm0 = time.time()
        masks = []
        by_cls = {}
        for d in dets:
            by_cls.setdefault(d["cls"], []).append(d)
        pred.set_image(rgb)
        for cl, ds in by_cls.items():
            cap = 100 if cl == "vehicle" else MASK_CAP_OTHER
            for d in sorted(ds, key=lambda x: -x["score"])[:cap]:
                m, q, _ = pred.predict(box=np.array(d["box"], dtype=np.float32), multimask_output=False)
                a = m[0] > 0
                if a.sum() < 100:
                    continue
                yy, xx = np.nonzero(a)
                x0, y0 = int(xx.min()), int(yy.min())
                sub = a[y0:yy.max() + 1, x0:xx.max() + 1]
                d["mask"] = dict(x=x0, y=y0, w=sub.shape[1], h=sub.shape[0],
                                 q=float(q[0]), px=int(sub.sum()),
                                 data=np.packbits(sub.ravel()).tobytes().hex())
                masks.append(d["cls"])
        tm = time.time() - tm0
        tb0 = time.time()
        im = Image.fromarray(rgb)
        w0, h0 = im.size
        im2 = im.resize((512, 512))
        arr = (np.asarray(im2, "f") / 255.0 - mean) / std
        t = torch.from_numpy(arr.transpose(2, 0, 1))[None].float().cuda()
        with torch.no_grad():
            lg = b0(t).logits
            lg = torch.nn.functional.interpolate(lg, size=(h0, w0), mode="bilinear", align_corners=False)[0]
            pw = (lg[sorted(ADE_WATER)].sum(0) * 255).clamp(0, 255).byte().cpu().numpy()
            pv = (lg[sorted(veh_ids)].sum(0) * 255).clamp(0, 255).byte().cpu().numpy()
        tb0 = time.time() - tb0
        np.savez_compressed(out / (f.stem + ".npz"),
                            pw=pw, pv=pv,
                            dets=np.array(json.dumps(dets if not dets else [dict(x) for x in dets])),
                            name=f.name, rgb_shape=rgb.shape)
        stats["n"] += 1
        stats["boxes"] += len(dets)
        stats["masks"] += len(masks)
        stats["t_detect_s"] += td
        stats["t_mask_s"] += tm
        stats["t_b0_s"] += tb0
        stats["per_image"].append(dict(name=f.name, t=round(td + tm + tb0, 2),
                                       n=len(dets), m=len(masks)))
        if k % 10 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(names)} elapsed={el:.0f}s boxes={stats['boxes']}", flush=True)
    stats["total_s"] = round(time.time() - t0, 1)
    stats["gpu_mem_mb"] = int(torch.cuda.max_memory_allocated() / 2 ** 20)
    (out.parent / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"[{site}] done n={stats['n']} boxes={stats['boxes']} masks={stats['masks']} "
          f"total={stats['total_s']}s mem={stats['gpu_mem_mb']}MB")


if __name__ == "__main__":
    a = sys.argv
    subset = None
    limit = 0
    if len(a) > 4 and not a[4].isdigit():
        subset = json.loads(Path(a[4]).read_text())
    elif len(a) > 4:
        limit = int(a[4])
    main(a[1], a[2], a[3], limit=limit, subset=subset)
