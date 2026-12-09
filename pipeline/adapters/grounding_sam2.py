#!/usr/bin/env python3
"""Engine adapter: GroundingDINO + SAM2 I/O only.

The adapter does:
  - phrase-array -> dot-joined prompt (GroundingDINO requirement);
  - image ROI crop/resize/pad and full round-trip transform;
  - box/mask mapping back to original coordinates.
It does NOT do hierarchy, area, pixel arbitration, persistence or rendering.
"""
from dataclasses import dataclass
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transforms import RoiTransform  # noqa: E402


@dataclass
class Detection:
    class_id: int
    box: list
    score: float
    phrase: str = ""
    mask: np.ndarray | None = None


class BaseBackend:
    def detect(self, model_rgb, prompts, thresholds, chunk=3):
        raise NotImplementedError

    def segment(self, model_rgb, boxes):
        raise NotImplementedError


class RealGroundingSam2Backend(BaseBackend):
    def __init__(self, cfg):
        import torch
        from PIL import Image
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.Image = Image
        self.proc = AutoProcessor.from_pretrained(
            "IDEA-Research/grounding-dino-base", local_files_only=True)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-base", local_files_only=True).to("cuda").eval()
        self.sam = SAM2ImagePredictor(build_sam2(
            cfg["project"]["sam2_cfg"], cfg["project"]["sam2_ckpt"], device="cuda"))
        self.dtype = cfg["gate3"]["segment"].get("dtype", "fp16")
        self.autocast = self.dtype == "fp16"

    def detect(self, model_rgb, prompts, thresholds, chunk=3):
        H, W = model_rgb.shape[:2]
        pil = self.Image.fromarray(model_rgb)
        cids = list(prompts.keys())
        out = []
        for i in range(0, len(cids), chunk):
            part = cids[i:i + chunk]
            txt = [prompts[c] for c in part]
            inputs = self.proc(images=[pil] * len(part), text=txt, return_tensors="pt",
                               padding=True, truncation=True).to("cuda")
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
                for b, sc in zip(r["boxes"].tolist(), r["scores"].tolist()):
                    if sc >= thresholds[c]:
                        out.append(Detection(c, [float(v) for v in b], float(sc)))
        return out

    def segment(self, model_rgb, boxes):
        if not boxes:
            return []
        self.sam.set_image(model_rgb)
        masks = []
        for b in boxes:
            mk, _, _ = self.sam.predict(box=np.asarray(b, np.float32), multimask_output=False)
            masks.append(mk[0] > 0)
        return masks


class MockBackend(BaseBackend):
    """Deterministic synthetic backend for unit/E2E tests."""
    def detect(self, model_rgb, prompts, thresholds, chunk=3):
        H, W = model_rgb.shape[:2]
        self.last_input_wh = [H, W]
        out = []
        for cid in prompts:
            if cid == 1:
                box = [0.10 * W, 0.10 * H, 0.90 * W, 0.90 * H]
            elif cid in (2, 3, 5):
                box = [0.20 * W, 0.20 * H, 0.50 * W, 0.50 * H]
            elif cid == 4:
                box = [0.0, 0.70 * H, W, H]
            else:
                box = [0.55 * W, 0.10 * H, 0.70 * W, 0.25 * H]
            out.append(Detection(cid, box, 0.90))
        return out

    def segment(self, model_rgb, boxes):
        H, W = model_rgb.shape[:2]
        masks = []
        for b in boxes:
            m = np.zeros((H, W), bool)
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            x0, x1 = max(0, x0), min(W, x1); y0, y1 = max(0, y0), min(H, y1)
            m[y0:y1, x0:x1] = True
            masks.append(m)
        return masks


class GroundingSam2Adapter:
    def __init__(self, cfg, backend=None):
        self.cfg = cfg
        self.backend = backend or RealGroundingSam2Backend(cfg)

    @staticmethod
    def join_phrases(phrases):
        return " . ".join([p.strip() for p in phrases if p.strip()]) + " ."

    def detect_roi(self, image_full, roi, class_phrases, thresholds,
                   model_size=1024, chunk=3):
        """GDINO-only ROI detection; boxes are mapped back to full-image coords."""
        H, W = image_full.shape[:2]
        tf = RoiTransform.from_roi(W, H, roi, model_size, pad=False)
        model_img = tf.to_model_image(image_full)
        prompts = {cid: self.join_phrases(phrases) for cid, phrases in class_phrases.items()}
        dets = self.backend.detect(model_img, prompts, thresholds, chunk=chunk)
        recs = []
        for d in dets:
            recs.append({
                "class_id": int(d.class_id),
                "score": float(d.score),
                "phrase": getattr(d, "phrase", ""),
                "box_model": [float(v) for v in d.box],
                "box": tf.box_to_orig(d.box),
                "transform": tf.meta(),
                "model_wh": [tf.new_w, tf.new_h],
                "backend_input_wh": getattr(self.backend, "last_input_wh", None),
            })
        return recs

    def segment_boxes_full(self, image_full, boxes):
        """One SAM2 set_image on the full image, then predict all full-image boxes."""
        if not boxes:
            return []
        return self.backend.segment(image_full, boxes)

    def detect_and_segment_roi(self, image_full, roi, class_phrases, thresholds,
                               model_size=1024, chunk=3):
        """image_full: HxWx3 RGB; roi: [x0,y0,x1,y1] in full coords."""
        H, W = image_full.shape[:2]
        tf = RoiTransform.from_roi(W, H, roi, model_size, pad=False)
        model_img = tf.to_model_image(image_full)
        prompts = {cid: self.join_phrases(phrases) for cid, phrases in class_phrases.items()}
        dets = self.backend.detect(model_img, prompts, thresholds, chunk=chunk)
        boxes_model = [d.box for d in dets]
        masks_model = self.backend.segment(model_img, boxes_model) if dets else []
        recs = []
        for d, mk in zip(dets, masks_model):
            recs.append({
                "class_id": int(d.class_id),
                "score": float(d.score),
                "box_model": [float(v) for v in d.box],
                "box": tf.box_to_orig(d.box),
                "mask": tf.mask_to_orig(mk, (H, W)),
                "transform": tf.meta(),
                "model_wh": [tf.new_w, tf.new_h],
                "backend_input_wh": getattr(self.backend, "last_input_wh", None),
            })
        return recs
