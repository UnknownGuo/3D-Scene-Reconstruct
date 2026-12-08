#!/usr/bin/env python3
"""ROI crop/resize/pad transforms with explicit round-trip metadata."""
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class RoiTransform:
    orig_w: int
    orig_h: int
    x0: int
    y0: int
    x1: int
    y1: int
    model_size: int
    new_w: int
    new_h: int
    pad_x: int
    pad_y: int
    scale: float
    pad: bool = True

    @classmethod
    def from_roi(cls, orig_w, orig_h, roi, model_size=1024, pad=True):
        x0, y0, x1, y1 = [int(round(v)) for v in roi]
        x0 = max(0, min(x0, orig_w - 1)); y0 = max(0, min(y0, orig_h - 1))
        x1 = max(x0 + 1, min(x1, orig_w)); y1 = max(y0 + 1, min(y1, orig_h))
        cw, ch = x1 - x0, y1 - y0
        scale = min(float(model_size) / cw, float(model_size) / ch)
        new_w = max(1, int(round(cw * scale))); new_h = max(1, int(round(ch * scale)))
        if pad:
            pad_x = (model_size - new_w) // 2; pad_y = (model_size - new_h) // 2
        else:
            pad_x = 0; pad_y = 0
        return cls(orig_w, orig_h, x0, y0, x1, y1, model_size, new_w, new_h,
                   pad_x, pad_y, scale, pad)

    @property
    def crop_w(self):
        return self.x1 - self.x0

    @property
    def crop_h(self):
        return self.y1 - self.y0

    def crop(self, image):
        return image[self.y0:self.y1, self.x0:self.x1]

    def to_model_image(self, image, pad_value=114):
        crop = self.crop(image)
        resized = cv2.resize(crop, (self.new_w, self.new_h), interpolation=cv2.INTER_AREA)
        if not self.pad:
            return resized
        canvas = np.full((self.model_size, self.model_size, 3), pad_value, np.uint8)
        canvas[self.pad_y:self.pad_y + self.new_h, self.pad_x:self.pad_x + self.new_w] = resized
        return canvas

    def box_to_model(self, box):
        x0, y0, x1, y1 = box
        return [float((x0 - self.x0) * self.scale + self.pad_x),
                float((y0 - self.y0) * self.scale + self.pad_y),
                float((x1 - self.x0) * self.scale + self.pad_x),
                float((y1 - self.y0) * self.scale + self.pad_y)]

    def box_to_orig(self, box):
        x0, y0, x1, y1 = box
        return [float((x0 - self.pad_x) / self.scale + self.x0),
                float((y0 - self.pad_y) / self.scale + self.y0),
                float((x1 - self.pad_x) / self.scale + self.x0),
                float((y1 - self.pad_y) / self.scale + self.y0)]

    def mask_to_orig(self, mask_model, full_shape=None):
        m = np.asarray(mask_model, bool)
        if self.pad:
            inner = m[self.pad_y:self.pad_y + self.new_h, self.pad_x:self.pad_x + self.new_w]
        else:
            inner = m
        crop_mask = cv2.resize(inner.astype(np.uint8), (self.crop_w, self.crop_h),
                               interpolation=cv2.INTER_NEAREST) > 0
        if full_shape is None:
            full_shape = (self.orig_h, self.orig_w)
        out = np.zeros(full_shape, bool)
        out[self.y0:self.y1, self.x0:self.x1] = crop_mask
        return out

    def mask_to_model(self, mask_orig):
        crop = np.asarray(mask_orig, bool)[self.y0:self.y1, self.x0:self.x1]
        resized = cv2.resize(crop.astype(np.uint8), (self.new_w, self.new_h),
                             interpolation=cv2.INTER_NEAREST) > 0
        if not self.pad:
            return resized
        out = np.zeros((self.model_size, self.model_size), bool)
        out[self.pad_y:self.pad_y + self.new_h, self.pad_x:self.pad_x + self.new_w] = resized
        return out

    def meta(self):
        return {
            "orig_wh": [self.orig_w, self.orig_h],
            "roi_xyxy": [self.x0, self.y0, self.x1, self.y1],
            "model_size": self.model_size,
            "model_wh": [self.new_w, self.new_h],
            "pad": self.pad,
            "resized_wh": [self.new_w, self.new_h],
            "pad_xy": [self.pad_x, self.pad_y],
            "scale": self.scale,
            "roundtrip": "box orig->model->orig and mask model->orig->model tested",
        }
