"""Shared CPU-side contract for frozen macro7 IDs, masks and ADE channels."""
import json
from pathlib import Path

import numpy as np

VOCAB = json.loads((Path(__file__).resolve().parents[2] / "configs/scene_vocab_macro7.json").read_text())["classes"]
# These indices are persisted as bits and as ADE channels. Never compact them.
LABELS = ("building", "hard_ground", "woody_vegetation", "grass", "bare_soil", "water", "vehicle")
if (len(VOCAB) != len(LABELS) or
        any(type(c["class_id"]) is not int or c["class_id"] != i or c["label"] != LABELS[i-1]
            or type(c["enabled"]) is not bool for i, c in enumerate(VOCAB, 1))):
    raise ValueError("invalid frozen macro7 vocabulary")


# Full registered frames follow the existing SAM minimum. The low-level
# bitmap API can still exercise small, cropped synthetic inputs.
MIN_MASK_PIXELS = 100


def disabled_channels(classes):
    return [c["class_id"] - 1 for c in classes if not c["enabled"]]


def validate_detections(shape, detections, name=None):
    """The low-level V5 bitmap API accepts legacy ID-only rows. Named frames require both."""
    frame = name or "bitmap"
    if not isinstance(detections, (list, tuple)):
        raise ValueError(f"{frame}: invalid detection list")
    for det in detections:
        cid = det.get("cid") if isinstance(det, dict) else None
        if type(cid) is not int or not 1 <= cid <= len(VOCAB):
            raise ValueError(f"{frame}: invalid macro7 class ID {cid!r}")
        c = VOCAB[cid - 1]
        if (name is not None or "cls" in det) and det.get("cls") != c["label"]:
            raise ValueError(f"{frame}: class mismatch for ID {cid}")
        if not c["enabled"]:
            raise ValueError(f"{frame}: disabled class {c['label']}")
        if "mask" not in det:
            continue
        m = det["mask"]
        if not isinstance(m, dict) or any(type(m.get(k)) is not int for k in "xywh"):
            raise ValueError(f"{frame}: invalid mask dimensions")
        x, y, w, h = (m[k] for k in "xywh")
        if not (0 <= x < x+w <= shape[1] and 0 <= y < y+h <= shape[0]):
            raise ValueError(f"{frame}: invalid mask bounds")
        data = m.get("data")
        pixels = w * h
        length = (pixels + 7) // 8
        if not isinstance(data, str) or len(data) != 2 * length:
            raise ValueError(f"{frame}: invalid packed mask length")
        try:
            packed = bytes.fromhex(data)
        except ValueError as error:
            raise ValueError(f"{frame}: invalid mask hex") from error
        if len(packed) != length or packed[-1] & ((1 << (-pixels % 8)) - 1):
            raise ValueError(f"{frame}: invalid packed mask or padding")
        active = int.from_bytes(packed, "big").bit_count()
        if name is not None and active < MIN_MASK_PIXELS:
            raise ValueError(f"{frame}: mask below minimum_pixels")
        if name is not None and active / (int(shape[0])*int(shape[1])) > area_limit(c):
            raise ValueError(f"{frame}: mask exceeds configured area_cap")
        if "mask_rejection" in det:
            raise ValueError(f"{frame}: rejected mask still present")
        if "px" in m and (type(m["px"]) is not int or m["px"] != active):
            raise ValueError(f"{frame}: wrong mask pixel count")


def validate_ade(p, name):
    if p.ndim != 3 or p.shape[0] != len(VOCAB) or min(p.shape) < 1 or p.dtype != np.uint8:
        raise ValueError(f"{name}: invalid ADE shape or dtype")
    # The producer permits sum <= 1.001 before independent nearest-byte rounding.
    if (p.sum(0) > 255 * 1.001 + len(VOCAB) / 2).any() or p[disabled_channels(VOCAB)].any():
        raise ValueError(f"{name}: invalid ADE probabilities")


def area_limit(entry):
    value = entry.get("area_cap")
    if type(value) not in (int, float) or not 0 < value <= 1:
        raise ValueError("invalid macro7 area_cap")
    return value


def attach_mask(det, mask, quality, shape):
    """Area is measured before cropping, in the registered full image."""
    if mask.shape != tuple(shape) or mask.dtype != np.bool_:
        raise ValueError("unexpected SAM mask shape or dtype")
    cid = det["cid"]
    if type(cid) is not int or not 1 <= cid <= len(VOCAB):
        raise ValueError("unknown macro7 class")
    cap = area_limit(VOCAB[cid-1])
    px = int(np.count_nonzero(mask))
    frame_px = int(mask.size)
    det.pop("mask", None)
    det.pop("mask_rejection", None)
    if not frame_px:
        raise ValueError("empty mask frame")
    if px / frame_px > cap:
        det["mask_rejection"] = dict(reason="area_cap", px=px, frame_px=frame_px, cap=cap)
        return
    if px < MIN_MASK_PIXELS:
        det["mask_rejection"] = dict(reason="minimum_pixels", px=px, frame_px=frame_px)
        return
    y, x = np.where(mask)
    left, top = int(x.min()), int(y.min())
    cut = mask[top:y.max()+1, left:x.max()+1]
    det["mask"] = dict(x=left, y=top, w=cut.shape[1], h=cut.shape[0], q=float(quality), px=px,
                       data=np.packbits(cut).tobytes().hex())
