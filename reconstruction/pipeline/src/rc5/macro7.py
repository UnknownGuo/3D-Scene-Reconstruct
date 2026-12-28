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
        if "px" in m and (type(m["px"]) is not int or m["px"] != int.from_bytes(packed, "big").bit_count()):
            raise ValueError(f"{frame}: wrong mask pixel count")


def validate_ade(p, name):
    if p.ndim != 3 or p.shape[0] != len(VOCAB) or min(p.shape) < 1 or p.dtype != np.uint8:
        raise ValueError(f"{name}: invalid ADE shape or dtype")
    # The producer permits sum <= 1.001 before independent nearest-byte rounding.
    if (p.sum(0) > 255 * 1.001 + len(VOCAB) / 2).any() or p[disabled_channels(VOCAB)].any():
        raise ValueError(f"{name}: invalid ADE probabilities")
