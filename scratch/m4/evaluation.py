"""Evaluation cameras and receipts. No model construction may consume these images."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from scratch.m3.photo_surface import cameras
from scratch.m3.qa import heldout_views
from scratch.m3.rf.solve import load_json
from scratch.m3.train_workspace import digest


def load(frozen, selection, views, split, lock=None, expected=None):
    from common import load_config

    project = load_config()["project"]
    photos = Path(project["photo_root"]).resolve()
    pose = Path(project["stage1_sem"]) / "gate3/poses_local.json"
    poses = load_json(pose)["A"]
    rows = heldout_views.select(frozen, selection, poses, split, lock, expected)
    info = load_json(views / "views.json")
    meta = info["meta"]
    marker = views / "binding.json"
    if (
        not rows
        or meta != load_json(marker)
        or meta["frozen"] != digest(frozen)
        or meta["selection"] != digest(selection)
        or meta["poses"] != digest(pose)
        or meta["code"] != digest(Path(heldout_views.__file__))
        or meta["split"] != split
        or meta["expected_lock"] != expected
        or meta["indices"] != [int(x["global_index"]) for x in rows]
        or len(info["views"]) != len(rows)
    ):
        raise ValueError("unbound evaluation manifest")
    items = {}
    code = digest(marker)
    for receipt, cam in zip(info["views"], cameras(rows, poses, split), strict=True):
        gi, name, *_ = cam
        p = (photos / name).resolve()
        if (
            not p.is_relative_to(photos)
            or receipt["gi"] != gi
            or receipt["binding"] != code
            or gi in items
            or receipt != load_json(views / f"{gi}.json")
        ):
            raise ValueError("wrong evaluation receipt")
        items[gi] = cam, p, receipt["source"]
    return items


def photo(item, reduction=1, gray=False):
    cam, p, sha = item
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("changed photo")
    mode = {
        1: cv2.IMREAD_COLOR,
        2: cv2.IMREAD_REDUCED_COLOR_2,
        4: cv2.IMREAD_REDUCED_COLOR_4,
    }[reduction]
    if gray:
        mode = {
            1: cv2.IMREAD_GRAYSCALE,
            2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
            4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
        }[reduction]
    img = cv2.imdecode(
        np.frombuffer(raw, np.uint8), mode | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if img is None or not np.array_equal(
        img.shape[:2][::-1], (cam[-1] + reduction - 1) // reduction
    ):
        raise ValueError("bad evaluation image")
    return img


def arguments(parser):
    for k in ("frozen", "selection", "views", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--expected")
