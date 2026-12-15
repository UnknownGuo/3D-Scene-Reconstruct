"""Select distinct, train-only photographs for recognition and separate internal checks."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from scratch.m3.refine.appearance import bound_image
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import tracks


def partition(views, ids, o):
    """Deterministic local holdback. This does not undo prior train-only detection/association."""
    if len(ids) < o["min_fit_views"] + 1:
        raise ValueError("no check view")
    gi = [views[j]["gi"] for j in ids]
    if len(set(gi)) != len(gi) or any(k % 5 == 0 for k in gi):
        raise ValueError("duplicate or held-out frame")
    n = min(
        len(ids) - o["min_fit_views"], max(1, round(len(ids) * o["check_fraction"]))
    )
    ranked = sorted(
        ids, key=lambda j: sha256(f"{o['seed']}:{views[j]['gi']}".encode()).digest()
    )
    return sorted(ranked[n:]), sorted(ranked[:n])


def select(views, ids, n, opts):
    """Prefer high resolution oblique views. Do not fill quota with a single direction."""
    selected = []
    a = np.asarray([views[j]["unit"] for j in ids])
    quality = np.array(
        [
            np.sqrt(views[j]["pixels"])
            * views[j]["p_sam"]
            * (0.5 + 0.5 * views[j]["vehicle_hits"] / views[j]["ray_count"])
            for j in ids
        ]
    )
    quality *= 1 - 0.37 * np.clip((abs(a[:, 2]) - 0.7) / 0.3, 0, 1)
    for i in range(min(n, len(ids))):
        q = quality.copy()
        if selected:
            distance = np.degrees(
                np.arccos(np.clip((a @ a[selected].T).max(1), -1.0, 1.0))
            )
            q *= 0.15 + 0.85 * np.minimum(distance / opts["diversity_knee_deg"], 1)
            q[selected] = -np.inf
        selected.append(int(np.argmax(q)))
    return [ids[j] for j in selected]


def crop(img, info, opts):
    xy, scale = info["xy"], info["scale"]
    lo = xy.min(0) - 0.5 * scale
    hi = xy.max(0) + 0.5 * scale
    pad = max(hi - lo) * opts["margin_fraction"]
    x, y = np.maximum(0, np.floor(lo - pad)).astype(int)
    u, v = np.minimum(img.shape[1::-1], np.ceil(hi + pad)).astype(int)
    window = img[y:v, x:u].copy()
    xy = np.floor(info["xy"] - [x, y]).astype(int)
    mask = np.zeros(window.shape[:2], np.uint8)
    mask[xy[:, 1], xy[:, 0]] = 1
    h = int(np.ceil(max(scale)))
    mask = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * h + 1, 2 * h + 1))
    )
    a = cv2.GaussianBlur(mask.astype("f"), (0, 0), h * 0.45)
    q = (opts["bg_alpha"] + (1 - opts["bg_alpha"]) * a)[..., None]
    rgb = np.rint(139 * (1.0 - q) + q * window).astype(np.uint8)
    return rgb, [int(x), int(y), int(u), int(v)]


def run(root, selection, options, out):
    from common import load_config

    photos = Path(load_config()["project"]["photo_root"])
    o = load_json(options)
    path = root / "vehicle/tracks.json"
    m = load_json(path)
    cams, poses, seg = tracks.table_for(root, selection)
    marker = seg / "index.json"
    index = load_json(marker)
    if (
        m["code"] != digest(Path(tracks.__file__))
        or m["table"] != digest(selection)
        or m["poses"] != poses
        or digest(marker) != m["binding"]["frame_index"]
        or m["split"] != "train"
    ):
        raise ValueError("unbound tracks")
    by_frame = defaultdict(list)
    plan = []
    views = m["views"]
    for tr in m["tracks"]:
        fit, check = partition(views, tr["views"], o)
        own = dict(track=tr["track"], fit=fit, check=check, images=[])
        plan.append(own)
        for part, ids, n in [
            ("fit", fit, o["max_foreground_views"]),
            ("check", check, o["max_check_views"]),
        ]:
            for j in select(views, ids, n, o):
                v = views[j]
                row = dict(
                    index=j,
                    task=part,
                    gi=v["gi"],
                    box_id=v["box_id"],
                    track=tr["track"],
                )
                own["images"].append(row)
                by_frame[v["gi"]].append(row)
    out.mkdir(exist_ok=False, parents=True)
    for k, (gi, entries) in enumerate(sorted(by_frame.items()), 1):
        cam = cams[gi]
        info = {
            j: q
            for j, q, status in tracks.masks(cam, seg, index, m["options"])
            if q is not None
        }
        photo = bound_image(photos, seg, index["receipts"], cam, 1)
        for e in entries:
            j = e["index"]
            q = info[e["box_id"]]
            if not np.array_equal(q["hull"], views[j]["hull"]):
                raise ValueError("source silhouette changed")
            img, bbox = crop(photo, q, o)
            dst = out / f"t{e['track']:04d}_g{gi}.png"
            if not cv2.imwrite(str(dst), img):
                raise OSError("cannot write photo")
            e.update(file=dst.name, sha256=digest(dst), crop=bbox)
        del photo
        if k % 50 == 0:
            print(k, len(by_frame))
    summary = dict(
        tracks=len(plan),
        frames=len(by_frame),
        images=sum(len(x) for x in by_frame.values()),
    )
    publish(
        out / "plan.json",
        dict(
            summary=summary,
            tracks=digest(path),
            code=digest(Path(__file__)),
            split="train",
            options=o,
            objects=plan,
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
