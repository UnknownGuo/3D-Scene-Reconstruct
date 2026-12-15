"""Spatially distributed two-view reference cards, blind to model predictions."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from scratch.m3.qa.landmark_check import load_tracks
from scratch.m3.train_workspace import digest


def spread(xyz, eligible, count):
    indices = np.flatnonzero(eligible)
    if count < 1 or count > len(indices):
        raise ValueError("invalid size")
    points = xyz[indices]
    p = int(np.argmin(((points - np.median(points, axis=0)) ** 2).sum(axis=1)))
    chosen = []
    nearest = np.full(len(points), np.inf)
    for _ in range(count):
        chosen.append(int(indices[p]))
        nearest = np.minimum(nearest, ((points - points[p]) ** 2).sum(axis=1))
        nearest[p] = -1
        p = int(np.argmax(nearest))
    return chosen


def pair(tracks, i, sizes, focals):
    ids = np.flatnonzero(tracks["track"] == i)
    cams = tracks["gi"][ids]
    edge = np.minimum(
        tracks["uv"][ids], np.array([sizes[gi] for gi in cams]) - tracks["uv"][ids]
    ).min(1)
    pts = np.linalg.norm(tracks["center"][ids] - tracks["xyz"][i], axis=1)
    scale = pts / np.array([focals[g] for g in cams])
    margin = (edge * scale / 7).clip(0, 1)
    views = tracks["ray"][ids]
    separation = np.degrees(np.arccos(np.clip(views @ views.T, -1, 1)))
    quality = (
        margin * 0.8
        + np.abs(views[:, 2]) * 0.1
        + (1 - tracks["error_px"][ids] / 4) * 0.1
    )
    score = quality[:, None] + quality[None, :] + 0.5 * np.minimum(separation / 28, 1)
    score[np.tril_indices(len(ids))] = -np.inf
    a, b = np.unravel_index(np.argmax(score), score.shape)
    if quality[a] < quality[b]:
        a, b = b, a
    return [
        dict(gi=int(cams[j]), uv=tracks["uv"][ids[j]].tolist(), mpp=float(scale[j]))
        for j in (a, b)
    ]


def card(image, wh, uv, span, size):
    # A planar size is approximate and used for context only. The central marker is the feature.
    factor = np.asarray(image.shape[:2][::-1]) / np.asarray(wh)
    x, y = np.meshgrid(*([np.arange(size) - 0.5 * (size - 1)] * 2))
    uvmap = (np.stack([x, y], axis=-1) * span / size + np.asarray(uv)) * factor - 0.5
    crop = cv2.remap(
        image,
        uvmap.astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(28, 23, 20),
    )
    c = size // 2
    for color, width in [((0, 0, 0), 3), ((10, 230, 255), 1)]:
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            cv2.line(
                crop, (c + dx * 4, c + dy * 4), (c + dx * 10, c + dy * 10), color, width
            )
    return crop


def run(tracks, grid, frozen, views, out, count, size):
    from common import load_config

    a, info = load_tracks(tracks)
    if info["meta"]["split"] != "val" or info["meta"]["frozen"] != digest(frozen):
        raise ValueError("validation only")
    with frozen.open(encoding="utf-8-sig") as stream:
        names = {
            int(row["global_index"]): row["relative_path"]
            for row in csv.DictReader(stream)
            if row["split"] == "val"
        }
    proof = json.loads((grid / "check.json").read_text())["meta"]
    if proof["landmarks"] != digest(tracks / "landmarks.json") or proof[
        "regions"
    ] != digest(grid / "regions.npz"):
        raise ValueError("region mismatch")
    if not 1 <= count or size < 96:
        raise ValueError("invalid layout")
    with np.load(grid / "regions.npz") as z:
        e, c, l1, l2 = [z[k] for k in ["E", "C", "L1", "L2"]]
    masks = [
        ("L1", e & l1, 1),
        ("L2", e & l2, 1),
        ("C_rest", e & c & ~l1 & ~l2, 2),
        ("outer_rest", e & ~c & ~l1 & ~l2, 2),
    ]
    if not np.array_equal(np.sum([m for _, m, _ in masks], axis=0), e):
        raise ValueError("overlapping strata")
    vinfo = json.loads((views / "views.json").read_text())
    if vinfo["meta"] != info["meta"]:
        raise ValueError("unrelated calibration")
    focal, wh, hashes = {}, {}, {}
    for item in vinfo["views"]:
        gi = item["gi"]
        if gi % 10 != 5 or gi not in names:
            raise ValueError("wrong split")
        p = views / f"{gi}.npz"
        if digest(p) != item["sha"]:
            raise ValueError("changed descriptor")
        with np.load(p) as z:
            wh[gi] = z["wh"]
            focal[gi] = float(np.diag(z["K"])[:2].mean())
        hashes[gi] = item["source"]
    root = Path(load_config()["project"]["photo_root"])
    out.mkdir(exist_ok=False, parents=True)
    rows = []
    jobs = {}
    for tag, mask, multiple in masks:
        for track in spread(a["xyz"], mask, count * multiple):
            choice = pair(a, track, wh, focal)
            for idx, view in enumerate(choice):
                jobs.setdefault(view["gi"], []).append((len(rows), idx, view))
            rows.append(dict(id=len(rows) + 1, region=tag, track=track, pair=choice))
    images = np.empty((len(rows), 2, size, size, 3), np.uint8)
    for gi, work in sorted(jobs.items()):
        path = root / names[gi]
        if digest(path) != hashes[gi]:
            raise ValueError("unbound original")
        img = cv2.imread(
            str(path), cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if img is None:
            raise ValueError("missing original")
        for row, j, view in work:
            context = (14, 26)[j]
            images[row, j] = card(img, wh[gi], view["uv"], context / view["mpp"], size)
    plates = {}
    for start in range(0, len(rows), 24):
        sheet = np.full((6 * (size + 21), 4 * (2 * size + 6), 3), 28, np.uint8)
        for local, row in enumerate(rows[start : start + 24]):
            y, x = (local // 4) * (size + 21), (local % 4) * (2 * size + 6)
            sheet[y : y + size, x : x + size] = images[start + local, 0]
            sheet[y : y + size, x + size + 1 : x + 2 * size + 1] = images[
                start + local, 1
            ]
            cv2.putText(
                sheet,
                f"{row['id']:03d}",
                (x + 3, y + size + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 245, 215),
                1,
                cv2.LINE_AA,
            )
        path = out / f"blind_{start // 24 + 1}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(path)
        plates[path.name] = digest(path)
    meta = dict(
        code=digest(Path(__file__)),
        landmarks=proof["landmarks"],
        plates=plates,
        sampling="Spatial farthest points per stratum, no semantics; NOT prevalence weighted.",
        rows=rows,
    )
    (out / "samples.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        len(rows),
        "checked pairs from",
        len(jobs),
        "validation frames",
        digest(out / "samples.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["tracks", "grid", "frozen", "views", "out"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--size", type=int, default=153)
    cv2.setNumThreads(2)
    run(**vars(p.parse_args()))
