"""Inspect sampled model proposals on validation photos, including support failures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import cv2

from scratch.m3.photo_surface import cameras, project
from scratch.m3.qa.blind_samples import card, spread
from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine.canopy import load
from scratch.m3.refine.geometry import scene
from scratch.m3.train_workspace import digest


def visible(rt, pts, normal, cams, limit=2):
    choices = [[] for _ in pts]
    for cam in cams:
        uv, in_frame = project(pts, cam)
        j = np.flatnonzero(in_frame)
        if not len(j):
            continue
        view = cam[2] - pts[j]
        ray = np.column_stack((pts[j], view)).astype(np.float32)
        blocked = rt.test_occlusions(ray, tnear=1e-4, tfar=0.99999, nthreads=2).numpy()
        length = np.linalg.norm(view, axis=1)
        unit = view / length[:, None]
        cosine = abs(np.sum(unit * normal[j], axis=1))
        scale = length / cam[4][0, 0]
        margin = np.minimum(uv[j], cam[-1] - uv[j]).min(axis=1) * scale
        for q in np.flatnonzero((~blocked) & (cosine > 0.20) & (margin > 1.5)):
            i = j[q]
            score = cosine[q] * min(1.0, margin[q] / 6) / scale[q]
            choices[i].append((score, cam[0], uv[i], unit[q], scale[q]))
    output = []
    for options in choices:
        selected = []
        for item in sorted(options, reverse=True, key=lambda x: x[0]):
            if all(item[3] @ q[3] < np.cos(np.deg2rad(12)) for q in selected):
                selected.append(item)
            if len(selected) == limit:
                break
        output.append(
            [dict(gi=k[1], uv=k[2].tolist(), mpp=float(k[4])) for k in selected]
        )
    return output


def choose(v, f, subsets, count):
    groups, ids = [], []
    for name, m in subsets.items():
        valid = np.flatnonzero(m)
        if not len(valid):
            continue
        xy = v[f[valid]].mean(axis=1)
        pick = spread(xy, np.ones(len(xy), bool), min(count, len(xy)))
        groups.extend([name] * len(pick))
        ids.extend(valid[pick].tolist())
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("overlapping or empty sample")
    return groups, np.array(ids)


def panels(folder, cams, root, points, side=143, columns=5, rows=5):
    jobs = {}
    lookup = {key: (name, wh) for key, name, *_, wh in cams}
    for i, r in enumerate(points):
        for j, item in enumerate(r["views"]):
            jobs.setdefault(item["gi"], []).append((i, j, item))
    boards = np.full((len(points), 2, side, side, 3), 57, np.uint8)
    checks = {}
    for gi, items in sorted(jobs.items()):
        name, wh = lookup[gi]
        path = root / name
        image = cv2.imread(
            str(path), cv2.IMREAD_REDUCED_COLOR_4 | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if image is None or not np.array_equal(image.shape[:2][::-1], (wh + 3) // 4):
            raise ValueError("wrong dimensions")
        checks[str(gi)] = digest(path)
        for i, j, item in items:
            boards[i, j] = card(
                image, wh, item["uv"], (14.0, 24.0)[j] / item["mpp"], side
            )
    count = columns * rows
    files = {}
    for start in range(0, len(boards), count):
        h, w = side + 19, 2 * side + 4
        canvas = np.full((rows * h, columns * w, 3), 22, np.uint8)
        for n, views in enumerate(boards[start : start + count]):
            y = n // columns * h
            x = n % columns * w
            for j, patch in enumerate(views):
                c = x + j * (side + 1)
                canvas[y : y + side, c : c + side] = patch
            cv2.putText(
                canvas,
                str(n + start + 1),
                (x + 4, y + side + 14),
                0,
                0.47,
                (240, 248, 250),
                1,
                cv2.LINE_AA,
            )
        target = folder / f"views_{start // count + 1}.jpg"
        if not cv2.imwrite(str(target), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("output failed")
        files[target.name] = digest(target)
    return checks, files


def run(manifest, folder, terrain, crown, selection, out, count):
    from common import load_config

    cfg = load_config()["project"]
    poses = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    policy = json.loads(selection.read_text())["tables"]["A_val"]
    table = selection.with_name("A_val.csv")
    if digest(table) != policy["sha256"]:
        raise ValueError("wrong validation split")
    with table.open() as stream:
        cams = list(
            cameras(
                list(csv.DictReader(stream)), json.loads(poses.read_text())["A"], "val"
            )
        )
    if len(cams) != policy["rows"]:
        raise ValueError("incomplete views")
    b = read(manifest, folder)
    a = load(crown, terrain, b)
    groups, ids = choose(
        b.v,
        b.f,
        dict(mixed=a["contextual"], seed=a["inferred"] & ~a["contextual"]),
        count,
    )
    tri = b.v[b.f[ids]].astype(float)
    x = tri.mean(axis=1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    options = visible(scene(b.v, b.f), x, n, cams)
    records = [
        dict(
            sample=j + 1,
            group=g,
            face=int(k),
            xyz=x[j].tolist(),
            before=int(b.data["label_id"][k]),
            after=int(a["label_id"][k]),
            views=options[j],
        )
        for j, (g, k) in enumerate(zip(groups, ids))
    ]
    out.mkdir(exist_ok=False, parents=True)
    image_hashes, plates = panels(out, cams, Path(cfg["photo_root"]), records)
    info = dict(
        binding=b.binding,
        crown=digest(crown / "canopy.json"),
        selection=digest(table),
        poses=digest(poses),
        code=digest(Path(__file__)),
        images=image_hashes,
        boards=plates,
        samples=records,
    )
    (out / "samples.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(out, len(records), np.bincount([len(v) for v in options], minlength=3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["manifest", "folder", "terrain", "crown", "selection", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--count", type=int, default=25)
    cv2.setNumThreads(2)
    run(**vars(p.parse_args()))
