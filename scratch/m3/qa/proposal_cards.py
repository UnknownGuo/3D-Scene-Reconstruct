"""Diagnostic cards for inferred additions, using only paired validation views.

The output plates omit the source label and geometry. Selections are fixed
before readings, stratified by proposed class and spaced in 3-D. A paired
reading is a review of visible cases, not an estimate of scene prevalence.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scratch.m3.photo_surface import project
from scratch.m3.qa.blind_samples import card
from scratch.m3.refine import supplement, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation, holdout


def pairs(b, ids, items, opt):
    rt = geometry.scene(b.v, b.f)
    xyz = b.v[b.f[ids]].astype(float)
    pts = xyz.mean(1)
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    data = [[] for i in ids]
    for gi, (cam, _, _) in items.items():
        if gi % 10 != 5:
            raise ValueError("validation views required")
        uv, inside = project(pts, cam)
        ix = np.flatnonzero(inside)
        if not len(ix):
            continue
        vec = pts[ix] - cam[2]
        dist = np.linalg.norm(vec, axis=1)
        unit = vec / dist[:, None]
        cos = abs((normals[ix] * unit).sum(1))
        scale = dist / np.diag(cam[4])[:2].mean()
        margin = np.minimum(uv[ix], cam[-1] - uv[ix]).min(1) * scale
        ok = (
            (margin >= opt["margin"])
            & (cos >= opt["cosine"])
            & (scale <= opt["max_mpp"])
        )
        rays = np.column_stack(
            [np.broadcast_to(cam[2], vec[ok].shape), unit[ok]]
        ).astype("f")
        if not len(rays):
            continue
        hit, _ = holdout.cast(rt, rays)
        for k in np.flatnonzero(ok)[hit == ids[ix[ok]]]:
            i = ix[k]
            data[i].append(
                (
                    dict(gi=gi, uv=uv[i].tolist(), mpp=float(scale[k])),
                    unit[k],
                    float(cos[k] / scale[k]),
                )
            )
    selected = []
    for rows in data:
        best = -1.0
        pair = []
        for j, (a, d, s) in enumerate(rows):
            for c, e, t in rows[j + 1 :]:
                span = float(np.degrees(np.arccos(np.clip(d @ e, -1, 1))))
                if span < opt["degrees"]:
                    continue
                score = min(s, t) + 0.4 * (s + t) + min(span, 40)
                if score > best:
                    pair = [a, c] if s > t else [c, a]
                    best = score
        selected.append(pair)
    return pts, selected


def spaced(xyz, labels, valid, weights, opt):
    if not len(xyz):
        return np.empty(0, int)
    if len(valid) != len(xyz) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("bad sampling weights")
    rng = np.random.default_rng(opt["seed"])
    order = np.argsort(rng.exponential(size=len(xyz)) / weights)
    chosen = []
    counts = Counter()
    for i in order:
        k = int(labels[i])
        if not valid[i] or counts[k] >= opt["per_label"]:
            continue
        if (
            chosen
            and np.linalg.norm(xyz[chosen] - xyz[i], axis=1).min() < opt["spacing"]
        ):
            continue
        counts[k] += 1
        chosen.append(i)
    return rng.permutation(np.asarray(chosen, dtype=int))


def draw(out, items, rows, size=190):
    jobs = {}
    for i, row in enumerate(rows):
        for j, view in enumerate(row["pair"]):
            jobs.setdefault(view["gi"], []).append((i, j, view))
    cards = np.empty((len(rows), 2, size, size, 3), np.uint8)
    for gi, batch in jobs.items():
        image = evaluation.photo(items[gi], 2)
        for i, j, view in batch:
            cards[i, j] = card(
                image, items[gi][0][-1], view["uv"], (10, 24)[j] / view["mpp"], size
            )
    plates = {}
    for start in range(0, len(rows), 20):
        nr = min(5, (len(rows) - start + 3) // 4)
        sheet = np.full((nr * (size + 23), 4 * (2 * size + 8), 3), 27, "u1")
        for j, row in enumerate(rows[start : start + 20]):
            x = (j % 4) * (2 * size + 8)
            y = (j // 4) * (size + 23)
            sheet[y : y + size, x : x + size * 2] = np.concatenate(
                cards[start + j], axis=1
            )
            cv2.putText(
                sheet,
                f"{row['id']:02}",
                (x + 4, y + size + 17),
                0,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
        path = out / f"check_{1 + start // 20}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(path)
        plates[path.name] = digest(path)
    return plates


def run(root, frozen, selection, views, options, out):
    b, variants = holdout.load_scene(root)
    ids, lab = supplement.checked(root, b, variants["product"][0])
    items = evaluation.load(frozen, selection, views, "val")
    opt = load_json(options)
    with np.load(root / "supplement/candidates.npz") as z:
        weights = z["sky_m2"][z["label"] > 0]
    pts, choices = pairs(b, ids, items, opt)
    valid = np.array(list(map(bool, choices)), bool)
    if not np.isfinite(pts).all():
        raise ValueError("bad candidate")
    order = spaced(pts, lab, valid, weights, opt)
    rows = [
        dict(id=i + 1, face=int(ids[q]), pair=choices[q]) for i, q in enumerate(order)
    ]
    out.mkdir(parents=True, exist_ok=False)
    plates = draw(out, items, rows)
    publish(
        out / "samples.json",
        dict(
            code=digest(Path(__file__)),
            options=opt,
            views=digest(views / "views.json"),
            input=digest(root / "supplement/supplement.json"),
            candidates=len(ids),
            visible=int(valid.sum()),
            plates=plates,
            rows=rows,
        ),
    )
    print(
        "samples",
        len(rows),
        "of",
        len(ids),
        "visible",
        valid.sum(),
        "plates",
        len(plates),
        digest(out / "samples.json"),
    )


def score(root, samples, reading, dest):
    if dest.exists():
        raise ValueError("score already exists")
    path = samples / "samples.json"
    study = load_json(path)
    data = load_json(reading)
    codes = data["labels"]
    if (
        study["code"] != digest(Path(__file__))
        or data["samples"] != digest(path)
        or study["input"] != digest(root / "supplement/supplement.json")
        or any(digest(samples / k) != v for k, v in study["plates"].items())
        or len(codes) != len(study["rows"])
        or not set(codes) <= set("1234567?")
    ):
        raise ValueError("reading mismatch")
    b, variants = holdout.load_scene(root)
    ids, lab = supplement.checked(root, b, variants["product"][0])
    by = dict(zip(map(int, ids), map(int, lab)))
    counts = np.zeros((8, 8), int)
    for i, (row, code) in enumerate(zip(study["rows"], codes, strict=True)):
        if row["id"] != i + 1:
            raise ValueError("id drift")
        counts[by[row["face"]], int(code) if code != "?" else 0] += 1
    correct = int(counts.trace())
    unclear = int(counts[:, 0].sum())
    info = dict(
        samples=data["samples"],
        reading=digest(reading),
        proposed_by_reading=counts.tolist(),
        correct=correct,
        unclear=unclear,
        disagreement=len(codes) - correct - unclear,
        note="Paired image readings by a visual agent. Question marks are retained. Not independently surveyed labels.",
    )
    publish(dest, info)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode, args in [
        ("cards", "root frozen selection views options out"),
        ("score", "root samples reading dest"),
    ]:
        p = sub.add_parser(mode)
        for a in args.split():
            p.add_argument(a, type=Path)
    kw = vars(parser.parse_args())
    fn = run if kw.pop("mode") == "cards" else score
    fn(**kw)
