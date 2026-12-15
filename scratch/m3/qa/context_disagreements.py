"""Locate every mask disagreement for a staged water-to-pavement proposal.

No image, view ID, local file name or coordinate is part of the public report.
The contact sheets are private validation artifacts. No fitting is performed.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scratch.m3.qa import context_patch as patch, class_surface_review as cls
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def component_map(mask, core, face, changed):
    if (
        face.shape != mask.shape
        or np.any(face[mask] < 0)
        or changed.ndim != 1
        or not changed.size
        or changed.dtype.kind not in "iu"
        or len(np.unique(changed)) != len(changed)
    ):
        raise ValueError("invalid overlay")
    keys, names = cls.areas(mask, core)
    ix = face[mask]
    take = np.isin(ix, changed)
    if not np.array_equal(np.unique(ix[take]), np.sort(changed)):
        raise ValueError("unscored proposal")
    mapped = {}
    for i, key in zip(ix[take], keys[take], strict=True):
        if mapped.setdefault(int(i), names[key - 1]) != names[key - 1]:
            raise ValueError("ambiguous source component")
    return mapped


def collect(membership):
    c = Counter(membership)
    if not c or any(not k.startswith(("K", "P")) for k in c):
        raise ValueError("empty or unbound comparison")
    return dict(sorted(c.items()))


def draws(ref, face, hits, pixels, uv_scale, lookup):
    if (
        ref.shape != face.shape
        or hits.shape != face.shape
        or hits.dtype != bool
        or pixels.shape != (len(ref), 2)
        or np.any(face < 0)
        or ref.ndim != 1
        or np.any((ref < 0) | (ref > 7))
        or np.shape(uv_scale) != (2,)
        or np.any(np.asarray(uv_scale) <= 0)
        or not np.isfinite(uv_scale).all()
    ):
        raise ValueError("invalid cast evidence")
    ix = np.flatnonzero(hits & np.isin(face, list(lookup)))
    return np.bincount(ref[ix], minlength=8), [
        dict(
            uv=((pixels[k] + 0.5) * uv_scale).tolist(),
            face=int(face[k]),
            part=lookup[int(face[k])],
        )
        for k in ix
        if ref[k] == 6
    ]


def crop(image, wh, uv, side):
    import cv2

    p = np.asarray(uv) * np.asarray(image.shape[:2][::-1]) / wh
    center = (p.min(0) + p.max(0)) / 2
    span = max(2 * side, float(np.ptp(p, axis=0).max()) * 1.35)
    x, y = np.meshgrid(*([np.arange(side) + 0.5 - side / 2] * 2))
    src = np.stack([x, y], axis=-1) * span / side + center - 0.5
    raw = cv2.remap(
        image,
        src.astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(28, 25, 25),
    )
    marked = raw.copy()
    for px in np.rint((p - center) * side / span + side / 2 - 0.5).astype(int):
        cv2.circle(marked, tuple(px), 1, (15, 120, 255), -1)
    return np.hstack((raw, marked))


def run(root, coverage, source, report, frozen, selection, views, directory, out):
    import cv2

    pr = patch.tv.pr
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    items = pr.evaluation.load(frozen, selection, views, "val")
    b, variants = pr.holdout.load_scene(root)
    baseline = load_json(report)
    info = load_json(source / "patch.json")
    if (
        info != baseline["patch"]
        or info["patch"] != digest(source / "water_to_paving.npz")
        or info["product"] != digest(root / "product/manifest.json")
        or baseline["split"] != "val"
        or len(items) != baseline["n_views"]
        or baseline["baseline"] != digest(root / "val_consistency/consistency.json")
    ):
        raise ValueError("unbound reference")
    with np.load(source / "water_to_paving.npz") as delta:
        changed = delta["source_face"]
        patch.verify_delta(delta, changed, variants["product"][1][changed])
    meta, g, t, reg, labs, ev = patch.cmp.zs.verify(root, coverage)
    lookup = component_map(
        ((reg & 1) > 0) & (labs == 6), (reg & 2) > 0, t["face"], changed
    )
    rt = pr.geometry.scene(b.v, b.f)
    grid, regions = pr.geometry.grid_data(coverage)
    step = baseline["step"]
    records = []
    totals = {k: np.zeros(8, np.int64) for k in pr.ZONES}
    for cam, lab, *_ in pr.holdout.masks(items, views, directory, b.table, "val", None):
        h, w = lab.shape
        y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step]
        pixels = np.column_stack((x.ravel(), y.ravel()))
        rays = pr.holdout.rays_for(pixels, lab.shape, cam)
        f, depth = pr.holdout.cast(rt, rays)
        ok = f >= 0
        xy = rays[ok, :2] + rays[ok, 3:5] * depth[ok, None]
        for zone in pr.ZONES:
            keep = pr.geometry.contains(xy, grid, regions[zone])
            hist, loss = draws(
                lab[y, x].ravel()[ok], f[ok], keep, pixels[ok], cam[-1] / [w, h], lookup
            )
            totals[zone] += hist
            if zone == "E" and loss:
                records.append(dict(gi=cam[0], points=loss))
    for k in pr.ZONES:
        if totals[k].tolist() != baseline["regions"][k]["changed_by_reference"]:
            raise ValueError("replayed counts differ")
    out.mkdir()
    publish(out / "pixels_private.json", dict(records=records))
    plates = {}
    public = []
    side = 320
    for start in range(0, len(records), 8):
        rows = records[start : start + 8]
        sheet = np.full(
            (((len(rows) + 1) // 2) * (side + 24), 4 * side + 8, 3), 27, np.uint8
        )
        for j, s in enumerate(rows):
            ix = start + j + 1
            item = items[s["gi"]]
            points = s["points"]
            im = crop(
                pr.evaluation.photo(item, 2),
                item[0][-1],
                [q["uv"] for q in points],
                side,
            )
            y = (j // 2) * (side + 24)
            x = (j % 2) * (side * 2 + 8)
            sheet[y : y + side, x : x + 2 * side] = im
            cv2.putText(
                sheet,
                f"{ix:02d}    {len(points)}",
                (x + 5, y + side + 18),
                0,
                0.52,
                (222, 222, 222),
                1,
                cv2.LINE_AA,
            )
            public.append(
                dict(
                    ordinal=ix,
                    rays=len(points),
                    faces=len(set(q["face"] for q in points)),
                    parts=collect([q["part"] for q in points]),
                )
            )
        f = out / f"check_{start // 8 + 1}.jpg"
        if not cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(f)
        plates[str(1 + start // 8)] = digest(f)
    allpts = [q for row in records for q in row["points"]]
    result = dict(
        code=digest(Path(__file__)),
        source=digest(report),
        split="val",
        views=len(items),
        records=public,
        plates=plates,
        projection=digest(out / "pixels_private.json"),
        total=len(allpts),
        distinct_faces=len(set(q["face"] for q in allpts)),
        parts=collect([q["part"] for q in allpts]),
        note="All lost agreements. Each is an original 2D prediction of water on a face proposed as hard ground. Counts include repeated views, not area or unique sites.",
    )
    publish(out / "summary.json", result)
    print(len(records), result["total"], result["parts"], result["distinct_faces"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage source report frozen selection views directory out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
