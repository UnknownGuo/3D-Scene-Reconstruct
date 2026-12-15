"""Check sensitivity of the unchanged coarse product to top-view sampling.

Re-use the fixed 0.5 m region masks and tile ordering. Translate all rays
together at every subcell centre. The combined estimate integrates the finer
grid within precisely the same acceptance area. No labels or geometry change.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import zone_summary as zs, patch_extent as ext
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def summarize(counts, cell):
    """One row per phase. Each phase uses the full parent cell area."""
    if (
        counts.ndim != 2
        or counts.shape[1] != 27
        or not counts.size
        or counts.dtype.kind not in "iu"
        or counts.min() < 0
        or not np.isfinite(cell)
        or cell <= 0
        or not np.all(counts.sum(1) == counts[0].sum())
    ):
        raise ValueError("missing phase or negative mass")
    m = counts.reshape(-1, 9, 3)
    if m[:, 0, 1:].any() or m[:, 8, 1:].any() or m[:, 1:8, 0].any():
        raise ValueError("label/evidence mismatch")
    x = dict(
        total=m.sum((1, 2)),
        missing=m[:, 8, 0],
        unknown=m[:, 0, 0],
        observed=m[:, :, 1].sum(1),
        inferred=m[:, :, 2].sum(1),
        classes=m[:, :8].sum(2),
    )
    return {
        key: {k: (getattr(np, func)(v, axis=0) * cell).tolist() for k, v in x.items()}
        for key, func in (("estimate", "mean"), ("min", "min"), ("max", "max"))
    }


def partition(g, reg, config):
    width, _, _ = zs.options(config, g["step"])
    tile = np.full(reg.shape, -1, np.int32)
    tile[(reg & 3) == 3] = 0
    i = 0
    for _, y in zs.axis(g["y0"], g["ny"], g["step"], width)[0]:
        for _, x in zs.axis(g["x0"], g["nx"], g["step"], width)[0]:
            chosen = (reg[y, x] & 3) == 1
            if chosen.any():
                i += 1
                tile[y, x][chosen] = i
    if (
        not np.array_equal(tile >= 0, (reg & 1) > 0)
        or (tile == 0).sum() != ((reg & 3) == 3).sum()
    ):
        raise ValueError("zone omission")
    return tile


def reduce_zones(a):
    return dict(E=a.sum(axis=0), EC=a[0], outside=a[1:].sum(axis=0))


def accumulate(bins, transition, zone, original, class_id, evidence):
    n, p = class_id.shape
    if (
        not n
        or p != bins.shape[1]
        or class_id.shape != evidence.shape
        or zone.shape != (n,)
        or original.shape != (n,)
        or zone.min() < 0
        or zone.max() >= len(bins)
        or class_id.max() > 8
        or original.max() > 8
        or evidence.max() > 2
        or any(
            q.dtype.kind not in "iu" or q.min() < 0
            for q in (zone, original, class_id, evidence)
        )
    ):
        raise ValueError("bad phase coordinates")
    k = zone.astype(np.int64)[:, None]
    packed = (k * p + np.arange(p)) * 27 + 3 * class_id + evidence
    bins += np.bincount(packed.ravel(), minlength=bins.size).reshape(bins.shape)
    change = (k * 9 + original[:, None]) * 9 + class_id
    transition += np.bincount(change.ravel(), minlength=transition.size).reshape(
        transition.shape
    )


def verify_table(z, previous):
    if any(not np.array_equal(z[k], previous[k]) for k in (*zs.KEYS, "classes")):
        raise ValueError("reference grid changed")


def report(bins, changes, base, unit):
    n = bins.shape[1]
    agg = reduce_zones(bins)
    result = {k: summarize(c, unit) for k, c in agg.items()}
    tiles = [summarize(c, unit)["estimate"] for c in bins[1:]]
    if len(tiles) != len(base["periphery_100m"]["records"]):
        raise ValueError("different tiles")
    for name, m in reduce_zones(changes).items():
        now = result[name]
        prev = base["top_m2"][name]
        if n == 1:
            verify_table(now["estimate"], prev)
        pairs = m * unit / n
        for q, field in (
            (pairs.sum(axis=0), now["estimate"]),
            (pairs.sum(axis=1), prev),
        ):
            if not np.array_equal(q, [*field["classes"], field["missing"]]):
                raise ValueError("unmatched marginals")
        now.update(
            centres_to_subcells=pairs.tolist(),
            holes_revealing_faces=float(pairs[8, :8].sum()),
            faces_revealing_holes=float(pairs[:8, 8].sum()),
            class_changes_both_hit=float(pairs[:8, :8].sum() - np.trace(pairs[:8, :8])),
        )
    for i, (q, prev) in enumerate(
        zip(tiles, base["periphery_100m"]["records"], strict=True), 1
    ):
        if n == 1:
            verify_table(q, prev)
        q["unit"] = f"P{i:02}"
        if q["unit"] != prev["unit"] or prev["total"] != q["total"]:
            raise ValueError("tile identity mismatch")
    return dict(zones=result, tiles=tiles)


def run(root, coverage, config, reference, out):
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    data = load_json(reference)
    meta, g, t, reg, lab, ev = zs.verify(root, coverage)
    if (
        data["manifest"] != digest(root / "product/manifest.json")
        or meta["classes"] != data["classes"]
    ):
        raise ValueError("foreign source")
    tile = partition(g, reg, load_json(config))
    flat = np.flatnonzero(tile >= 0)
    zone = tile.ravel()[flat]
    original = lab.ravel()[flat]
    xy = ext.grid.xy_of(flat, g)
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(entry["path"])) != meta["binding"]["mesh"]:
        raise ValueError("mesh drift")
    rt = ext.geo.scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    with np.load(root / "product/faces.npz") as z:
        labels = np.r_[z["label_id"], np.uint8(8)]
        evidence = np.r_[z["evidence_type"], np.uint8(0)]
    results = {}
    for n in (1, 2, 4, 8):
        delta = ext.subpoints(n) * g["step"] if n > 1 else np.zeros((1, 2))
        bins = np.zeros((tile.max() + 1, len(delta), 27), np.int64)
        matrix = np.zeros((len(bins), 9, 9), np.int64)
        width = max(1, 160000 // len(delta))
        for start in range(0, len(flat), width):
            block = slice(start, start + width)
            pts = xy[block, None, :] + delta
            first, _ = ext.geo.topdown(rt, pts.reshape(-1, 2), sky)
            if n == 1 and not np.array_equal(t["face"].ravel()[flat[block]], first):
                raise ValueError("centre identity changed")
            ids = first.reshape(len(pts), -1)
            accumulate(
                bins, matrix, zone[block], original[block], labels[ids], evidence[ids]
            )
        doc = report(bins, matrix, data, g["step"] ** 2)
        doc.update(rays=len(flat) * len(delta), step_m=g["step"] / n)
        results[str(n)] = doc
        print(n, doc["rays"], doc["zones"]["E"]["estimate"], flush=True)
    publish(
        out,
        dict(
            code=digest(Path(__file__)),
            sampling=digest(Path(ext.__file__)),
            config=digest(config),
            reference=digest(reference),
            product=data["manifest"],
            classes=data["classes"],
            results=results,
            note="Unchanged original mesh. Fixed half-metre footprint, labels, evidence and 100 m tiles. For n=1 require identical first faces. For n>1 cast n x n subcell centres excluding original centres. Area is in square metres. Phase extrema represent shifted grids, not statistical uncertainty. Transition matrices: rows original centres, columns subcentres, last class missing. No test images, labels or geometry changes.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage config reference out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
