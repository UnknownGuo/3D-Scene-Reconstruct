"""Localise changes caused by batched fusion for an identical meshing recipe."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scratch.m3.refine.geometry import coords, grid_data, stats
from scratch.m3.train_workspace import digest
from scratch.m3.qa.reference_grid import HISTORY, PURPOSE


def edges(z, limit):
    high = maximum_filter(np.where(np.isfinite(z), z, np.inf), 3)
    low = minimum_filter(np.where(np.isfinite(z), z, -np.inf), 3)
    return (high - low) > limit


def changes(a, b, limit):
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(limit) or limit <= 0:
        raise ValueError("invalid survey")
    valid = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a - b)
    jump = edges(a, limit)
    return valid, delta, jump, valid & (delta > limit)


def labels_at_parent(folder, coverage):
    meta = json.loads((folder / "audit_grid.json").read_text())
    path = folder / meta["broad"]["file"]
    if (
        digest(path) != meta["broad"]["sha256"]
        or meta["purpose"] != PURPOSE
        or digest(coverage / "coverage_masks.npz") != meta["mask_sha"]
        or meta["material_ids"] != HISTORY
    ):
        raise ValueError("inconsistent reference")
    n = meta["subcells"]
    with np.load(path) as a:
        label = a["label"]
        h, w = label.shape
        flat = label.reshape(h // n, n, w // n, n)
        # Every subcell, including those with no reference, has a vote.
        votes = np.stack(
            [(flat == i).sum((1, 3)) for i in range(1 + max(HISTORY.values()))]
        )
        top = votes.argmax(0)
        top[(votes == votes.max(axis=0)).sum(0) > 1] = 0
        return top


def run(directory, reference, coverage, out, limit):
    g, masks = grid_data(coverage)
    info = json.loads((directory / "geometry.json").read_text())
    if info["meta"]["mask_sha256"] != digest(coverage / "coverage_masks.npz"):
        raise ValueError("wrong coverage")

    def load(name):
        p = directory / (name + ".npz")
        entry = info["meshes"][name]
        if entry["grid"] != g or entry["grid_hash"] != digest(p):
            raise ValueError("inconsistent comparison")
        with np.load(p) as data:
            if data["mesh_digest"].item() != entry["mesh_digest"]:
                raise ValueError("wrong mesh")
            return data["height"]

    a, b = map(load, ["direct", "split"])
    valid, delta, jump, big = changes(a, b, limit)
    label = labels_at_parent(reference, coverage)
    catalog = {"unmapped": 0, **HISTORY}
    masksets = {"grid": np.ones_like(a, bool), **masks}
    report = {}
    for k, mask in masksets.items():
        pair = valid & mask
        large = big & mask
        report[k] = dict(
            common=int(pair.sum()),
            direct_missing=int((mask & ~np.isfinite(a) & np.isfinite(b)).sum()),
            split_missing=int((mask & np.isfinite(a) & ~np.isfinite(b)).sum()),
            delta_abs_m=stats(delta[pair]),
            over_limit=int(large.sum()),
            over_limit_near_break=int((large & jump).sum()),
            smooth_samples=int((pair & ~jump).sum()),
            historical_context={
                tag: {
                    "over": int((large & (label == code)).sum()),
                    "pair": int((pair & (label == code)).sum()),
                }
                for tag, code in catalog.items()
            },
        )
    out.mkdir(parents=True, exist_ok=False)
    xy = coords(g)
    names = {v: k for k, v in catalog.items()}
    with (out / "locations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "x",
                "y",
                "direct_z",
                "batched_z",
                "abs_m",
                "break_3x3",
                "E",
                "C",
                "historical_only",
            ]
        )
        for row, col in sorted(zip(*np.where(big)), key=lambda q: -delta[q]):
            idx = (row, col)
            w.writerow(
                [
                    *xy[idx].round(4),
                    a[idx],
                    b[idx],
                    delta[idx],
                    int(jump[idx]),
                    int(masks["E"][idx]),
                    int(masks["C"][idx]),
                    names[label[idx]],
                ]
            )
    result = dict(
        limit_m=limit,
        comparison_hash=digest(directory / "geometry.json"),
        reference_hash=digest(reference / "audit_grid.json"),
        csv_sha256=digest(out / "locations.csv"),
        note="Break = direct height range over limit or missing neighbour in 3x3. Historical classes are context only.",
        regions=report,
    )
    (out / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(report["grid"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["directory", "reference", "coverage", "out"]:
        ap.add_argument(name, type=Path)
    ap.add_argument("--limit", type=float, default=1.0)
    run(**vars(ap.parse_args()))
