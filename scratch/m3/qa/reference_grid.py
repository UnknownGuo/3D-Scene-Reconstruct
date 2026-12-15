"""Rasterise pre-existing labels for a secondary audit only.

Inputs are historical labels. They may be incomplete, offset or wrong,
include other dates, and do not constitute independent ground truth.
No part of this module feeds a production mesh or the vote pipeline.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from scratch.m3.refine.geometry import grid_data, scene, topdown
from scratch.m3.train_workspace import digest

HISTORY = {
    "building": 1,
    "ground_or_road": 2,
    "vegetation": 3,
    "metal_vehicle": 4,
    "wall": 5,
    "street_furniture": 6,
}
PURPOSE = "audit only, never model input"


def fine_grid(info, masks, subcells):
    if subcells < 1 or subcells > 16 or int(subcells) != subcells:
        raise ValueError("invalid subdivision")
    grid = dict(
        info,
        step=info["step"] / subcells,
        nx=info["nx"] * subcells,
        ny=info["ny"] * subcells,
    )
    m = {
        k: np.repeat(np.repeat(a, subcells, axis=0), subcells, axis=1)
        for k, a in masks.items()
    }
    if any(a.shape != (grid["ny"], grid["nx"]) for a in m.values()):
        raise ValueError("mask mismatch")
    return grid, m


def raster_window(grid, xyz_min, xyz_max):
    start = np.floor(
        (np.asarray(xyz_min[:2]) - [grid["x0"], grid["y0"]]) / grid["step"]
    ).astype(int)
    stop = np.ceil(
        (np.asarray(xyz_max[:2]) - [grid["x0"], grid["y0"]]) / grid["step"]
    ).astype(int)
    start = np.maximum(start - 1, 0)
    stop = np.minimum(stop + 1, [grid["nx"], grid["ny"]])
    if np.any(start >= stop):
        return
    for y in range(start[1], stop[1], 192):
        sl = (slice(y, min(stop[1], y + 192)), slice(start[0], stop[0]))
        yy, xx = np.mgrid[sl]
        xy = np.stack(
            [
                grid["x0"] + (xx + 0.5) * grid["step"],
                grid["y0"] + (yy + 0.5) * grid["step"],
            ],
            axis=-1,
        )
        yield sl, xy


def trace(grid, v, f):
    if (
        v.ndim != 2
        or not len(v)
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.issubdtype(f.dtype, np.integer)
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("invalid mesh")
    lo, hi = v.min(0), v.max(0)
    rt = scene(v, f)
    for sl, xy in raster_window(grid, lo, hi):
        ids, z = topdown(rt, xy, float(hi[2] + 50))
        yield sl, ids, z


def update(z, ids, classes, incoming, material, index):
    if incoming.shape != z.shape or material.shape != z.shape:
        raise ValueError("shape mismatch")
    take = np.isfinite(incoming) & (~np.isfinite(z) | (incoming > z))
    if np.any(material[take] == 0):
        raise ValueError("unassigned source")
    z[take] = incoming[take]
    ids[take] = index
    classes[take] = material[take]


def catalog(names, kind):
    parsed = []
    for name in names:
        if not name.startswith("received_visual_"):
            raise ValueError("unknown source material")
        code = HISTORY[name[len("received_visual_") :]]
        if kind == "buildings" and code != HISTORY["building"]:
            raise ValueError("building label mismatch")
        parsed.append(code)
    return np.asarray(parsed, np.uint8)


def project(path, kind, g):
    meta = path / "reference.json"
    info = json.loads(meta.read_text())
    if info["kind"] != kind or info.get("purpose") != PURPOSE:
        raise ValueError("unknown source")
    shape = (g["ny"], g["nx"])
    z = np.full(shape, np.nan, np.float32)
    obj = np.zeros(shape, np.int32)
    label = np.zeros(shape, np.uint8)
    table = {}
    for i, row in enumerate(info["objects"], 1):
        if "excluded" in row:
            continue
        src = path / row["file"]
        if src.parent.resolve() != path.resolve() or digest(src) != row["sha256"]:
            raise ValueError("invalid source binding")
        mat = catalog(row["materials"], kind)
        with np.load(src) as data:
            v, f, m = data["v"], data["f"], data["material"]
        if (
            len(v) != row["vertices"]
            or len(f) != row["triangles"]
            or m.shape != (len(f),)
            or m.min() < 0
            or m.max() >= len(mat)
        ):
            raise ValueError("invalid source counts")
        for sl, hit, height in trace(g, v, f):
            update(z[sl], obj[sl], label[sl], height, mat[m[hit.clip(min=0)]], i)
        table[str(i)] = {
            k: row[k] for k in ("name", "status", "file", "sha256", "triangles")
        }
        del v, f, m
    if not table or not np.array_equal(np.isfinite(z), obj > 0) or not np.any(obj):
        raise ValueError("empty or unbound first hits")
    return (
        z,
        obj,
        label,
        dict(source_sha=info["sha256"], meta_sha=digest(meta), table=table),
    )


def run(coverage, folder, out, subcells):
    grid, masks = fine_grid(*grid_data(coverage), subcells)
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "grid": grid,
        "subcells": subcells,
        "mask_sha": digest(coverage / "coverage_masks.npz"),
        "purpose": PURPOSE,
        "material_ids": HISTORY,
        "notes": [
            "Historical labels are incomplete and partly automatic. Use for discrepancy reports only.",
            "Subcells inherit the same fixed mask as the parent 2m cell. No fit or offset applied.",
            "Occlusion is resolved within each layer separately, at the highest intersection.",
        ],
    }
    for kind in ["broad", "buildings"]:
        z, obj, label, meta = project(folder / kind, kind, grid)
        p = out / f"{kind}.npz"
        np.savez_compressed(p, z=z, obj=obj, label=label)
        area = grid["step"] ** 2
        counts = {}
        for tag, mask in masks.items():
            hit = mask & (obj > 0)
            counts[tag] = dict(
                hit_m2=float(area * hit.sum()),
                total_m2=float(area * mask.sum()),
                objects=np.unique(obj[hit]).size,
                material_m2={
                    k: float(np.count_nonzero(hit & (label == code)) * area)
                    for k, code in HISTORY.items()
                },
            )
        result[kind] = dict(meta, file=p.name, sha256=digest(p), regions=counts)
        print(
            kind,
            {k: (v["hit_m2"], v["objects"]) for k, v in counts.items()},
            flush=True,
        )
    (out / "audit_grid.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("coverage", "folder", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--subcells", type=int, default=4)
    run(**vars(parser.parse_args()))
