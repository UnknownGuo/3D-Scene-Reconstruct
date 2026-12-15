"""Window the registered, deduplicated fusion for a higher-resolution core trial."""

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

from scratch.m3.refine import cloud
from scratch.m3.refine.geometry import grid_data
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def window(mask, step, pad_m):
    if (
        mask.ndim != 2
        or mask.dtype != bool
        or not mask.any()
        or not np.isfinite([step, pad_m]).all()
        or step <= 0
        or pad_m < 0
    ):
        raise ValueError("invalid focus window")
    return step * distance_transform_edt(~mask) <= pad_m


def select(data, mat, grid, envelope, zlim, chunk=500000):
    if chunk <= 0:
        raise ValueError("invalid chunk")
    for lo in range(0, len(data), chunk):
        ids = np.flatnonzero(
            cloud.valid(data[lo : lo + chunk], mat, grid, envelope, zlim)
        )
        if len(ids):
            yield ids + lo


def run(parent, coverage, reference, out, pad):
    meta = load_json(parent / "surface.json")
    raw = parent / "surface.ply"
    entry = load_json(reference)["meshes"]["A"]
    grid, masks = grid_data(coverage)
    matrix = np.asarray(meta["matrix"])
    if (
        digest(raw) != meta["sha256"]
        or meta["mask"] != "semantic"
        or meta["hashes"]["coverage_masks.npz"]
        != digest(coverage / "coverage_masks.npz")
        or meta["hashes"]["coverage_summary.json"]
        != digest(coverage / "coverage_summary.json")
        or meta["hashes"][reference.name] != digest(reference)
        or matrix.tolist() != entry["transform"]["matrix"]
        or entry["units"] != "m"
        or meta["voxel_m"] <= 0
    ):
        raise ValueError("unbound parent cloud")
    src = cloud.read_cloud(raw)
    if len(src) != meta["retained"]:
        raise ValueError("source count mismatch")
    area = window(masks["C"], grid["step"], pad)
    ids = list(select(src, matrix, grid, area, meta["z_limits_m"]))
    if not ids:
        raise ValueError("no samples in core window")
    total = sum(map(len, ids))
    out.mkdir(exist_ok=False, parents=True)
    ply = out / "surface.ply"
    with ply.open("xb") as f:
        f.write(cloud.header(total))
        for block in ids:
            src[block].tofile(f)
    loc = out / "source_indices.npy"
    np.save(loc, np.concatenate(ids), allow_pickle=False)
    dst = cloud.read_cloud(ply)
    pos = np.load(loc, mmap_mode="r")
    if not len(dst) == len(pos) == total or not (np.diff(pos) > 0).all():
        raise ValueError("broken source mapping")
    for i in range(0, total, 500000):
        sl = slice(i, i + 500000)
        if not np.array_equal(dst[sl], src[pos[sl]]):
            raise ValueError("altered point, colour or normal")
    publish(
        out / "surface.json",
        dict(
            retained=total,
            sha256=digest(ply),
            voxel_m=meta["voxel_m"],
            source_indices=digest(loc),
            parent_manifest=digest(parent / "surface.json"),
            parent=meta["sha256"],
            coverage=digest(coverage / "coverage_masks.npz"),
            matrix=matrix.tolist(),
            mask="C",
            margin_m=pad,
            z_limits_m=meta["z_limits_m"],
            code=digest(Path(__file__)),
            note="Read-only subset. Retain full-A surface separately. Do not concatenate at window edges.",
        ),
    )
    print(len(src), total, round(total / len(src), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["parent", "coverage", "reference", "out"]:
        ap.add_argument(key, type=Path)
    ap.add_argument("--pad", type=float, required=True)
    run(**vars(ap.parse_args()))
