"""Count training depth-map support in fixed horizontal cells, before fusion.

Counts refer to distinct reference frames. Different measurements in one
column may be at different heights or share donor photos. No point is added.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3 import dense
from scratch.m3.qa import view_support
from scratch.m3.qa.surface_audit import region_codes, REGIONS
from scratch.m3.refine import geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest, check_queue


def frozen(ws, inputs, origin):
    d = load_json(ws / "train_workspace.json")
    names = check_queue(inputs, d["key"])
    if (
        not names
        or len(names) > 65535
        or len(names) != d["references"]
        or d["input_csv"] != digest(inputs / (d["key"] + ".csv"))
        or d["donor_pool"] != "train only"
    ):
        raise ValueError("foreign depth set")
    for file in ("sparse/images.bin", "sparse/cameras.bin", "sparse/points3D.bin"):
        if digest(ws / file) != d["sha256"][file]:
            raise ValueError("modified dense model")
    poses = view_support.read_poses(ws)
    if set(poses) != set(names):
        raise ValueError("misaligned camera set")
    mat = np.asarray(
        load_json(origin)["meshes"]["A"]["transform"]["matrix"], dtype=float
    )
    if (
        mat.shape != (4, 4)
        or not np.isfinite(mat).all()
        or not np.allclose(mat[3], [0, 0, 0, 1])
        or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), rtol=0, atol=1e-7)
        or np.linalg.det(mat[:3, :3]) <= 0
    ):
        raise ValueError("invalid coordinate change")
    receipts = view_support.inventory(ws, names)
    return names, poses, mat, receipts


def maps(ws, nm, pose, rec):
    dp, nor, w, h, ds, ns = dense.pair(ws, nm, "geometric")
    if (
        (w, h) != tuple(pose[3])
        or [w, h] != [int(rec[k]) for k in ("width", "height")]
        or digest(dp) != rec["depth_sha256"]
        or digest(nor) != rec["normal_sha256"]
    ):
        raise ValueError("changed geometric measurements")
    d = np.memmap(dp, mode="r", dtype="<f4", offset=ds, shape=(h, w))
    n = np.memmap(nor, mode="r", dtype="<f4", offset=ns, shape=(3, h, w))
    return d, n


def good(d, n):
    norm = np.einsum("ijk,ijk->jk", n, n)
    if not np.isfinite(d).all() or not np.isfinite(norm).all():
        raise ValueError("nonfinite dense map")
    return (d > 0) & (norm > 0.9**2) & (norm < 1.1**2)


def mark(mask, grid, zlim, xyz):
    col = np.floor((xyz[:, 0] - grid["x0"]) / grid["step"]).astype(np.int64)
    row = np.floor((xyz[:, 1] - grid["y0"]) / grid["step"]).astype(np.int64)
    ok = (
        (col >= 0)
        & (row >= 0)
        & (col < grid["nx"])
        & (row < grid["ny"])
        & (xyz[:, 2] >= zlim[0])
        & (xyz[:, 2] <= zlim[1])
    )
    mask[row[ok], col[ok]] = True
    return int(ok.sum())


def one_frame(seen, grid, zlim, mat, pose, d, n, stripe=128):
    if (
        seen.dtype != np.bool_
        or seen.shape != (grid["ny"], grid["nx"])
        or d.ndim != 2
        or n.shape != (3, *d.shape)
        or d.shape[::-1] != tuple(pose[3])
        or stripe < 1
    ):
        raise ValueError("frame grid dimensions")
    seen.fill(False)
    total = 0
    retained = 0
    for start in range(0, len(d), stripe):
        sub = d[start : start + stripe]
        y, x = np.nonzero(good(sub, n[:, start : start + stripe]))
        if not len(y):
            continue
        xyz = view_support.backproject(x, y + start, sub[y, x], mat, pose)
        total += len(y)
        retained += mark(seen, grid, zlim, xyz)
    return total, retained


def tally(count, reg, cell, limit):
    result = {}
    for key in ("E", "EC", "outside", "semantic", "geometry_only"):
        x = count[np.isin(reg, REGIONS[key])]
        result[key] = dict(
            total=float(x.size * cell),
            none=float((x == 0).sum() * cell),
            few=float(((x > 0) & (x < limit)).sum() * cell),
            multiple=float((x >= limit).sum() * cell),
            views=geometry.stats(x),
        )
    for key in ("total", "none", "few", "multiple"):
        for a, b in [("EC", "outside"), ("semantic", "geometry_only")]:
            if not np.isclose(
                result["E"][key], result[a][key] + result[b][key], rtol=0, atol=1e-6
            ):
                raise ValueError("inconsistent area partitions")
    return result


def options(cfg):
    q = cfg["z_limits_m"]
    if (
        len(q) != 2
        or not np.isfinite(q).all()
        or q[0] >= q[1]
        or type(cfg["min_views"]) is not int
        or cfg["min_views"] < 2
        or type(cfg["subcells"]) is not int
        or not 1 <= cfg["subcells"] <= 16
    ):
        raise ValueError("invalid measurement settings")
    return q


def run(ws, inputs, coverage, origin, config, out):
    if out.exists():
        raise FileExistsError(out)
    cfg = load_json(config)
    lim = options(cfg)
    source = dict(
        workspace=digest(ws / "train_workspace.json"),
        inventory=digest(ws / "inventory.json"),
        origin=digest(origin),
        coverage=digest(coverage / "coverage_masks.npz"),
        extent=digest(coverage / "coverage_summary.json"),
        config=digest(config),
    )
    names, poses, mat, receipts = frozen(ws, inputs, origin)
    g, m = geometry.grid_data(coverage)
    grid = terrain_grid.subgrid(g, cfg["subcells"])
    reg = region_codes(g, m, grid)
    counts = np.zeros(reg.shape, dtype="u2")
    mask = np.zeros(reg.shape, dtype=bool)
    all_pixels = inside = incidences = 0
    for i, nm in enumerate(names, 1):
        p = poses[nm]
        rec = receipts[nm]
        d, n = maps(ws, nm, p, rec)
        a, b = one_frame(mask, grid, lim, mat, p, d, n)
        if not a or a != int(rec["paired_pixels"]):
            raise ValueError("inventory count changed")
        all_pixels += a
        inside += b
        incidences += int(mask.sum())
        counts += mask
        del d, n
        if i % 50 == 0:
            print("depth footprints", i, flush=True)
    if (
        int(counts.sum()) != incidences
        or counts.max() > len(names)
        or not 0 < incidences <= inside <= all_pixels
    ):
        raise ValueError("inconsistent frame-cell observations")
    summary = tally(counts, reg, grid["step"] ** 2, cfg["min_views"])
    out.mkdir(parents=True)
    fname = out / "frames.npz"
    np.savez_compressed(fname, count=counts)
    with np.load(fname, allow_pickle=False) as z:
        if not np.array_equal(z["count"], counts):
            raise ValueError("write mismatch")
    data = dict(
        code=digest(Path(__file__)),
        projection=digest(Path(view_support.__file__)),
        binding=source,
        grid=grid,
        frames=len(names),
        matrix=mat.tolist(),
        pairs=all_pixels,
        in_grid_and_z=inside,
        frame_cells=incidences,
        config=cfg,
        sha256=digest(fname),
        areas_m2=summary,
        note="Training geometric depths with paired unit normals. Count one reference image per XY column within the local Z band. Not the number of independent photos, not support for a particular height or a classification.",
    )
    publish(out / "columns.json", data)
    print(summary, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("ws", "inputs", "coverage", "origin", "config", "out"):
        ap.add_argument(key, type=Path)
    run(**vars(ap.parse_args()))
