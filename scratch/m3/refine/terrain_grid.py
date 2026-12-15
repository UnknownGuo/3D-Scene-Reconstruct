"""Local ground support from observed low, nearly level surfaces.

Every cell records its measured top separately. The surface below canopy is
an estimate with support and uncertainty, never another observed layer.
"""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial import cKDTree

from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine.geometry import grid_data, scene, stats, topdown
from scratch.m3.train_workspace import digest


def subgrid(g, n):
    if not isinstance(n, int) or n < 1 or n > 16:
        raise ValueError("invalid grid")
    return dict(g, nx=g["nx"] * n, ny=g["ny"] * n, step=g["step"] / n)


def xy_of(flat, g):
    y, x = np.divmod(flat, g["nx"])
    return np.column_stack(
        (g["x0"] + (x + 0.5) * g["step"], g["y0"] + (y + 0.5) * g["step"])
    )


def locations(xy, g):
    idx = np.floor((xy - [g["x0"], g["y0"]]) / g["step"]).astype(int)
    ok = ((idx >= 0) & (idx < [g["nx"], g["ny"]])).all(axis=1)
    return idx[:, 1].clip(0, g["ny"] - 1), idx[:, 0].clip(0, g["nx"] - 1), ok


def survey(v, f, g):
    s = scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    shape = g["ny"], g["nx"]
    faces = np.full(shape, -1, np.int32)
    z = np.full(shape, np.nan, np.float32)
    up = np.full(shape, np.nan, np.float32)
    for start in range(0, z.size, 160000):
        sl = slice(start, min(start + 160000, z.size))
        pts = xy_of(np.arange(sl.start, sl.stop), g)
        ids, levels = topdown(s, pts, sky)
        z.ravel()[sl] = levels
        faces.ravel()[sl] = ids
        valid = ids >= 0
        tri = v[f[ids[valid]]].astype(float)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        up.ravel()[sl][valid] = abs(n[:, 2]) / np.linalg.norm(n, axis=1)
    if (
        not np.array_equal(faces >= 0, np.isfinite(z))
        or not np.isfinite(up[faces >= 0]).all()
    ):
        raise ValueError("inconsistent hits")
    return faces, z, up


def ground_seeds(z, up, faces, data, opts):
    use = faces.clip(min=0)
    dz = z - data["local_ground_z"][use]
    return (
        (faces >= 0)
        & np.isin(data["label_id"][use], [2, 4, 5])
        & (data["evidence_type"][use] == 1)
        & (up >= opts["min_ground_up"])
        & (dz >= opts["min_offset_m"])
        & (dz <= opts["max_offset_m"])
    )


def medians(z, support, n):
    if z.shape != support.shape or n < 1 or any(k % n for k in z.shape):
        raise ValueError("seed grouping mismatch")
    h, w = z.shape
    a = np.where(support, z, np.nan).reshape(h // n, n, w // n, n)
    a = a.transpose(0, 2, 1, 3).reshape(h // n, w // n, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(a, axis=2)


def interpolate(positions, values, targets, opts):
    k = int(opts["neighbors"])
    minimum = opts["min_supported_cells"]
    if (
        k < minimum
        or minimum < 3
        or not len(positions)
        or len(values) != len(positions)
        or not np.isfinite(positions).all()
        or not np.isfinite(values).all()
        or not np.isfinite(targets).all()
        or not 0 < opts["max_angle_gap_deg"] < 360
    ):
        raise ValueError("invalid ground interpolation")
    tree = cKDTree(positions)
    k = min(k, len(positions))
    out = np.full(len(targets), np.nan, np.float32)
    nearest = np.full_like(out, np.nan)
    spread = np.full_like(out, np.nan)
    count = np.zeros(len(out), np.int32)
    if k < minimum:
        return out, nearest, spread, count
    for start in range(0, len(targets), 40000):
        s = slice(start, start + 40000)
        pts = targets[s]
        dist, ids = tree.query(pts, k=k, workers=2)
        neighbors = positions[ids] - pts[:, None, :]
        take = dist <= opts["search_m"]
        zs = values[ids]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mid = np.nanmedian(np.where(take, zs, np.nan), axis=1)
        take &= np.abs(zs - mid[:, None]) <= opts["robust_spread_m"]
        angle = np.arctan2(neighbors[:, :, 1], neighbors[:, :, 0])
        ordered = np.sort(np.where(take, angle, np.inf), axis=1)
        n = take.sum(axis=1)
        angle0 = np.where(n > 0, ordered[:, 0], 0.0)
        ordered = np.where(np.isfinite(ordered), ordered, angle0[:, None] + 2 * np.pi)
        gap = np.diff(np.column_stack((ordered, angle0 + 2 * np.pi)), axis=1).max(
            axis=1
        )
        dmin = np.where(take, dist, np.inf).min(1)
        ok = (
            (n >= minimum)
            & (dmin <= opts["max_nearest_m"])
            & (gap <= np.radians(opts["max_angle_gap_deg"]))
        )
        weight = take / (0.25 + dist**2)
        weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-15)
        level = (weight * zs).sum(axis=1)
        out[s][ok] = level[ok]
        nearest[s][ok] = dmin[ok]
        spread[s][ok] = np.sqrt((weight * (zs - level[:, None]) ** 2).sum(axis=1))[ok]
        count[s] = n
    return out, nearest, spread, count


def build(faces, z, up, data, g, opts):
    seeds = ground_seeds(z, up, faces, data, opts)
    zc = medians(z, seeds, opts["subcells"])
    j = np.flatnonzero(np.isfinite(zc))
    if len(j) < 2 * opts["min_supported_cells"]:
        raise ValueError("too few pavement or ground cells")
    anchors = xy_of(j, g)
    values = zc.ravel()[j]
    rng = np.random.default_rng(opts["seed"])
    hold = np.zeros(len(j), bool)
    hold[rng.permutation(len(j))[:: opts["holdout_step"]]] = True
    estimate = interpolate(anchors[~hold], values[~hold], anchors[hold], opts)[0]
    err = estimate - values[hold]
    summary = dict(
        source_cells=len(j),
        sample_pixels=int(seeds.sum()),
        withheld=int(hold.sum()),
        predicted=int(np.isfinite(estimate).sum()),
        abs_diff_m=stats(abs(err[np.isfinite(err)])),
        note="Withhold grid cells, not photos. Does not establish under-canopy ground truth.",
    )
    fine = subgrid(g, opts["subcells"])
    indices = np.flatnonzero(faces >= 0)
    fields = interpolate(anchors, values, xy_of(indices, fine), opts)
    out = dict(face=faces, top=z, up=up, observed_ground=seeds)
    for key, x in zip(("terrain", "nearest", "spread", "support"), fields):
        a = np.full(z.shape, np.nan if x.dtype.kind == "f" else 0, dtype=x.dtype)
        a.ravel()[indices] = x
        out[key] = a
    return out, summary


def run(manifest, folder, coverage, options, out):
    opts = json.loads(options.read_text())
    scene_data = read(manifest, folder)
    g, m = grid_data(coverage)
    grid = subgrid(g, opts["subcells"])
    faces, z, nz = survey(scene_data.v, scene_data.f, grid)
    arrays, summary = build(faces, z, nz, scene_data.data, g, opts)
    regions = {}
    for name, mask in m.items():
        fine = mask.repeat(opts["subcells"], axis=0).repeat(opts["subcells"], axis=1)
        hit = fine & (faces >= 0)
        reliable = hit & np.isfinite(arrays["terrain"])
        regions[name] = dict(
            total=int(fine.sum()),
            surface=int(hit.sum()),
            ground_supported=int(reliable.sum()),
            low_samples=int((fine & arrays["observed_ground"]).sum()),
        )
    out.mkdir(exist_ok=False, parents=True)
    p = out / "survey.npz"
    np.savez_compressed(p, **arrays)
    receipt = dict(
        grid=grid,
        parameters=opts,
        code=digest(Path(__file__)),
        binding=scene_data.binding,
        coverage=digest(coverage / "coverage_masks.npz"),
        validation=summary,
        regions=regions,
        sha256=digest(p),
    )
    (out / "survey.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print(summary, flush=True)
    print("C", regions["C"], "E", regions["E"], flush=True)


def load_survey(directory, bundle):
    info = json.loads((directory / "survey.json").read_text())
    p = directory / "survey.npz"
    if info["binding"] != bundle.binding or info["sha256"] != digest(p):
        raise ValueError("unbound terrain")
    g = info["grid"]
    with np.load(p) as arrays:
        data = dict(arrays)
    face = data["face"]
    if (
        any(v.shape != (g["ny"], g["nx"]) for v in data.values())
        or face.min() < -1
        or face.max() >= len(bundle.f)
        or not np.array_equal(face >= 0, np.isfinite(data["top"]))
    ):
        raise ValueError("terrain dimensions or coverage changed")
    return g, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "folder", "coverage", "options", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
