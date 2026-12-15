"""Measure the visible crown height and vertical mesh envelope without filling unseen undersides."""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine import patch_vote, terrain_grid
from scratch.m3.refine.geometry import scene, stats
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

STATUS = (
    "no_second_surface",
    "woody_both_observed",
    "woody_with_inference",
    "unknown_underside",
    "conflicting_underside",
    "ground_or_trunk",
    "unresolved_pair",
    "ground_unreliable",
    "different_top",
)


def first_pair(ray, face, distance, n):
    """The next intersection can reject the pair. Never look through it for a better one."""
    if (
        len(ray) != len(face)
        or len(ray) != len(distance)
        or not np.isfinite(distance).all()
        or np.any(distance < 0)
        or np.any((ray < 0) | (ray >= n))
    ):
        raise ValueError("invalid intersection")
    index = (
        np.argsort(ray, kind="stable") if not len(ray) else np.lexsort((distance, ray))
    )
    count = np.bincount(ray.astype(np.int64), minlength=n)
    start = np.cumsum(count) - count
    out_f = np.full((n, 2), -1, np.int32)
    out_d = np.full((n, 2), np.nan, np.float32)
    for i in range(2):
        use = count > i
        src = index[start[use] + i]
        out_f[use, i] = face[src]
        out_d[use, i] = distance[src]
    return out_f, out_d, count


def vertical(v, f, xy, opt):
    rt = scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    faces = np.full((len(xy), 2), -1, np.int32)
    z = np.full(faces.shape, np.nan, np.float32)
    count = np.zeros(len(xy), np.int32)
    for i in range(0, len(xy), opt["batch"]):
        sl = slice(i, i + opt["batch"])
        rays = np.zeros((len(xy[sl]), 6), np.float32)
        rays[:, :2] = xy[sl]
        rays[:, 2] = sky
        rays[:, 5] = -1
        res = rt.list_intersections(rays, nthreads=3)
        fi, dist, nn = first_pair(
            res["ray_ids"].numpy(),
            res["primitive_ids"].numpy(),
            res["t_hit"].numpy(),
            len(rays),
        )
        faces[sl] = fi
        z[sl] = np.float32(sky) - dist
        count[sl] = nn
    up = np.full(z.shape, np.nan, np.float32)
    present = faces >= 0
    tri = v[f[faces[present]]].astype(float)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    up[present] = normal[:, 2] / np.linalg.norm(normal, axis=1)
    return dict(z=z, face=faces, hits=count, normal_z=up)


def flag(data, ground, valid_ground, opt):
    z, up = data["z"], data["normal_z"]
    span = z[:, 0] - z[:, 1]
    pair = np.isfinite(span)
    well = valid_ground & np.isfinite(ground)
    above = (z[:, 1] - ground) > opt["min_clearance_m"]
    facing = (up[:, 0] >= opt["min_abs_nz"]) & (up[:, 1] <= -opt["min_abs_nz"])
    state = np.zeros(len(z), np.uint8)
    state[pair] = 6
    state[pair & ~above] = 5
    eligible = pair & facing & above & (span >= opt["min_span_m"])
    state[eligible] = 4
    label, evi = data["label"], data["evidence"]
    unknown = label[:, 1] == 0
    woody = (label == 3).all(axis=1)
    state[eligible & unknown] = 3
    state[eligible & woody] = 2
    state[eligible & woody & (evi == 1).all(1)] = 1
    state[~well] = 7
    state[~data["same_top"]] = 8
    return state


def attributes(raw, flat, t, a, opt):
    f = raw["face"]
    ground = t["terrain"].ravel()[flat]
    good = (t["nearest"].ravel()[flat] <= opt["max_ground_distance_m"]) & (
        t["spread"].ravel()[flat] <= opt["max_spread_m"]
    )
    normal = raw["normal_z"]
    same = (f[:, 0] == t["face"].ravel()[flat]) & (
        abs(raw["z"][:, 0] - t["top"].ravel()[flat]) <= opt["same_top_m"]
    )
    label, evi = [
        np.where(f >= 0, a[k][f.clip(min=0)].astype(np.int8), -1)
        for k in ("label_id", "evidence_type")
    ]
    if not np.isfinite(normal[f >= 0]).all() or np.any(same & (label[:, 0] != 3)):
        raise ValueError("inconsistent crown surface")
    info = dict(
        raw,
        flat=flat,
        ground=ground,
        good_ground=good,
        same_top=same,
        label=label,
        evidence=evi,
    )
    state = flag(info, ground, good, opt)
    height = np.where(same & good, raw["z"][:, 0] - ground, np.nan)
    delta = raw["z"][:, 0] - raw["z"][:, 1]
    thickness = np.where(np.isin(state, [1, 2]), delta, np.nan)
    shell = np.where(state == 3, delta, np.nan)
    return dict(info, status=state, height=height, thickness=thickness, shell=shell)


def report(arr, grid):
    def measure(v):
        return stats(v[np.isfinite(v)].astype(float))

    values = arr["status"]
    return dict(
        cells=len(values),
        area_m2=float(len(values) * grid["step"] ** 2),
        partition_m2={
            k: float(np.sum(values == i) * grid["step"] ** 2)
            for i, k in enumerate(STATUS)
        },
        height_m=measure(arr["height"]),
        paired_span_m=measure(arr["thickness"]),
        both_observed_m=measure(arr["thickness"][values == 1]),
        unconfirmed_shell_m=measure(arr["shell"]),
    )


def repeat(v, f, xy, arr, opt):
    d = vertical(v, f, xy, opt)
    a, b = arr["z"], d["z"]
    h = arr["ground"]
    thick = b[:, 0] - b[:, 1]
    ok = (
        np.isfinite(arr["thickness"])
        & (d["normal_z"][:, 0] >= opt["min_abs_nz"])
        & (d["normal_z"][:, 1] <= -opt["min_abs_nz"])
        & ((b[:, 1] - h) > opt["min_clearance_m"])
        & (thick >= opt["min_span_m"])
    )
    return dict(
        cells=len(a),
        hits=int(np.sum(np.isfinite(b[:, 0]))),
        abs_top_m=stats(
            np.abs(a[:, 0] - b[:, 0])[np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])]
        ),
        primary_pairs=int(np.sum(np.isfinite(arr["thickness"]))),
        same_column_pairs=int(ok.sum()),
        abs_span_m=stats(abs(arr["thickness"][ok] - thick[ok])),
        note="Alternative Poisson depth from the same points. Not an independent reference.",
    )


def run(root, options, out, other=None):
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, t = terrain_grid.load_survey(root / "terrain", b)
    a = patch_vote.load(root, b, g, t)
    opt = load_json(options)
    flat = np.flatnonzero(a["crown"])
    xy = terrain_grid.xy_of(flat, g)
    raw = vertical(b.v, b.f, xy, opt)
    arr = attributes(raw, flat, t, a, opt)
    info = dict(
        code=digest(Path(__file__)),
        binding=b.binding,
        patch=digest(root / "patch/vote.json"),
        terrain=digest(root / "terrain/survey.json"),
        options=opt,
        statuses=list(STATUS),
        grid=g,
        summary=report(arr, g),
        note="Vertical geometric spans, not leaf density, penetration distance along a ray, or material slab thickness. "
        "Even the double-observed designation refers to labels on two reconstructed surfaces.",
    )
    print(info["summary"])
    if other:
        from building_instances import load_mesh_entry

        v, f, e, mat = load_mesh_entry(other, "A")
        if not np.array_equal(mat, b.mat) or e["digest"] == b.entry["digest"]:
            raise ValueError("incomparable alternative")
        info.update(alternative=digest(other), stability=repeat(v, f, xy, arr, opt))
        print(info["stability"])
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "columns.npz", **arr)
    info["sha256"] = digest(out / "columns.npz")
    publish(out / "columns.json", info)


def load(root, b, g, t, a):
    info = load_json(root / "columns/columns.json")
    file = root / "columns/columns.npz"
    if (
        info["binding"] != b.binding
        or info["patch"] != digest(root / "patch/vote.json")
        or info["terrain"] != digest(root / "terrain/survey.json")
        or info["sha256"] != digest(file)
        or info["grid"] != g
        or info["statuses"] != list(STATUS)
    ):
        raise ValueError("unbound column data")
    with np.load(file) as d:
        raw = {k: d[k] for k in ["z", "face", "hits", "normal_z"]}
        if raw["face"].min(initial=-1) < -1 or raw["face"].max(initial=-1) >= len(b.f):
            raise ValueError("invalid source faces")
        res = attributes(raw, np.flatnonzero(a["crown"]), t, a, info["options"])
        if any(not np.array_equal(v, d[k], equal_nan=True) for k, v in res.items()):
            raise ValueError("altered crown columns")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "options", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--other", type=Path)
    run(**vars(ap.parse_args()))
