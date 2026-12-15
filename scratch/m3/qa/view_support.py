"""Diagnose coverage before meshing. Geometric field of view, measured samples
and merged points are separate observations. No interpolation or mesh fitting.
"""

import argparse
import csv
from itertools import product
from pathlib import Path
import struct
import numpy as np

from scratch.m1.l1_select import qvec2rotmat
from scratch.m3 import dense
from scratch.m3.qa import core_checkpoints
from scratch.m3.refine import cloud, geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest, check_queue


def read_poses(ws):
    """Only the rectified dense PINHOLE model. Seek past large sparse tracks."""
    from colmap_io import _read_cameras_bin

    cam = _read_cameras_bin(ws / "sparse/cameras.bin")
    records = {}
    p = ws / "sparse/images.bin"
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            row = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (ch := f.read(1)) != b"\0":
                if not ch or len(name) > 4096:
                    raise ValueError("bad registration")
                name.extend(ch)
            nm = name.decode()
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
            c = cam[row[-1]]
            q = np.array(row[1:5])
            if (
                nm in records
                or c["model"] != "PINHOLE"
                or not np.isfinite(row).all()
                or abs(np.linalg.norm(q) - 1) > 1e-6
                or not np.isfinite(c["params"]).all()
                or min(c["params"][:2]) <= 0
            ):
                raise ValueError("invalid dense camera")
            records[nm] = (
                qvec2rotmat(q),
                np.asarray(row[5:8]),
                np.array(c["params"]),
                np.array([c["width"], c["height"]]),
            )
        if f.tell() != p.stat().st_size:
            raise ValueError("truncated poses")
    return records


def split(names, poses, near, aug):
    if (
        not near
        or len(near) != len(set(near))
        or len(set(aug)) != len(aug)
        or set(names) != set(poses)
        or not set(near) <= set(aug) <= set(names)
    ):
        raise ValueError("foreign or duplicate image")
    return dict(near=set(near), additional=set(aug) - set(near), train=set(names))


def project(q, mat, pose):
    rot, t, k, wh = pose
    cam = ((q - mat[:3, 3]) @ mat[:3, :3]) @ rot.T + t
    with np.errstate(divide="ignore", invalid="ignore"):
        p = cam[:, :2] / cam[:, 2, None] * k[:2] + k[2:]
    ok = (cam[:, 2] > 0) & ((p >= 0) & (p < wh)).all(1)
    return p, ok, cam[:, 2]


def bounds(center, extent, mat, pose):
    corners = np.array(list(product((-1, 1), repeat=3))) * extent + center
    uv, _, z = project(corners, mat, pose)
    if z.max() <= 0:
        return None
    if z.min() <= 0:
        return np.zeros(2, int), pose[-1]
    lo = np.maximum(0, np.floor(uv.min(0) - 1))
    hi = np.minimum(pose[-1], np.ceil(uv.max(0) + 1))
    if (lo >= hi).any():
        return None
    return lo.astype(int), hi.astype(int)


def backproject(u, v, depth, mat, pose):
    rot, t, k, _ = pose
    cam = np.column_stack(
        (((np.column_stack((u, v)) + 0.5 - k[2:]) / k[:2]) * depth[:, None], depth)
    )
    return (cam - t) @ rot @ mat[:3, :3].T + mat[:3, 3]


def lookup(grid, cells):
    a = np.full((grid["ny"], grid["nx"]), -1, "i4")
    a[cells] = np.arange(len(cells[0]))
    return a


def support(xyz, grid, index, z, band):
    use = np.abs(xyz[:, 2] - z) <= band
    y, x, ok = terrain_grid.locations(xyz[use, :2], grid)
    v = index[y[ok], x[ok]]
    return v[v >= 0]


def observations(ws, nm, pose, mat, center, grid, radius, band, index, receipts):
    rect = bounds(
        center, [radius + grid["step"], radius + grid["step"], band], mat, pose
    )
    if rect is None:
        return np.empty(0, np.int32), 0
    dp, nor, w, h, ds, ns = dense.pair(ws, nm, "geometric")
    if (
        (w, h) != tuple(pose[-1])
        or digest(dp) != receipts[nm]["depth_sha256"]
        or digest(nor) != receipts[nm]["normal_sha256"]
    ):
        raise ValueError("changed depth or normals")
    depth = np.memmap(dp, mode="r", dtype="<f4", offset=ds, shape=(h, w))
    normal = np.memmap(nor, mode="r", dtype="<f4", offset=ns, shape=(3, h, w))
    (x0, y0), (x1, y1) = rect
    n = 0
    seen = set()
    for y in range(y0, y1, 128):
        sub = np.s_[y : min(y + 128, y1), x0:x1]
        d = depth[sub]
        q = normal[:, sub[0], sub[1]]
        length = np.einsum("ijk,ijk->jk", q, q)
        vy, vx = np.nonzero((d > 0) & (length > 0.9**2) & (length < 1.1**2))
        pts = backproject(vx + x0, vy + y, d[vy, vx], mat, pose)
        cells = support(pts, grid, index, center[2], band)
        n += len(cells)
        seen.update(np.unique(cells).tolist())
    return np.array(sorted(seen), int), n


def dist(v):
    return dict(
        cells=len(v),
        zero=int((v == 0).sum()),
        one=int((v == 1).sum()),
        two=int((v == 2).sum()),
        at_least_three=int((v >= 3).sum()),
        minimum=int(v.min()),
        median=float(np.median(v)),
        maximum=int(v.max()),
    )


def views(centers, g, radius, band, mat, poses, sets, ws, receipts):
    data = []
    for center in np.asarray(centers):
        cells = core_checkpoints.disk(g, center[:2], radius)
        xy = terrain_grid.xy_of(np.ravel_multi_index(cells, (g["ny"], g["nx"])), g)
        index = lookup(g, cells)
        z = center[2] + np.array([-band, 0, band])
        pos = np.tile(np.column_stack((xy, np.zeros(len(xy)))), (3, 1))
        pos[:, 2] = np.repeat(z, len(xy))
        row = {}
        totals = {k: np.zeros((3, len(xy)), np.int32) for k in sets}
        direct = {k: np.zeros(len(xy), np.int32) for k in sets}
        frame = {k: np.zeros(3, np.int32) for k in sets}
        used = {k: 0 for k in sets}
        n = {k: 0 for k in sets}
        for nm, pose in poses.items():
            hit = project(pos, mat, pose)[1].reshape(3, -1)
            if receipts is not None:
                seen, count = observations(
                    ws, nm, pose, mat, center, g, radius, band, index, receipts
                )
            for k, names in sets.items():
                if nm in names:
                    frame[k] += hit.any(1)
                    totals[k] += hit
                    if receipts is not None:
                        used[k] += int(count > 0)
                        direct[k][seen] += 1
                        n[k] += count
        for k in sets:
            row[k] = dict(
                frames=len(sets[k]),
                planes=[
                    dict(dz_m=float(dz), in_frame=int(num), hits=dist(v))
                    for dz, num, v in zip(
                        z - center[2], frame[k], totals[k], strict=True
                    )
                ],
            )
            if receipts is not None:
                row[k]["measured"] = dict(
                    frames=used[k], pixels=n[k], hits=dist(direct[k])
                )
        data.append(row)
    return data


def merged(surface, mat, centers, g, radius, band):
    s = load_json(surface)
    path = surface.parent / "surface.ply"
    if digest(path) != s["sha256"] or not np.array_equal(s["matrix"], mat):
        raise ValueError("unbound surface")
    v = cloud.read_cloud(path)
    if len(v) != s["retained"]:
        raise ValueError("wrong sample inventory")
    probes = []
    for c in centers:
        cells = core_checkpoints.disk(g, c[:2], radius)
        probes.append((lookup(g, cells), np.zeros(len(cells[0]), "i8")))
    low = np.min(centers, 0) - [radius + g["step"], radius + g["step"], band]
    high = np.max(centers, 0) + [radius + g["step"], radius + g["step"], band]
    for j in range(0, len(v), 250000):
        xyz = cloud.xyz(v[j : j + 250000]) @ mat[:3, :3].T + mat[:3, 3]
        selected = xyz[((xyz >= low) & (xyz <= high)).all(1)]
        for c, (index, counts) in zip(centers, probes, strict=True):
            np.add.at(counts, support(selected, g, index, c[2], band), 1)
    return dict(
        source=digest(surface),
        voxel_m=s["voxel_m"],
        samples=[
            dict(points=int(counts.sum()), hits=dist(counts)) for _, counts in probes
        ],
    )


def inventory(ws, names):
    info = load_json(ws / "inventory.json")
    path = ws / "inventory.csv"
    if info["sha256"] != digest(path) or info["empty"] or info["count"] != len(names):
        raise ValueError("incomplete depth inventory")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    records = {v["filename"]: v for v in rows}
    if set(records) != set(names) or len(rows) != len(names):
        raise ValueError("wrong geometric records")
    return records


def run(
    ws,
    inputs,
    coverage,
    plan,
    expected,
    origin,
    near,
    aug,
    band,
    output,
    depth=False,
    surface=None,
):
    if output.exists():
        raise FileExistsError(output)
    if band <= 0 or not np.isfinite(band):
        raise ValueError("invalid diagnostic band")
    ref = core_checkpoints.read_plan(plan, expected, coverage)
    meta = load_json(ws / "train_workspace.json")
    for file in ["sparse/cameras.bin", "sparse/images.bin", "sparse/points3D.bin"]:
        if digest(ws / file) != meta["sha256"][file]:
            raise ValueError("model changed")
    if (
        meta["sha256"]["sparse/points3D.bin"] != ref["source"]["sparse"]
        or digest(origin) != ref["source"]["origin"]
    ):
        raise ValueError("different sparse reference or coordinate origin")
    names = check_queue(inputs, meta["key"])
    if digest(inputs / (meta["key"] + ".csv")) != meta["input_csv"]:
        raise ValueError("wrong train list")
    poses = read_poses(ws)
    with aug.open() as f:
        table = list(csv.DictReader(f))
    if any(x["split"] != "train" for x in table):
        raise ValueError("non-train frame")
    sets = split(
        names, poses, near.read_text().splitlines(), [x["filename"] for x in table]
    )
    mat = np.array(load_json(origin)["meshes"]["A"]["transform"]["matrix"])
    if (
        mat.shape != (4, 4)
        or not np.isfinite(mat).all()
        or not np.allclose(mat[3], [0, 0, 0, 1])
        or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3))
        or np.linalg.det(mat[:3, :3]) <= 0
    ):
        raise ValueError("wrong transform")
    grid = terrain_grid.subgrid(geometry.grid_data(coverage)[0], 4)
    radius = ref["legacy_radius_m"]
    args = (ref["legacy"], grid, radius, band, mat)
    rec = inventory(ws, names) if depth else None
    report = views(*args, poses, sets, ws, rec)
    result = merged(surface, mat, *args[:4]) if surface else None
    publish(
        output,
        dict(
            code=digest(Path(__file__)),
            binding=dict(
                plan=expected,
                workspace=digest(ws / "train_workspace.json"),
                near=digest(near),
                aug=digest(aug),
                inventory=digest(ws / "inventory.json") if depth else None,
            ),
            step_m=grid["step"],
            radius_m=radius,
            half_band_m=band,
            probes=report,
            merged=result,
            note="Projection into an image is not visibility. Measured counts use actual filtered depth samples inside vertical band and cells, grouped by reference image only. Surface points are counted after crop and thinning. No hole filling or semantic inference.",
        ),
    )
    print(output.name, digest(output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ws", "inputs", "coverage", "plan", "origin", "near", "aug", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--band", type=float, required=True)
    p.add_argument("--depth", action="store_true")
    p.add_argument("--surface", type=Path)
    run(**vars(p.parse_args()))
