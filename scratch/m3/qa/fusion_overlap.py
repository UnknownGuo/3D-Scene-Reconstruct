"""Compare the actual footprints of COLMAP fusion groups before voxel reduction.

Multiple groups can share support photos and rays. Agreement is an internal
consistency check, not ground truth. Never compare interpolated cells.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt

from scratch.m3.qa.surface_audit import REGIONS, region_codes
from scratch.m3.refine import cloud, fusion_blocks, geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def sources(root, info, region):
    p = root / "plan.json"
    plan = load_json(p)
    receipt = load_json(root / "complete.json")
    fusion_blocks.verify_blocks(plan["parts"], len(plan["names"]), plan["capacity"])
    entries = receipt["products"]
    if (
        len(entries) < 2
        or len(entries) != len(plan["parts"])
        or len(entries) != len(info["inputs"])
        or receipt["binding"]["plan"] != digest(p)
        or info["mask"] != "semantic"
        or info["voxel_m"] <= 0
        or len({r["cloud"] for r in entries}) != len(entries)
        or len({x["sha256"] for x in info["inputs"]}) != len(entries)
    ):
        raise ValueError("incomplete fusion evidence")
    for fname in ("coverage_summary.json", "coverage_masks.npz"):
        if info["hashes"][fname] != digest(region / fname):
            raise ValueError("coverage changed")
    if info["hashes"]["cloud.py"] != digest(Path(cloud.__file__)):
        raise ValueError("different point filters")
    found = []
    for k, (r, item) in enumerate(zip(entries, info["inputs"], strict=True)):
        name = f"b{k:02d}"
        if (
            r != load_json(root / f"{name}.done.json")
            or r["binding"] != dict(receipt["binding"], block=name)
            or r["artifacts"][r["cloud"]] != item["sha256"]
        ):
            raise ValueError("incorrect group order or changed sources")
        path = root / r["cloud"]
        if (
            not path.resolve().is_relative_to(root.resolve())
            or digest(path) != item["sha256"]
        ):
            raise ValueError("wrong cloud bytes")
        found.append(path)
    return found


def limits(opt):
    n = opt["min_support"]
    h = opt["max_local_range_m"]
    threshold = opt["delta_m"]
    if (
        not isinstance(n, int)
        or n < 2
        or not 0 <= h < threshold
        or not np.isfinite([h, threshold]).all()
    ):
        raise ValueError("invalid comparison controls")
    return n, h, threshold


def add(count, lo, hi, xyz, g):
    y, x, inside = terrain_grid.locations(xyz[:, :2], g)
    if not inside.all() or not np.isfinite(xyz).all():
        raise ValueError("unexpected accepted location")
    idx = (y, x)
    np.add.at(count, idx, 1)
    np.minimum.at(lo, idx, xyz[:, 2])
    np.maximum.at(hi, idx, xyz[:, 2])


def project(path, mat, grid, fine, mask, zlim, expected):
    v = cloud.read_cloud(path)
    if len(v) != expected["total"]:
        raise ValueError("size mismatch")
    shape = (fine["ny"], fine["nx"])
    count = np.zeros(shape, "i4")
    lo = np.full(shape, np.inf, "f")
    hi = np.full(shape, -np.inf, "f")
    for start in range(0, len(v), 250000):
        part = v[start : start + 250000]
        use = cloud.valid(part, mat, grid, mask, zlim)
        xyz = cloud.xyz(part[use]) @ mat[:3, :3].T + mat[:3, 3]
        add(count, lo, hi, xyz, fine)
    if (count < 0).any() or count.sum() != expected["kept"]:
        raise ValueError("different accepted point count")
    return count, lo, hi


def reset(shape):
    return dict(
        groups=np.zeros(shape, "u1"),
        level=np.ones(shape, bool),
        minimum=np.full(shape, np.inf, "f"),
        maximum=np.full(shape, -np.inf, "f"),
        density=np.zeros(shape, "i8"),
        largest=np.zeros(shape, "i4"),
        owner=np.zeros(shape, "u1"),
    )


def fold(acc, k, count, lo, hi, opt):
    n, h, _ = limits(opt)
    has = count > 0
    if (
        not 1 <= k < 255
        or count.shape != acc["groups"].shape
        or lo.shape != count.shape
        or hi.shape != count.shape
        or count.dtype.kind not in "iu"
        or (count < 0).any()
        or not np.isfinite(lo[has]).all()
        or not np.isfinite(hi[has]).all()
        or np.any(hi[has] < lo[has])
    ):
        raise ValueError("invalid local samples")
    acc["groups"] += has
    acc["density"] += count
    acc["level"][has] &= (count[has] >= n) & (hi[has] - lo[has] <= h)
    change = count > acc["largest"]
    acc["owner"][change] = k
    acc["largest"][change] = count[change]
    np.minimum(acc["minimum"], hi, out=acc["minimum"], where=has)
    np.maximum(acc["maximum"], hi, out=acc["maximum"], where=has)


def edge_cells(owner):
    # Two valid adjacent cells with different strongest group. Tie goes to first.
    edge = np.zeros_like(owner, dtype=bool)
    for a, b in [(owner, edge), (owner.T, edge.T)]:
        mask = (a[1:] != a[:-1]) & (a[1:] != 0) & (a[:-1] != 0)
        b[1:] |= mask
        b[:-1] |= mask
    return edge


def finish(acc):
    count = acc["groups"]
    overlap = count > 1
    delta = np.full(count.shape, np.nan, "f")
    delta[overlap] = acc["maximum"][overlap] - acc["minimum"][overlap]
    if (
        not np.isfinite(delta[overlap]).all()
        or np.any(delta[overlap] < 0)
        or not np.array_equal(acc["density"] > 0, count > 0)
        or not np.array_equal(acc["owner"] > 0, count > 0)
    ):
        raise ValueError("inconsistent support map")
    return dict(
        groups=count,
        density=acc["density"],
        delta=delta,
        flat=overlap & acc["level"],
        owner=acc["owner"],
        transition=edge_cells(acc["owner"]),
    )


def stats(delta, q, cell, threshold):
    values = delta[q]
    if not np.isfinite(values).all():
        raise ValueError("invalid overlap subset")
    return dict(
        cells=len(values),
        m2=len(values) * cell,
        median_m=float(np.median(values)) if len(values) else None,
        p95_m=float(np.percentile(values, 95)) if len(values) else None,
        above=int((values > threshold).sum()),
        above_m2=float((values > threshold).sum() * cell),
    )


def summarize(z, reg, cell, opt, n):
    _, _, threshold = limits(opt)
    count = z["groups"]
    if (
        not np.array_equal(np.isfinite(z["delta"]), count >= 2)
        or np.any(z["flat"] & (count < 2))
        or count.max() > n
    ):
        raise ValueError("missing or unbound support")
    result = {}
    for k in ("E", "EC", "outside"):
        ok = np.isin(reg, REGIONS[k])
        hist = np.bincount(count[ok], minlength=n + 1) * cell
        common = ok & (count > 1)
        result[k] = dict(
            total_m2=float(hist.sum()),
            by_group_count_m2=hist.tolist(),
            points=int(z["density"][ok].sum()),
            overlap=stats(z["delta"], common, cell, threshold),
            flat=stats(z["delta"], ok & z["flat"], cell, threshold),
            transition=stats(z["delta"], common & z["transition"], cell, threshold),
            flat_transition=stats(
                z["delta"], ok & z["transition"] & z["flat"], cell, threshold
            ),
        )
    if not np.allclose(
        result["E"]["by_group_count_m2"],
        np.add(
            result["EC"]["by_group_count_m2"], result["outside"]["by_group_count_m2"]
        ),
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError("non-additive regions")
    return result


def run(root, coverage, surface, config, out):
    if out.exists():
        raise FileExistsError(out)
    info = load_json(surface)
    opt = load_json(config)
    limits(opt)
    grid, masks = geometry.grid_data(coverage)
    fine = terrain_grid.subgrid(grid, opt["subcells"])
    reg = region_codes(grid, masks, fine)
    cell = fine["step"] ** 2
    envelope = (
        distance_transform_edt(~masks["semantic"]) * grid["step"] <= info["margin_m"]
    )
    mat = np.array(info["matrix"])
    if (
        mat.shape != (4, 4)
        or not np.isfinite(mat).all()
        or not np.allclose(mat[3], [0, 0, 0, 1])
        or not np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3))
        or np.linalg.det(mat[:3, :3]) <= 0
    ):
        raise ValueError("wrong frame")
    paths = sources(root, info, coverage)
    acc = reset(reg.shape)
    groups = []
    for k, path in enumerate(paths, 1):
        meta = info["inputs"][k - 1]
        count, lo, hi = project(
            path, mat, grid, fine, envelope, info["z_limits_m"], meta
        )
        fold(acc, k, count, lo, hi, opt)
        row = dict(
            group=k,
            total=meta["total"],
            kept=meta["kept"],
            extent_m2={
                q: float(((count > 0) & np.isin(reg, REGIONS[q])).sum() * cell)
                for q in ("E", "EC", "outside")
            },
        )
        groups.append(row)
        print(row, flush=True)
        del count, lo, hi
    z = finish(acc)
    report = summarize(z, reg, cell, opt, len(paths))
    out.mkdir(parents=True)
    p = out / "support.npz"
    np.savez_compressed(p, **z)
    with np.load(p) as orig:
        if any(not np.array_equal(orig[k], v, equal_nan=True) for k, v in z.items()):
            raise ValueError("map round-trip failed")
    publish(
        out / "overlap.json",
        dict(
            code=digest(Path(__file__)),
            config=opt,
            plan=digest(root / "plan.json"),
            complete=digest(root / "complete.json"),
            surface=digest(surface),
            coverage=digest(coverage / "coverage_masks.npz"),
            sha256=digest(p),
            grid=fine,
            summary=report,
            groups=groups,
            note="Point support before 3-D voxel thinning. Compare maximum heights of each contributing group. Flat uses all occupied groups. Transition requires adjacent nonempty cells with distinct highest-count owners, ties prefer earlier group. All groups share inputs. No independence or acceptance implied.",
        ),
    )
    print(report["E"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "coverage", "surface", "config", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
