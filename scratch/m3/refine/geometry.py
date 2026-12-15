"""Compare COLMAP surfaces with fixed grids and sampled oriented input points.

Point residuals describe fidelity to input, not an independent accuracy test.
The same complete grid and samples are used across all candidates.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scratch.m3.refine.cloud import read_cloud, xyz
from scratch.m3.train_workspace import digest


def stats(values):
    x = np.asarray(values)
    if not x.size:
        return {"n": 0}
    if not np.isfinite(x).all():
        raise ValueError("nonfinite distribution")
    return dict(
        n=int(x.size),
        **{
            f"p{k}": float(v)
            for k, v in zip((5, 50, 90, 95, 99), np.percentile(x, [5, 50, 90, 95, 99]))
        },
    )


def grid_data(directory):
    summary = json.loads((directory / "coverage_summary.json").read_text())
    g = summary["grid"]
    with np.load(directory / "coverage_masks.npz") as masks:
        e = masks["geometry"].astype(bool)
        core = masks["core"].astype(bool)
        sem = masks["semantic"].astype(bool)
    if (
        e.shape != (g["ny"], g["nx"])
        or not e.any()
        or core.shape != e.shape
        or not core.any()
    ):
        raise ValueError("bad coverage shape")
    if not np.allclose(
        [e.sum(), core.sum(), sem.sum()],
        np.array(
            [
                summary["E_geometry_area_m2"],
                summary["core_area_m2"],
                summary["E_semantic_area_m2"],
            ]
        )
        / g["step"] ** 2,
    ):
        raise ValueError("inconsistent coverage")
    return g, {"E": e, "C": core, "EC": e & core, "outside": e & ~core, "semantic": sem}


def coords(grid):
    g = grid
    yy, xx = np.indices((g["ny"], g["nx"]))
    return np.stack(
        [g["x0"] + (xx + 0.5) * g["step"], g["y0"] + (yy + 0.5) * g["step"]], axis=-1
    )


def indices(xy, grid):
    a = np.floor((xy - [grid["x0"], grid["y0"]]) / grid["step"]).astype(np.int64)
    ok = (a >= 0).all(axis=1) & (a < [grid["nx"], grid["ny"]]).all(axis=1)
    return a[:, 1], a[:, 0], ok


def contains(xy, grid, mask):
    y, x, ok = indices(xy, grid)
    ok[ok] = mask[y[ok], x[ok]]
    return ok


def scene(v, f):
    import open3d as o

    s = o.t.geometry.RaycastingScene(nthreads=3)
    s.add_triangles(
        np.ascontiguousarray(v, dtype=np.float32),
        np.ascontiguousarray(f, dtype=np.uint32),
    )
    return s


def topdown(s, xy, height):
    rays = np.zeros((*xy.shape[:-1], 6), dtype=np.float32)
    rays[..., :2] = xy
    rays[..., 2], rays[..., 5] = height, -1
    hits = s.cast_rays(rays, nthreads=3)
    ids = hits["primitive_ids"].numpy().astype(np.int64)
    z = height - hits["t_hit"].numpy()
    ids[~np.isfinite(z)] = -1
    z[ids < 0] = np.nan
    return ids, z


def face_stats(v, f):
    longest = np.empty(len(f), "f")
    area = np.empty(len(f), "f")
    normal = np.empty((len(f), 3), "f")
    for i in range(0, len(f), 250000):
        sl = slice(i, i + 250000)
        tri = v[f[sl]].astype(np.float64)
        sides = tri - np.roll(tri, -1, axis=1)
        longest[sl] = np.linalg.norm(sides, axis=2).max(axis=1)
        cr = np.cross(sides[:, 0], sides[:, 1])
        norm = np.linalg.norm(cr, axis=1)
        if (norm <= 0).any():
            raise ValueError("degenerate")
        area[sl] = norm * 0.5
        normal[sl] = cr / norm[:, None]
    return longest, area, normal


def coverage(ids, z, mask, longest, grid):
    from scipy.ndimage import label

    missed = mask & (ids < 0)
    hit = mask & ~missed
    labels, n = label(missed)
    cell = grid["step"] ** 2
    sizes = np.bincount(labels.ravel())[1:] * cell
    return dict(
        area_m2=int(mask.sum()) * cell,
        hit_m2=int(hit.sum()) * cell,
        missed_m2=int(missed.sum()) * cell,
        hit_fraction=float(hit.sum() / mask.sum()),
        largest_gap_m2=float(sizes.max(initial=0)),
        gap_components=n,
        height_m=stats(z[hit]),
        longest_hit_edge_m=stats(longest[ids[hit]]),
    )


def clouds(paths, count, seed):
    rng = np.random.default_rng(seed)
    total = sum(len(read_cloud(p)) for p in paths)
    if not total:
        raise ValueError("no points to sample")
    chunks = []
    for p in paths:
        a = read_cloud(p)
        take = min(len(a), int(np.ceil(count * len(a) / total)))
        sample = a[np.sort(rng.choice(len(a), size=take, replace=False))]
        chunks.append(
            np.column_stack([xyz(sample), sample["nx"], sample["ny"], sample["nz"]])
        )
    return np.concatenate(chunks)


def residual(scene, mat, samples, grid, masks):
    point = samples[:, :3] @ mat[:3, :3].T + mat[:3, 3]
    norm = samples[:, 3:] @ mat[:3, :3].T
    d = scene.compute_distance(
        np.ascontiguousarray(point, np.float32), nthreads=3
    ).numpy()
    result = {}
    for key in ("E", "C", "outside"):
        inside = contains(point[:, :2], grid, masks[key])
        for label, q in [
            ("all", inside),
            ("steep", inside & (np.abs(norm[:, 2]) < 0.4)),
            ("horizontal", inside & (np.abs(norm[:, 2]) > 0.85)),
        ]:
            sel = d[q]
            if not sel.size:
                continue
            result[key + "_" + label] = dict(
                distance_m=stats(sel),
                within_0p3m=float((sel <= 0.3).mean()),
                over_1m=float((sel > 1.0).mean()),
            )
    return result


def compare(manifest, grid, masks, samples, output):
    import building_instances as bi

    v, f, entry, mat = bi.load_mesh_entry(manifest, "A")
    if entry.get("file_sha256") and digest(Path(entry["path"])) != entry["file_sha256"]:
        raise ValueError("source bytes changed")
    s = scene(v, f)
    ids, z = topdown(s, coords(grid), float(v[:, 2].max() + 50))
    longest, area, normal = face_stats(v, f)
    regions = {k: coverage(ids, z, m, longest, grid) for k, m in masks.items()}
    if regions["E"]["hit_m2"] != regions["EC"]["hit_m2"] + regions["outside"]["hit_m2"]:
        raise ValueError("coverage split mismatch")
    report = dict(
        mesh_digest=entry["digest"],
        manifest_hash=digest(manifest),
        vertices=len(v),
        faces=len(f),
        surface_area_m2=area.sum(dtype=float),
        edge_m=stats(longest),
        regions=regions,
        grid=grid,
        point_fidelity=residual(s, mat, samples, grid, masks)
        if samples is not None
        else {},
    )
    np.savez_compressed(output, mesh_digest=entry["digest"], face=ids, height=z)
    report["grid_hash"] = digest(output)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coverage", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--mesh", nargs=2, action="append", required=True, metavar=("NAME", "MANIFEST")
    )
    ap.add_argument("--cloud", type=Path, action="append", default=[])
    ap.add_argument("--samples", type=int, default=400000)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    g, m = grid_data(args.coverage)
    args.out.mkdir(parents=True, exist_ok=False)
    pts = clouds(args.cloud, args.samples, args.seed) if args.cloud else None
    results = {}
    for label, path in args.mesh:
        if not label.isidentifier() or label in results:
            raise ValueError("bad or duplicate label")
        item = compare(Path(path), g, m, pts, args.out / (label + ".npz"))
        results[label] = item
        print(
            label,
            item["faces"],
            item["edge_m"]["p50"],
            "grid E/C",
            item["regions"]["E"]["hit_fraction"],
            item["regions"]["C"]["hit_fraction"],
            "point distances E",
            item["point_fidelity"].get("E_all"),
            flush=True,
        )
    metadata = dict(
        seed=args.seed,
        cloud_sha256=[digest(p) for p in args.cloud],
        samples=0 if pts is None else len(pts),
        mask_sha256=digest(args.coverage / "coverage_masks.npz"),
        note="Grid reports vertical intersection, point distances are not independent accuracy.",
    )
    (args.out / "geometry.json").write_text(
        json.dumps(dict(meta=metadata, meshes=results), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
