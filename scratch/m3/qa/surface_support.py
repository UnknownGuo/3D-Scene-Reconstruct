"""Check actual 3D proximity at top hits, including points in neighboring cells.

A 0.5 m XY cell may not contain a retained point even on a well measured wall.
Distances are diagnostics; do not fill holes or relabel faces with this tool.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scratch.m3.refine import cloud, geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def transform(vertices, mat):
    if (
        mat.shape != (4, 4)
        or not np.isfinite(mat).all()
        or not np.allclose(mat[3], [0, 0, 0, 1])
        or abs(np.linalg.det(mat[:3, :3])) < 1e-10
    ):
        raise ValueError("invalid point transform")
    result = np.empty((len(vertices), 3), np.float64)
    for start in range(0, len(vertices), 250_000):
        span = slice(start, start + 250_000)
        result[span] = cloud.xyz(vertices[span]) @ mat[:3, :3].T + mat[:3, 3]
    return result


def nearest(grid, top, area, xyz):
    if (
        area.dtype != bool
        or top.shape != area.shape
        or top.shape != (grid["ny"], grid["nx"])
        or grid["step"] <= 0
        or np.isinf(top).any()
        or xyz.ndim != 2
        or xyz.shape[1] != 3
        or not len(xyz)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("invalid coverage or point array")
    # Euclidean distance against *all* retained samples, including the buffer.
    tree = cKDTree(xyz, leafsize=32, balanced_tree=False)
    ids = np.flatnonzero(area & np.isfinite(top))
    out = np.full(top.shape, np.nan, np.float64)
    for start in range(0, len(ids), 100_000):
        sub = ids[start : start + 100_000]
        queries = np.column_stack((terrain_grid.xy_of(sub, grid), top.ravel()[sub]))
        out.ravel()[sub] = tree.query(queries, workers=2)[0]
    return out


def report(area, top, distance, kept, cell):
    if (
        area.dtype != bool
        or kept.dtype != bool
        or any(a.shape != area.shape for a in (top, distance, kept))
        or not np.isfinite(cell)
        or cell <= 0
        or np.isinf(distance).any()
        or (distance < 0).any()
        or np.isinf(top).any()
        or not np.array_equal((np.isfinite(top) & area), (np.isfinite(distance) & area))
    ):
        raise ValueError("missing or inconsistent 3D evidence")
    on = area & np.isfinite(top)
    h = cell**0.5
    edges = np.array([h / 2, h, 2 * h, 4 * h])

    def group(sub):
        data = distance[sub]
        a = np.bincount(np.searchsorted(edges, data, side="left"), minlength=5)
        return dict(
            hit_m2=len(data) * cell,
            bins_m2=(a * cell).tolist(),
            p50_p95_p99_max_m=np.percentile(data, [50, 95, 99, 100]).tolist()
            if len(data)
            else None,
        )

    risk = on & (distance > edges[-1])
    lab, n = ndimage.label(risk)
    sizes = np.bincount(lab.ravel())[1:]
    return dict(
        total_m2=int(area.sum()) * cell,
        missing_m2=int((area & ~on).sum()) * cell,
        edges_inclusive_m=edges.tolist(),
        all=group(on),
        with_sample=group(on & kept),
        no_sample=group(on & ~kept),
        distant_components=n,
        largest_m2=int(sizes.max(initial=0)) * cell,
    )


def read(root, coverage, trace):
    manifest = root / "bound/mesh_manifest.json"
    mesh = load_json(manifest)["meshes"]["A"]
    info = load_json(root / "terrain/survey.json")
    log = load_json(trace / "trace.json")
    surf = root.parent / "surface.json"
    src = load_json(surf)
    source = surf.with_suffix(".ply")
    matrix = np.array(src["matrix"], float)
    bindings = dict(
        mesh=digest(manifest),
        survey=digest(root / "terrain/survey.json"),
        coverage=digest(coverage / "coverage_masks.npz"),
        surface=digest(surf),
    )
    if (
        any(log["bindings"][k] != v for k, v in bindings.items())
        or mesh["units"] != "m"
        or mesh["up_axis"] != "z"
        or mesh["provenance"]["surface_sha256"] != bindings["surface"]
        or src["sha256"] != digest(source)
        or not np.array_equal(matrix, mesh["transform"]["matrix"])
        or info["binding"]["manifest"] != bindings["mesh"]
        or info["binding"]["mesh"] != mesh["file_sha256"]
        or info["coverage"] != bindings["coverage"]
        or log["sha256"] != digest(trace / "samples.npz")
    ):
        raise ValueError("mesh, points, survey and source trace do not match")
    parent, masks = geometry.grid_data(coverage)
    g, a = terrain_grid.load_survey(
        root / "terrain",
        SimpleNamespace(binding=info["binding"], f=range(mesh["faces"])),
    )
    if (
        terrain_grid.subgrid(parent, info["parameters"]["subcells"]) != g
        or g["step"] ** 2 != log["cell_m2"]
    ):
        raise ValueError("changed survey grid")
    n = info["parameters"]["subcells"]
    masks = {
        k: m.repeat(n, axis=0).repeat(n, axis=1)
        for k, m in masks.items()
        if k in ("E", "EC", "outside", "semantic")
    }
    masks["geometry_only"] = masks["E"] & ~masks["semantic"]
    with np.load(trace / "samples.npz", allow_pickle=False) as rec:
        kept = rec["kept"]
    vertices = cloud.read_cloud(source)
    if len(vertices) != src["retained"]:
        raise ValueError("unexpected point count")
    return g, masks, a["top"], kept, vertices, matrix, log, bindings


def run(root, coverage, trace, out):
    if out.exists():
        raise FileExistsError(out)
    g, m, top, kept, v, mat, log, bindings = read(root, coverage, trace)
    print("point support", len(v), flush=True)
    distance = nearest(g, top, m["E"], transform(v, mat))
    cell = g["step"] ** 2
    zones = {k: report(mask, top, distance, kept, cell) for k, mask in m.items()}
    for k, z in zones.items():
        base = log["zones"][k]
        if (
            z["total_m2"] != cell * base["cells"]
            or z["missing_m2"] != cell * base["missing"]
            or z["no_sample"]["hit_m2"]
            != cell
            * sum(
                base["ledger"][a] for a in ("face_no_fusion", "face_fused_not_retained")
            )
        ):
            raise ValueError("footprint differs from trace")
    out.mkdir(parents=True, exist_ok=False)
    p = out / "distances.npy"
    np.save(p, distance, allow_pickle=False)
    if not np.array_equal(np.load(p, allow_pickle=False), distance, equal_nan=True):
        raise ValueError("readback mismatch")
    publish(
        out / "distances.json",
        dict(
            zones=zones,
            bindings=bindings,
            trace=digest(trace / "trace.json"),
            sha256=digest(p),
            retained=len(v),
            code=digest(Path(__file__)),
            note="Nearest retained 3-D point to each top hit. Half-cell to four-cell upper bounds are inclusive, followed by an open-ended bin. Four-connected regions beyond the last bound are review candidates, not deletion masks. Missing and out-of-scope cells are never populated.",
        ),
    )
    print(zones["E"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "trace", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
