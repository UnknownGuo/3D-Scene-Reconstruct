"""Bound COLMAP point support before Poisson, preserving measured samples.

Process geometric fusion clouds in chunks. Optional voxel selection picks a
real sample (normal and colour included) nearest to the voxel centre. Slabs
are keyed by the voxel index so overlap between fusion batches never doubles
a voxel or draws artificial bridge points. Coordinates stay in COLMAP space.
"""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np

from scratch.m3.train_workspace import digest


def read_cloud(path):
    import plyfile

    data = plyfile.PlyData.read(path, mmap="r")
    if data.text or len(data.elements) != 1 or data.elements[0].name != "vertex":
        raise ValueError("expected a binary COLMAP point cloud")
    values = data["vertex"].data
    if len(values) == 0 or values.dtype != POINT:
        raise ValueError("expected nonempty little-endian oriented RGB samples")
    return values


POINT = np.dtype(
    [(k, "<f4") for k in ("x", "y", "z", "nx", "ny", "nz")]
    + [(k, "u1") for k in ("red", "green", "blue")]
)


def xyz(v):
    return np.column_stack((v["x"], v["y"], v["z"]))


def valid(v, matrix, grid, envelope, zlim):
    p = xyz(v)
    if not np.isfinite(p).all():
        raise ValueError("nonfinite cloud position")
    length2 = sum(v[k] ** 2 for k in ("nx", "ny", "nz"))
    if not np.isfinite(length2).all():
        raise ValueError("nonfinite cloud normal")
    world = p @ matrix[:3, :3].T + matrix[:3, 3]
    ij = np.floor((world[:, :2] - [grid["x0"], grid["y0"]]) / grid["step"]).astype(
        np.int64
    )
    good = (
        (length2 > 0.9**2)
        & (length2 < 1.1**2)
        & (world[:, 2] >= zlim[0])
        & (world[:, 2] <= zlim[1])
        & (ij >= 0).all(1)
        & (ij < envelope.shape[::-1]).all(1)
    )
    good[good] = envelope[ij[good, 1], ij[good, 0]]
    return good


def reduce_slab(v, voxel):
    """One real sample per cell, stable input order breaks ties."""
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError("voxel width must be positive")
    q = xyz(v).astype(np.float64) / voxel
    ijk = np.floor(q).astype(np.int64)
    if np.any((ijk < -(1 << 20)) | (ijk >= (1 << 20))):
        raise ValueError("voxel coordinates out of range")
    ids = ijk + (1 << 20)
    key = (ids[:, 0] << 42) | (ids[:, 1] << 21) | ids[:, 2]
    dist = np.sum((q - (ijk + 0.5)) ** 2, axis=1)
    order = np.lexsort((dist, key))
    take = order[np.r_[True, np.diff(key[order]) != 0]]
    return v[take]


def header(count):
    return (
        "ply\nformat binary_little_endian 1.0\nelement vertex "
        + str(count)
        + "\n"
        + "".join(
            "property "
            + ("float" if POINT[k].itemsize == 4 else "uchar")
            + " "
            + k
            + "\n"
            for k in POINT.names
        )
        + "end_header\n"
    ).encode("ascii")


def merge(paths, out, matrix, grid, envelope, zlim, voxel, chunk=1_000_000):
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("empty or repeated inputs")
    if out.exists():
        raise FileExistsError(out)
    if (
        not np.isfinite(voxel)
        or voxel < 0
        or not np.isfinite(zlim).all()
        or zlim[0] >= zlim[1]
        or (len(paths) > 1 and voxel == 0)
    ):
        raise ValueError(
            "invalid bounds or overlapping batches without voxel selection"
        )
    sources = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    pmin, pmax = low.copy(), high.copy()
    with TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp)
        raw = temp / "kept.dat"
        for src in paths:
            v = read_cloud(src)
            kept = 0
            for i in range(0, len(v), chunk):
                block = v[i : i + chunk]
                p = xyz(block)
                low = np.minimum(low, p.min(axis=0))
                high = np.maximum(high, p.max(axis=0))
                selected = block[valid(block, matrix, grid, envelope, zlim)]
                kept += len(selected)
                if not len(selected):
                    continue
                if voxel == 0:
                    with raw.open("ab") as f:
                        selected.tofile(f)
                    continue
                # Partition by complete voxel keys. A hash distributes even compact clouds.
                cell = np.floor(xyz(selected).astype(np.float64) / voxel).astype(
                    np.int64
                )
                slab = (
                    cell[:, 0] * 73856093
                    ^ cell[:, 1] * 19349663
                    ^ cell[:, 2] * 83492791
                ) % 128
                order = np.argsort(slab, kind="stable")
                data = selected[order]
                edges = np.r_[0, np.cumsum(np.bincount(slab, minlength=128))]
                for b in np.flatnonzero(np.diff(edges)):
                    with (temp / f"{b:03d}.points").open("ab") as f:
                        data[edges[b] : edges[b + 1]].tofile(f)
            if not kept:
                raise ValueError(f"empty after cropping: {src}")
            item = dict(path=str(src), sha256=digest(src), total=len(v), kept=kept)
            sources.append(item)
            print(item, flush=True)
        if voxel:
            with raw.open("wb") as f:
                for slab_path in sorted(temp.glob("*.points")):
                    data = np.fromfile(slab_path, dtype=POINT)
                    reduce_slab(data, voxel).tofile(f)
        count = raw.stat().st_size // POINT.itemsize
        with (temp / "result.ply").open("wb") as stream, raw.open("rb") as samples:
            stream.write(header(count))
            shutil.copyfileobj(samples, stream, 1 << 23)
        final = read_cloud(temp / "result.ply")
        for start in range(0, len(final), chunk):
            pos = xyz(final[start : start + chunk])
            pmin = np.minimum(pmin, pos.min(axis=0))
            pmax = np.maximum(pmax, pos.max(axis=0))
        if len(final) != count or not count:
            raise ValueError("point count mismatch")
        (temp / "result.ply").rename(out)
    return dict(
        inputs=sources,
        voxel_m=voxel,
        retained=count,
        sha256=digest(out),
        raw_min=low.tolist(),
        raw_max=high.tolist(),
        raw_extent=(high - low).tolist(),
        min=pmin.tolist(),
        max=pmax.tolist(),
        extent=(pmax - pmin).tolist(),
    )


def main():
    from scipy.ndimage import distance_transform_edt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("coverage", type=Path)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("sources", nargs="+", type=Path)
    ap.add_argument("--voxel", type=float, required=True)
    ap.add_argument("--margin", type=float, default=30)
    ap.add_argument("--z", type=float, nargs=2, required=True)
    a = ap.parse_args()
    summary = a.coverage / "coverage_summary.json"
    masks = a.coverage / "coverage_masks.npz"
    grid = json.loads(summary.read_text())["grid"]
    with np.load(masks) as m:
        eligible = m["semantic"].astype(bool)
    if (
        not eligible.any()
        or eligible.shape != (grid["ny"], grid["nx"])
        or not 0 <= a.margin < np.inf
    ):
        raise ValueError("invalid train mask or margin")
    envelope = distance_transform_edt(~eligible) * grid["step"] <= a.margin
    entry = json.loads(a.manifest.read_text())["meshes"]["A"]
    matrix = np.array(entry["transform"]["matrix"])
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3))
        or np.linalg.det(matrix[:3, :3]) <= 0
        or entry["units"] != "m"
    ):
        raise ValueError("expected metric, rigid local transform")
    a.out.mkdir(exist_ok=False, parents=True)
    record = merge(
        a.sources, a.out / "surface.ply", matrix, grid, envelope, a.z, a.voxel
    )
    record.update(
        margin_m=a.margin,
        z_limits_m=a.z,
        mask="semantic",
        matrix=matrix.tolist(),
        hashes={
            p.name: digest(p) for p in (summary, masks, a.manifest, Path(__file__))
        },
    )
    (a.out / "surface.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(
        "before extent",
        record["raw_extent"],
        "after",
        record["extent"],
        "count",
        record["retained"],
    )


if __name__ == "__main__":
    main()
