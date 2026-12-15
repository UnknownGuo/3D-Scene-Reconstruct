"""A second, label-free count of tall components on the retained cloud.

Cloud and mesh share the same input photos. These are diagnostics for
building omissions or merged objects, never an independent field survey.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy import ndimage as ndi
from scratch.m3.qa import surface_support as ss
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def extremes(g, samples, matrix):
    shape = (g["ny"], g["nx"])
    lo = np.full(shape, np.inf)
    hi = -lo
    for part in range(0, len(samples), 250000):
        xyz = ss.transform(samples[part : part + 250000], matrix)
        row, col, ok = ss.terrain_grid.locations(xyz[:, :2], g)
        if not ok.all() or not np.isfinite(xyz).all():
            raise ValueError("outside the retained cloud grid")
        np.minimum.at(lo, (row, col), xyz[:, 2])
        np.maximum.at(hi, (row, col), xyz[:, 2])
    if not np.isfinite(lo).any():
        raise ValueError("no cloud")
    return lo, hi


def local_floor(low, step, cell, radius, percentile, area):
    """Median of occupied cell minima, then a nearest-rank low quantile in a disk."""
    if not 0 < step <= cell <= radius or not 0 < percentile < 50 or area <= 0:
        raise ValueError("invalid floor parameters")
    k = round(cell / step)
    if (
        k * step != cell
        or low.ndim != 2
        or any(dim % k for dim in low.shape)
        or np.isnan(low).any()
        or np.isneginf(low).any()
    ):
        raise ValueError("invalid grid or missing data convention")
    m, n = np.array(low.shape) // k
    vals = low.reshape(m, k, n, k).transpose(0, 2, 1, 3).reshape(m, n, k * k)
    cnt = np.isfinite(vals).sum(2)
    vals.sort(axis=2)
    ij = np.maximum(cnt - 1, 0)
    h = (
        np.take_along_axis(vals, (ij // 2)[..., None], axis=2)[..., 0]
        + np.take_along_axis(vals, (cnt // 2)[..., None], axis=2)[..., 0]
    ) * 0.5
    w = int(radius // cell)
    y, x = np.mgrid[-w : w + 1, -w : w + 1]
    disk = (x * x + y * y) * cell**2 <= radius**2
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(h, w, constant_values=np.inf), disk.shape
    )
    floor = np.full(h.shape, np.nan)
    for start in range(0, m, 24):
        sl = slice(start, start + 24)
        buf = windows[sl][:, :, disk].copy(order="C")
        supported = np.isfinite(buf).sum(-1)
        rank = np.maximum(np.ceil(supported * percentile / 100).astype(int) - 1, 0)
        buf.partition(np.unique(rank), axis=2)
        chosen = np.take_along_axis(buf, rank[..., None], axis=2)[..., 0]
        floor[sl] = np.where(supported * cell**2 >= area, chosen, np.nan)
    return floor.repeat(k, axis=0).repeat(k, axis=1)


def grid_options():
    import building_instances as bi

    return bi.GATES


def components(high, area, core, step, minimum, degree):
    if (
        high.shape != area.shape
        or area.shape != core.shape
        or high.ndim != 2
        or not 0 < step
        or not 0 < minimum
        or degree not in (4, 8)
        or any(k.dtype != bool for k in (high, area, core))
        or (core & ~area).any()
    ):
        raise ValueError("invalid component mask")
    m, n = ndi.label(
        high & area, structure=ndi.generate_binary_structure(2, 1 if degree == 4 else 2)
    )
    sizes = np.bincount(m.ravel(), minlength=n + 1)
    cell = step**2
    passing = sizes * cell >= minimum
    passing[0] = False
    ids = np.where(passing, np.cumsum(passing), 0).astype("i4")[m]
    orig = int((area & high).sum())
    a = (sizes[passing] * cell).tolist()
    b = (np.bincount(ids[core], minlength=len(a) + 1)[1:] * cell).tolist()
    if ((ids > 0) & ~high).any() or (ids > 0).sum() != sizes[passing].sum():
        raise ValueError("unobserved cell")
    return ids, dict(
        connectivity=degree,
        raw_components=n,
        components=len(a),
        supported_m2=orig * cell,
        included_m2=sum(a),
        smaller_m2=orig * cell - sum(a),
        areas=a,
        core_areas=b,
    )


def run(root, coverage, trace, out):
    if out.exists():
        raise FileExistsError(out)
    g, m, _, kept, v, mat, _, bindings = ss.read(root, coverage, trace)
    cfg = grid_options()
    patch = root / "patch/vote.json"
    product = root / "product/manifest.json"
    if (
        load_json(product)["inputs"]["patch/vote.json"] != digest(patch)
        or digest(Path(ss.cloud.__file__))
        != load_json(root.parent / "surface.json")["hashes"]["cloud.py"]
    ):
        raise ValueError("different pipeline")
    step = g["step"]
    height = float(load_json(patch)["options"]["max_tree_height_m"])
    minimum = cfg["core_min_area_m2"]
    if not height > 0:
        raise ValueError("invalid height")
    lo, hi = extremes(g, v, mat)
    if not np.array_equal(np.isfinite(hi), kept) or not np.array_equal(
        np.isfinite(lo), kept
    ):
        raise ValueError("different point support")
    floor = local_floor(
        lo,
        step,
        cfg["ground_cell_m"],
        cfg["ground_radius_m"],
        cfg["ground_percentile"],
        minimum,
    )
    dz = np.where(kept & np.isfinite(floor), hi - floor, np.nan)
    layers = {}
    details = {}
    for mult in (1, 2):
        for degree in (4, 8):
            key = f"level{mult}_{degree}"
            layers[key], details[key] = components(
                dz > height * mult, m["E"], m["EC"], step, minimum, degree
            )
            details[key]["height_m"] = height * mult
    out.mkdir(parents=True)
    path = out / "components_private.npz"
    np.savez_compressed(path, **layers, relief=dz.astype("f4"))
    meta = dict(
        code=digest(Path(__file__)),
        layers=details,
        points=len(v),
        bindings=bindings,
        trace=digest(trace / "trace.json"),
        sha256=digest(path),
        config=cfg,
        height=height,
        step=step,
        product=digest(product),
        options=digest(patch),
        area_m2=float(m["E"].sum() * step**2),
        occupied_m2=float((m["E"] & kept).sum() * step**2),
        no_floor_m2=float((m["E"] & kept & ~np.isfinite(floor)).sum() * step**2),
        note="Raw point grid. Each cell needs a real point, no footprint infill. Local floor is a low quantile of nearby coarse-cell medians of point minima. Keep components above the existing tree ceiling and double it as a stress check. No semantic votes, candidate regions, validation or test photos used for extraction. Same fused cloud, not independent truth.",
    )
    publish(out / "components.json", meta)
    print("Cloud components", len(v), {k: p["components"] for k, p in details.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "trace", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
