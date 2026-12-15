"""Test coherent changes to existing faces, never create geometry.

The candidate mask is derived only from bound train votes. Require every
positive-area cell touched by a projected triangle to support its class and
height. Never relabel connected neighbours outside this footprint. Only keep
components sharing an edge path with a surviving original recommendation.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scratch.m3.qa import patch_extent as ext
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def cells(q, shape):
    """Positive-area triangle-square intersections, in grid units.

    Axis-aligned bounds test the two square axes. Test the three edge normals
    using the maximum signed distance of the unit square. Pure edge contact
    is excluded so a boundary exactly on a grid line belongs to one side.
    """
    if (
        q.ndim != 3
        or q.shape[1:] != (3, 2)
        or not len(q)
        or not np.isfinite(q).all()
        or min(shape) < 1
    ):
        raise ValueError("invalid projected triangles")
    q = q.astype(float)
    lo = np.floor(q.min(axis=1)).astype(int)
    hi = np.ceil(q.max(axis=1)).astype(int)
    d = np.roll(q, -1, axis=1) - q
    cross = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
    if (
        np.any(cross == 0)
        or np.any(lo < 0)
        or np.any(hi >= [shape[1] + 1, shape[0] + 1])
    ):
        raise ValueError("edge-on or out of survey")
    nx, ny = (hi - lo).T
    count = nx * ny
    owner = np.repeat(np.arange(len(q)), count)
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    j = lo[owner, 0] + offset % nx[owner]
    i = lo[owner, 1] + offset // nx[owner]
    mid = np.column_stack((j, i)) + 0.5
    delta = mid[:, None, :] - q[owner]
    edges = d[owner]
    sign = np.sign(cross[owner])[:, None]
    signed = sign * (edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0])
    extent = 0.5 * np.abs(edges).sum(axis=2)
    hit = np.all(signed + extent > 0, axis=1)
    if not np.bincount(owner[hit], minlength=len(q)).all():
        raise ValueError("lost triangle footprint")
    return owner[hit], i[hit], j[hit]


def anchored(f, seed):
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or seed.dtype != bool
        or seed.shape != (len(f),)
        or not len(f)
        or f.min() < 0
        or not seed.any()
    ):
        raise ValueError("unbound edge components")
    edges = np.sort(
        np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2), axis=1
    )
    if np.any(edges[:, 0] == edges[:, 1]):
        raise ValueError("repeated vertex")
    order = np.lexsort(edges.T)
    shared = (edges[order[1:]] == edges[order[:-1]]).all(axis=1)
    src = order[1:][shared] // 3
    dst = order[:-1][shared] // 3
    graph = sparse.coo_matrix(
        (np.ones(len(src), bool), (src, dst)), shape=(len(f), len(f))
    )
    _, labels = connected_components(graph, directed=False)
    return np.isin(labels, labels[seed])


def select_heights(xyz, cells_hit, mask, terrain, scheme, relief, thresholds):
    idx, y, x = cells_hit
    known = mask[y, x]
    base = terrain["terrain"][y, x]
    lo = xyz[:, :, 2].min(axis=1)[idx] - base
    hi = xyz[:, :, 2].max(axis=1)[idx] - base
    valid = (
        np.isfinite(base)
        & (terrain["nearest"][y, x] <= relief["max_nearest_m"])
        & (terrain["spread"][y, x] <= relief["max_spread_m"])
    )
    if scheme == "paving":
        valid &= np.maximum(abs(lo), abs(hi)) <= thresholds["ground_delta_m"]
    elif scheme == "building":
        valid &= lo > relief["min_gap_m"]
    else:
        raise ValueError("unknown target")

    def all_cells(ok):
        return np.bincount(idx[~ok], minlength=len(xyz)) == 0

    return all_cells(known), all_cells(valid & known)


def select(tag, old, base_faces, lab, g, t, v, f, rt, sky, relief, limits):
    area = np.isin(t["face"], base_faces)
    masks = np.flatnonzero(lab == old)
    sets = []
    for k in range(0, len(masks), 160000):
        ids = masks[k : k + 160000]
        xy = v[f[ids], :2].astype(float).mean(axis=1)
        y, x, ok = ext.grid.locations(xy, g)
        sets.append(ids[ok & area[y, x]])
    ids = np.concatenate(sets)
    steps = dict(original=len(base_faces), centres=len(ids))
    xyz = v[f[ids]].astype(float)
    projected, surface = ext.triangles(xyz)
    slope = limits["ground_abs_nz" if tag == "paving" else "roof_abs_nz"]
    valid = projected >= slope * surface
    xyz = xyz[valid]
    ids = ids[valid]
    steps["normal"] = len(ids)
    q = (xyz[:, :, :2] - [g["x0"], g["y0"]]) / g["step"]
    ok = (q.min(axis=(1, 2)) >= 0) & (q <= [g["nx"], g["ny"]]).all(axis=(1, 2))
    xyz = xyz[ok]
    ids = ids[ok]
    q = q[ok]
    hit = cells(q, area.shape)
    full, height = select_heights(xyz, hit, area, t, tag, relief, limits)
    steps.update(within_cells=int(full.sum()), height=int(height.sum()))
    ids = ids[height]
    first, _ = ext.geo.topdown(rt, xyz[height, :, :2].mean(axis=1), sky)
    ids = ids[first == ids]
    steps["visible"] = len(ids)
    ids = ids[anchored(f[ids], np.isin(ids, base_faces))]
    steps["anchored"] = len(ids)
    steps["retained"] = int(np.isin(ids, base_faces).sum())
    steps["added"] = len(ids) - steps["retained"]
    steps["withdrawn"] = len(base_faces) - steps["retained"]
    return ids, steps


def settings():
    directory = Path(ext.rc.__file__).parent.parent / "refine"
    return load_json(directory / "elevated.json"), load_json(
        directory / "supplement.json"
    )


def compare_inputs(
    root, coverage, options, selection, plan, train, water, patch, extent
):
    import building_instances as bi

    meta, g, t, reg, _, building = ext.raised(
        root, coverage, options, plan, train, selection
    )
    ground = ext.paving(root, coverage, options, water, patch, selection)
    src = load_json(extent / "summary.json")
    if (
        src["code"] != digest(Path(ext.__file__))
        or src["product"] != digest(root / "product/manifest.json")
        or src["selection"] != digest(selection)
        or src["split"] != "train"
        or src["roof"] != digest(train / "summary.json")
        or src["plan"] != digest(plan / "summary.json")
        or src["paving"] != digest(patch / "patch.json")
        or src["building_delta"] != digest(extent / "unknown_to_building.npz")
    ):
        raise ValueError("changed proposal")
    with np.load(extent / "unknown_to_building.npz") as d:
        if not np.array_equal(d["source_face"], building):
            raise ValueError("changed original targets")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if meta["binding"]["mesh"] != digest(Path(entry["path"])):
        raise ValueError("mesh drift")
    return src, g, t, reg, v, f, ground, building


def save(path, ids, old, prior, new):
    np.savez_compressed(
        path,
        source_face=ids,
        old=np.full(len(ids), old, np.uint8),
        old_evidence=prior,
        label=np.full(len(ids), new, np.uint8),
        evidence=np.full(len(ids), 2, np.uint8),
    )
    with np.load(path) as z:
        if (
            not np.array_equal(z["source_face"], ids)
            or not np.array_equal(z["old_evidence"], prior)
            or any(
                not np.array_equal(z[k], np.full(len(ids), val))
                for k, val in (("old", old), ("label", new), ("evidence", 2))
            )
        ):
            raise ValueError("cannot read back candidate")
    return digest(path)


def run(root, coverage, options, selection, plan, train, water, patch, extent, out):
    if out.exists():
        raise FileExistsError(out)
    src, g, t, reg, v, f, ground, building = compare_inputs(
        root, coverage, options, selection, plan, train, water, patch, extent
    )
    rt = ext.geo.scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    relief, limits = settings()
    out.mkdir(parents=True)
    results = {}
    with np.load(root / "product/faces.npz") as z:
        label = z["label_id"]
        ev = z["evidence_type"]
        for tag, old, new, base in (
            ("paving", 6, 2, ground),
            ("building", 0, 1, building),
        ):
            ids, steps = select(
                tag, old, base, label, g, t, v, f, rt, sky, relief, limits
            )
            ext.check_sources(z, ids, old)
            areas = ext.measure(rt, sky, g, t, reg, v, f, ids)
            if not np.isin(t["face"][np.isin(t["face"], ids)], base).all():
                raise ValueError("expanded centre mask")
            changed = np.isin(t["face"], ids)
            if (changed & ((reg & 1) == 0)).any():
                raise ValueError("beyond effective mask")
            prior = ev[ids]
            results[tag] = dict(
                selection=steps,
                range=areas,
                old=old,
                proposed=new,
                old_evidence=np.bincount(prior, minlength=3).tolist(),
                patch=save(out / (tag + ".npz"), ids, old, prior, new),
            )
            print(tag, steps, areas["levels"]["16"]["visible"], flush=True)
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            inputs=digest(extent / "summary.json"),
            product=src["product"],
            selection=src["selection"],
            split="train",
            changes=results,
            limits={
                k: limits[k] for k in ("ground_abs_nz", "roof_abs_nz", "ground_delta_m")
            },
            local_ground={
                k: relief[k] for k in ("min_gap_m", "max_spread_m", "max_nearest_m")
            },
            note="Conservative alternative, no product edits. Existing faces only. Projection fully covered by the original proposed cell union. Require the original class, up direction, valid local floor, all vertex heights compatible with all intersected cells, first hit at centroid, edge connectivity to an originally proposed retained face. No object or material changes. All proposed labels are inferred.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for (
        k
    ) in "root coverage options selection plan train water patch extent out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
