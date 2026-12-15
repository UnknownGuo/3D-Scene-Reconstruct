"""Measure the footprint of candidate changes independently of proposal centres.

The sum of projected triangle areas is an upper bound. For visible area cast
against the entire original mesh, at even subdivisions (excluding the input
centre). All proposals are training-only and do not modify the product.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import context_patch as cp, raised_context as rc
from scratch.m3.refine import geometry as geo, terrain_grid as grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def raised(root, coverage, options, plan, train, selection):
    meta, g, t, reg, group, links = rc.screen(root, coverage, options)
    info = load_json(train / "summary.json")
    cfg = load_json(options)
    if (
        links != load_json(plan / "summary.json")["source"]
        or info["source"] != digest(plan / "summary.json")
        or info["product"] != links["product"]
        or info["split"] != "train"
        or info["selection"] != digest(selection)
        or info["code"] != links["code"]
        or info["classes"] != ["unresolved", *meta["classes"][1:]]
        or info["classes"][1] != "building"
        or info["scores"] != digest(train / "scores_private.npz")
        or info["sources"] != digest(train / "sources_private.json")
    ):
        raise ValueError("inconsistent training sources")
    views = load_json(train / "sources_private.json")["views"]
    mask = group > 0
    ids = t["face"][mask]
    index, center = rc.cc.blocks(mask, cfg["spacing_m"] / g["step"])
    if len(views) != len(center) or len(views) != info["sites"]:
        raise ValueError("training location mismatch")
    for rows in views:
        k = [v[0] for v in rows]
        if any(n % 5 == 0 for n in k) or len(set(k)) != len(k):
            raise ValueError("held-out or duplicated frame")
    with np.load(train / "scores_private.npz") as f:
        labels = rc.cc.votes(f["keys"], f["scores"], f["counts"], cfg, 7)
        whole = rc.cmp.reconcile(
            labels[index], ids, t["face"][(~mask) & (t["face"] >= 0)]
        )
        if (
            not np.array_equal(np.flatnonzero(mask), f["flat"])
            or not np.array_equal(index, f["index"])
            or not np.array_equal(center, f["center"])
            or not np.array_equal([len(v) for v in views], f["counts"])
            or not np.array_equal(labels, f["votes"])
            or not np.array_equal(whole, f["whole"])
            or np.bincount(whole, minlength=8).tolist() != info["total"]
        ):
            raise ValueError("training score drift")
    faces = np.unique(ids[whole == 1])
    if not np.array_equal(np.isin(ids, faces), whole == 1):
        raise ValueError("mixed per-face verdicts")
    return meta, g, t, reg, group, faces


def paving(root, coverage, options, train, patch, selection):
    *_, faces, prior, _ = cp.source(root, coverage, train, options)
    doc = load_json(patch / "patch.json")
    path = patch / "water_to_paving.npz"
    if (
        doc["code"] != digest(Path(cp.__file__))
        or doc["product"] != digest(root / "product/manifest.json")
        or doc["inputs"] != digest(train / "summary.json")
        or doc["split"] != "train"
        or doc["patch"] != digest(path)
        or doc["selection"] != digest(selection)
        or doc["changed_faces"] != len(faces)
    ):
        raise ValueError("foreign paving proposal")
    with np.load(path) as delta:
        cp.verify_delta(delta, faces, prior)
    return faces


def triangles(xyz):
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (3, 3)
        or not len(xyz)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("expected finite triangles")
    p = xyz.astype(float)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    areas = np.linalg.norm(n, axis=1) * 0.5
    if np.any(areas <= 0):
        raise ValueError("zero area")
    return np.abs(n[:, 2]) * 0.5, areas


def bounds(xyz, g):
    """Superset of all grid cells touched by the projected triangles."""
    q = (xyz[:, :, :2] - [g["x0"], g["y0"]]) / g["step"]
    low = np.floor(q.min(1)).astype(int)
    high = np.floor(q.max(1)).astype(int)
    if np.any(low < 0) or np.any(high >= [g["nx"], g["ny"]]):
        raise ValueError("candidate extends beyond survey")
    hit = np.zeros((g["ny"], g["nx"]), bool)
    for (x, y), (i, j) in zip(low, high, strict=True):
        hit[y : j + 1, x : i + 1] = True
    return np.flatnonzero(hit)


def subpoints(n):
    if type(n) is not int or n < 2 or n % 2:
        raise ValueError("use an even factor excluding centre")
    a = (np.arange(n) + 0.5) / n - 0.5
    return np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)


def measure(rt, sky, g, t, reg, v, f, faces, levels=(2, 4, 8, 16)):
    if (
        faces.ndim != 1
        or not len(faces)
        or faces.dtype.kind not in "ui"
        or faces.min() < 0
        or faces.max() >= len(f)
        or np.any(faces[1:] <= faces[:-1])
    ):
        raise ValueError("invalid face set")
    xyz = v[f[faces]].astype(float)
    projected, area = triangles(xyz)
    keys = bounds(xyz, g)
    xy = grid.xy_of(keys, g)
    lookup = np.zeros(len(f) + 1, bool)
    lookup[faces] = True  # miss sentinel -1 is always False
    expected = t["face"].ravel()[keys]
    first, _ = geo.topdown(rt, xy, sky)
    if (
        not np.array_equal(lookup[expected], lookup[first])
        or lookup[first].sum() != lookup[t["face"]].sum()
    ):
        raise ValueError("original centre replay failed")
    codes = reg.ravel()[keys] & 3
    zones = dict(
        E=(codes & 1) > 0, EC=codes == 3, outside=codes == 1, beyond=(codes & 1) == 0
    )
    centre = lookup[first]
    cell = g["step"] ** 2

    def record(count, den):
        return {
            name: float(count[test].sum() * cell / den) for name, test in zones.items()
        }

    levels_data = {}
    for n in levels:
        offsets = subpoints(n) * g["step"]
        values = []
        for i in range(0, len(xy), max(1, 160000 // len(offsets))):
            pts = xy[i : i + max(1, 160000 // len(offsets)), None, :] + offsets
            ids, _ = geo.topdown(rt, pts.reshape(-1, 2), sky)
            values.append(lookup[ids].reshape(len(pts), -1))
        flags = np.vstack(values)
        samples = flags.sum(1)
        starts = flags.sum(0) * cell
        levels_data[str(n)] = dict(
            step_m=g["step"] / n,
            rays=flags.size,
            visible=record(samples, n * n),
            inside_selection=float(samples[centre].sum() * cell / (n * n)),
            beyond_selection=float(samples[~centre].sum() * cell / (n * n)),
            phase_min_m2=float(starts.min()),
            phase_max_m2=float(starts.max()),
        )
    return dict(
        faces=len(faces),
        centres=record(centre, 1),
        xy_sum_m2=float(projected.sum()),
        surface_sum_m2=float(area.sum()),
        levels=levels_data,
    )


def check_sources(data, ids, old):
    if (
        not np.all(data["label_id"][ids] == old)
        or any(
            np.any(data[name][ids])
            for name in ("building_instance_id", "vehicle_candidate_id")
        )
        or not np.isin(data["evidence_type"][ids], [0] if old == 0 else [1, 2]).all()
    ):
        raise ValueError("original label, evidence or object changed")


def run(root, coverage, options, selection, plan, train, water, patch, out):
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    meta, g, t, reg, group, building = raised(
        root, coverage, options, plan, train, selection
    )
    ground = paving(root, coverage, options, water, patch, selection)
    if not len(building) or not len(ground) or np.intersect1d(ground, building).size:
        raise ValueError("invalid targets")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if meta["binding"]["mesh"] != digest(Path(entry["path"])):
        raise ValueError("mesh drift")
    rt = geo.scene(v, f)
    sky = float(v[:, 2].max() + 50.0)
    report = {}
    with np.load(root / "product/faces.npz") as d:
        raw, raw_ev = d["raw_label_id"], d["raw_evidence_type"]
        for tag, faces, old, new in (
            ("paving", ground, 6, 2),
            ("building", building, 0, 1),
        ):
            check_sources(d, faces, old)
            record = measure(rt, sky, g, t, reg, v, f, faces)
            record.update(
                old=old,
                inferred=new,
                original_votes=np.bincount(raw[faces], minlength=8).tolist(),
                original_evidence=np.bincount(raw_ev[faces], minlength=3).tolist(),
            )
            report[tag] = record
            print(tag, len(faces), record["levels"]["16"]["visible"], flush=True)
    out.mkdir(parents=True)
    dest = out / "unknown_to_building.npz"
    np.savez_compressed(
        dest,
        source_face=building,
        old=np.zeros_like(building, dtype=np.uint8),
        old_evidence=np.zeros_like(building, dtype=np.uint8),
        label=np.ones_like(building, dtype=np.uint8),
        evidence=np.full(len(building), 2, np.uint8),
    )
    with np.load(dest) as d:
        if not np.array_equal(d["source_face"], building) or any(
            not np.array_equal(d[k], np.full(len(building), x))
            for k, x in (("label", 1), ("evidence", 2), ("old", 0), ("old_evidence", 0))
        ):
            raise ValueError("invalid provisional change")
    publish(
        out / "summary.json",
        dict(
            product=digest(root / "product/manifest.json"),
            selection=digest(selection),
            split="train",
            code=digest(Path(__file__)),
            roof=digest(train / "summary.json"),
            plan=digest(plan / "summary.json"),
            paving=digest(patch / "patch.json"),
            building_delta=digest(dest),
            classes=meta["classes"],
            changes=report,
            centres_step_m=g["step"],
            note="Both are diagnostic proposals. Areas in m2. Each n samples n by n subcell centres, never the proposal centres, over all XY bounding boxes. First hits use the complete original mesh. Phase range is across translated original grids, not a confidence interval. No new faces, IDs, material changes or product edits.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage options selection plan train water patch out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
