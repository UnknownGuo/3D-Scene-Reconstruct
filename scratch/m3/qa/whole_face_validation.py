"""Compare existing proposal and whole-face variant on identical validation rays.

No test views, no rewrites. A separate spatial check excludes earlier anchors.
Public output includes counts only. Photographs remain with the local reviewer.
"""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import (
    whole_face_review as wf,
    class_surface_review as cr,
    proposal_cards,
)
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

ext = wf.ext
tv = ext.cp.tv
pr = tv.pr


def changes(delta, lab, ev, old, new):
    if set(delta.keys()) != {"source_face", "old", "old_evidence", "label", "evidence"}:
        raise ValueError("unknown patch format")
    ids = delta["source_face"]
    if (
        ids.ndim != 1
        or not len(ids)
        or any(x.shape != ids.shape or x.dtype.kind not in "ui" for x in delta.values())
        or ids.min() < 0
        or ids.max() >= len(lab)
        or np.any(ids[1:] <= ids[:-1])
        or (old, new) not in {(0, 1), (6, 2)}
        or not np.all(delta["old"] == old)
        or not np.all(delta["label"] == new)
        or not np.all(delta["evidence"] == 2)
        or not np.array_equal(delta["old"], lab[ids])
        or not np.array_equal(delta["old_evidence"], ev[ids])
    ):
        raise ValueError("incompatible proposal")
    return ids


def read_proposals(root, train_selection, paving, extent, whole):
    product = digest(root / "product/manifest.json")
    first, rev, water = [
        load_json(p)
        for p in (
            extent / "summary.json",
            whole / "summary.json",
            paving / "patch.json",
        )
    ]
    if (
        any(
            r["product"] != product
            or r["split"] != "train"
            or r["selection"] != digest(train_selection)
            for r in [first, rev, water]
        )
        or rev["inputs"] != digest(extent / "summary.json")
        or first["paving"] != digest(paving / "patch.json")
        or rev["code"] != digest(Path(wf.__file__))
        or first["code"] != digest(Path(ext.__file__))
        or water["code"] != digest(Path(ext.cp.__file__))
    ):
        raise ValueError("different train/mesh/implementation")
    records = {}
    with np.load(root / "product/faces.npz") as f:
        lab, ev = f["label_id"], f["evidence_type"]
        for name, old, new, source, key in (
            ("paving", 6, 2, paving / "water_to_paving.npz", water["patch"]),
            (
                "building",
                0,
                1,
                extent / "unknown_to_building.npz",
                first["building_delta"],
            ),
        ):
            result = rev["changes"][name]
            for method, loc, sha in (
                ("centres", source, key),
                ("whole", whole / (name + ".npz"), result["patch"]),
            ):
                if digest(loc) != sha:
                    raise ValueError("changed patch")
                with np.load(loc) as z:
                    ids = changes(z, lab, ev, old, new)
                ext.check_sources(f, ids, old)
                records[name + "_" + method] = (ids, old, new)
            prev = records[name + "_centres"][0]
            stats = result["selection"]
            if (
                len(ids) != stats["anchored"]
                or len(prev) != stats["original"]
                or np.intersect1d(prev, ids).size != stats["retained"]
            ):
                raise ValueError("inconsistent patch counts")
    return records


def audit(matrix, expected, old, new):
    if (
        matrix.shape != (8, 8, 8)
        or matrix.dtype.kind not in "iu"
        or np.any(matrix < 0)
        or not np.array_equal(matrix.sum(2), expected)
    ):
        raise ValueError("validation population changed")
    delta = matrix[:, old, new]
    if not np.array_equal(
        delta, matrix.sum((1, 2)) - np.trace(matrix, axis1=1, axis2=2)
    ):
        raise ValueError("unrelated edits")
    status = pr.measure(matrix)
    status.update(
        changed_by_reference=delta.tolist(),
        no_reference=int(delta[0]),
        agree_before=int(np.trace(expected[1:, 1:])),
        agree_after=int(np.trace(matrix.sum(1)[1:, 1:])),
    )
    if (
        status["changed"] != int(delta[1:].sum())
        or status["agree_after"] - status["agree_before"] != status["net_agreement"]
        or status["gained"] != delta[new]
        or status["lost"] != (delta[old] if old else 0)
        or status["net_conflict"] + status["net_unknown"] + status["net_agreement"] != 0
    ):
        raise ValueError("broken reference totals")
    return status


def replay(coverage, views, directory, items, obj, original, rt, records, info):
    grid, regions = pr.geometry.grid_data(coverage)
    joint = {
        k: {zone: np.zeros((8, 8, 8), np.int64) for zone in pr.ZONES} for k in records
    }
    alternate = {}
    counts = {k: [] for k in records}
    for k, (ids, old, new) in records.items():
        if not np.all(original[ids] == old):
            raise ValueError("foreign labels")
        alt = original.copy()
        alt[ids] = new
        alternate[k] = alt
    for cam, lab, _, _ in pr.holdout.masks(
        items, views, directory, obj.table, "val", None
    ):
        idx, ref, hits, _ = pr.holdout.cast_grid(
            rt, cam, lab, grid, regions, info["step"]
        )
        for zone in pr.ZONES:
            use = hits[zone]
            ix = idx[use]
            for k, alt in alternate.items():
                block = tv.joint(ref[use], original[ix], alt[ix])
                joint[k][zone] += block
                if zone == "E":
                    counts[k].append(pr.measure(block))
    results = {}
    for k, mat in joint.items():
        _, old, new = records[k]
        if len(counts[k]) != len(items) or not np.array_equal(
            mat["E"], mat["EC"] + mat["outside"]
        ):
            raise ValueError("incomplete replay")
        zones = {
            z: audit(
                m,
                np.asarray(
                    info["regions"][z]["product"]["confusion_ref_by_prediction"]
                ),
                old,
                new,
            )
            for z, m in mat.items()
        }
        if any(
            sum(x[a] for x in counts[k]) != zones["E"][a]
            for a in ("reference", "gained", "lost", "changed")
        ):
            raise ValueError("missing views")
        results[k] = dict(
            regions=zones,
            positive=sum(x["net_agreement"] > 0 for x in counts[k]),
            negative=sum(x["net_agreement"] < 0 for x in counts[k]),
        )
    return results


def strata(records):
    groups = {}
    for name in ("paving", "building"):
        p = records[name + "_centres"][0]
        w = records[name + "_whole"][0]
        groups[name + "_retained"] = np.intersect1d(p, w)
        groups[name + "_added"] = np.setdiff1d(w, p)
        groups[name + "_withdrawn"] = np.setdiff1d(p, w)
    ids = np.concatenate(list(groups.values()))
    if len(ids) != len(np.unique(ids)):
        raise ValueError("overlapping proposals")
    return (
        groups,
        ids,
        np.repeat(np.arange(1, len(groups) + 1), [len(z) for z in groups.values()]),
    )


def exclude(history, product):
    old = []
    refs = []
    for path in history:
        tag = load_json(path / "summary.json")
        file = path / (
            "projection_private.json" if "projection" in tag else "anchors_private.json"
        )
        raw = load_json(file)
        if "projection" in tag:
            if (
                tag["projection"] != digest(file)
                or tag["split"] != "val"
                or tag["product"] != product
            ):
                raise ValueError("bad photo exclusions")
            old.extend(raw["records"])
        else:
            if (
                raw.get("sources", raw.get("records")) != digest(path / "summary.json")
                or raw["product"] != product
            ):
                raise ValueError("bad anchor exclusions")
            old.extend(raw["points"])
        refs.append(digest(file))
    if len(set(refs)) != len(history):
        raise ValueError("repeated exclusions")
    return old, refs


def pairs(obj, items, rt, records, history, opt, product, out):
    groups, ids, bins = strata(records)
    old, refs = exclude(history, product)
    tri = obj.v[obj.f[ids]].astype(float)
    positions = tri.mean(axis=1)
    normals = cr.sp.check_xyz(tri, positions)
    counts, views = cr.sp.visible(positions, ids, normals, items, rt, opt)
    paired = np.array([bool(p) for p in views])
    selected = cr.choose(ids, positions, bins, paired, old, opt)
    rows = []
    private = []
    keys = list(groups)
    for i, j in enumerate(selected, 1):
        private.append(
            dict(id=i, face=int(ids[j]), xyz=positions[j].tolist(), pair=views[j])
        )
        rows.append(
            dict(ordinal=i, group=keys[bins[j] - 1], eligible=int(counts[j, 3]))
        )
    plates = proposal_cards.draw(out, items, private, size=217) if private else {}
    publish(out / "projection_private.json", dict(records=private, plates=plates))
    totals = {}
    for i, k in enumerate(keys, 1):
        mask = bins == i
        totals[k] = dict(
            faces=int(mask.sum()),
            paired=int(paired[mask].sum()),
            sampled=int(mask[selected].sum()),
        )
    return dict(
        groups=totals,
        exclusions=refs,
        previous=len(old),
        points=rows,
        plates=plates,
        projection=digest(out / "projection_private.json"),
        options=opt,
    )


def run(
    root,
    coverage,
    train_selection,
    paving,
    extent,
    whole,
    frozen,
    selection,
    views,
    directory,
    opts,
    out,
    history,
):
    import cv2

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    records = read_proposals(root, train_selection, paving, extent, whole)
    obj, variants = pr.holdout.load_scene(root)
    original, _ = variants["product"]
    items = pr.evaluation.load(frozen, selection, views, "val")
    base = root / "val_consistency"
    info = load_json(base / "consistency.json")
    product = digest(root / "product/manifest.json")
    required = dict(
        run=digest(Path(pr.holdout.__file__)),
        product=product,
        images=digest(views / "views.json"),
        masks=digest(directory / "evaluation.json"),
        grid=digest(coverage / "coverage_masks.npz"),
        summary=digest(coverage / "coverage_summary.json"),
        per_view=digest(base / "per_view.csv"),
        split="val",
        lock=None,
        views=len(items),
        classes=load_json(root / "product/manifest.json")["classes"],
    )
    if any(info[k] != v for k, v in required.items()):
        raise ValueError("unbound validation cohort")
    rt = pr.geometry.scene(obj.v, obj.f)
    out.mkdir(parents=True)
    positions = pairs(obj, items, rt, records, history, load_json(opts), product, out)
    print("paired sites", len(positions["points"]), flush=True)
    result = replay(coverage, views, directory, items, obj, original, rt, records, info)
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            source=digest(whole / "summary.json"),
            split="val",
            n_views=len(items),
            baseline=digest(base / "consistency.json"),
            product=product,
            step=info["step"],
            classes=info["classes"],
            replay=result,
            sample=positions,
            note="Matched validation rays on frozen alternatives scored separately. Reference masks are related to the voting method. Also inspect two different directions per selected face centroid. Reused photos are possible. No independent accuracy or test evaluation.",
        ),
    )
    print("done", len(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage train_selection paving extent whole frozen selection views directory opts out".split():
        p.add_argument(k, type=Path)
    p.add_argument("history", nargs="+", type=Path)
    run(**vars(p.parse_args()))
