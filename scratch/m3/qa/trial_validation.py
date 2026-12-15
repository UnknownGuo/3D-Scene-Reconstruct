"""Existing validation rays and earlier photo readings. Never select training input here.

Use the identical ray population as val_consistency, check its full marginal
including no reference, and retain gains, losses and unresolved pairs separately.
The photo readings motivated these checks, so do not use them as a test score.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import paired_review as pr, body_trial as trial
from scratch.m3.train_workspace import digest
from scratch.m3.rf.solve import load_json, publish


def joint(ref, orig, after):
    if any(
        v.ndim != 1
        or v.shape != ref.shape
        or v.dtype.kind not in "ui"
        or np.any((v < 0) | (v > 7))
        for v in (ref, orig, after)
    ):
        raise ValueError("bad transition class")
    return np.bincount(
        (ref.astype(np.int64) * 8 + orig) * 8 + after, minlength=512
    ).reshape(8, 8, 8)


def reconcile(tables, prior):
    if not np.array_equal(tables["E"], tables["EC"] + tables["outside"]):
        raise ValueError("inconsistent regions")
    zones = {}
    for key in pr.ZONES:
        m = tables[key]
        base = m.sum(axis=2)
        if not np.array_equal(
            base, prior[key]["product"]["confusion_ref_by_prediction"]
        ):
            raise ValueError("different validation rays")
        res = pr.measure(m)
        res.update(
            agreement_before=int(np.trace(base[1:, 1:])),
            agreement_after=int(np.trace(m.sum(axis=1)[1:, 1:])),
            no_reference_changed=int(m[0].sum() - np.trace(m[0])),
            changes_by_reference=[
                [int(k), int(m[k, 1, 3]), int(m[k, 1, 0])] for k in range(8)
            ],
        )
        if (
            res["net_agreement"] != res["gained"] - res["lost"]
            or res["net_agreement"] != res["agreement_after"] - res["agreement_before"]
            or sum(sum(r[1:]) for r in res["changes_by_reference"])
            != res["no_reference_changed"] + res["changed"]
        ):
            raise ValueError("unexpected transitions")
        zones[key] = res
    return zones


def compare_pairs(points, readings, index, labels, alts):
    if len(readings) != len(points) or len({p["id"] for p in points}) != len(points):
        raise ValueError("missing or repeated readings")
    results = {
        name: {
            k: {"building": 0, "tree": 0, "unknown": 0}
            for k in ("tree", "building", "unclear")
        }
        for name in alts
    }
    for pt, row in zip(points, readings, strict=True):
        j = pt["face"]
        if (
            pt["id"] != row["id"]
            or not 0 <= j < len(index)
            or not pt["core"]
            or pt["core"] != index[j]
            or labels[j] != 1
            or bool(row["pair"]) != (row["reading"] is not None)
        ):
            raise ValueError("mismatched surface")
        if not row["pair"]:
            continue
        truth = {
            "roof": "building",
            "wall": "building",
            "tree": "tree",
            "unclear": "unclear",
        }[row["reading"]]
        for name, lab in alts.items():
            results[name][truth][
                {0: "unknown", 1: "building", 3: "tree"}[int(lab[j])]
            ] += 1
    return results


def replay(folder, product, bdir, labels, ev):
    info = load_json(folder / "trial.json")
    path = folder / "trial.npz"
    catalog = load_json(bdir / "catalog.json")
    if (
        info["product"] != product
        or info["code"] != digest(Path(trial.__file__))
        or info["sha256"] != digest(path)
        or catalog["sha256"] != digest(bdir / "cores.npz")
    ):
        raise ValueError("foreign trial")
    with (
        np.load(bdir / "cores.npz", allow_pickle=False) as c,
        np.load(path, allow_pickle=False) as data,
    ):
        index = c["candidate"]
        ids = data["ids"]
        if (
            index.shape != labels.shape
            or ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any((ids < 0) | (ids >= len(index)))
            or not np.array_equal(ids, np.unique(ids))
            or not np.array_equal(data["core"], index[ids])
        ):
            raise ValueError("mismatched selection")
        votes = np.where(labels == 1, 0, -1).astype("i1")
        votes[ids] = data["votes"]
        conflict = np.isin(index, info["flagged"])
        review = np.isin(index, info["review"])
        if (
            not np.array_equal(ids, np.flatnonzero((votes == 3) | conflict | review))
            or not np.array_equal(conflict[ids], data["conflict"])
            or not np.array_equal(review[ids], data["review"])
        ):
            raise ValueError("trial mask mismatch")
    alts = {}
    for name, alt, ev2 in trial.variants(labels, ev, votes, conflict):
        change = labels != alt
        row = info["changes"][name]
        if (
            int(change.sum()),
            int((alt[change] == 0).sum()),
            int((ev[change] == 1).sum()),
        ) != (row["changed"], row["unknown"], row["previously_observed"]):
            raise ValueError("trial counts changed")
        alts[name] = alt
    return index, alts


def run(
    root,
    coverage,
    frozen,
    selection,
    views,
    directory,
    folder,
    first,
    additional,
    reading,
    out,
):
    if out.exists():
        raise FileExistsError(out)
    items = pr.evaluation.load(frozen, selection, views, "val")
    b, variants = pr.holdout.load_scene(root)
    labels, ev = variants["product"]
    meta = load_json(root / "product/manifest.json")
    base = root / "val_consistency"
    info = load_json(base / "consistency.json")
    product = digest(root / "product/manifest.json")
    prior = dict(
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
        classes=meta["classes"],
    )
    if any(info[k] != v for k, v in prior.items()):
        raise ValueError("different validation manifest")
    index, alts = replay(folder, product, root / "bodies2", labels, ev)
    pts = []
    reads = []
    doc = load_json(reading)
    for key, path in (("first", first), ("additional", additional)):
        p = load_json(path)
        q = doc[key]
        if (
            p["product"] != product
            or doc["product"] != product
            or q["product"] != product
            or q["split"] != "val"
            or q["anchors"] != digest(path)
            or q["n_views"] != len(items)
            or q["views"] != digest(views / "binding.json")
        ):
            raise ValueError("different paired review " + key)
        pts.extend(p["points"])
        reads.extend(q["points"])
    photos = compare_pairs(pts, reads, index, labels, alts)
    print("replayed baseline and photo pairs", photos, flush=True)
    grid, regions = pr.geometry.grid_data(coverage)
    rt = pr.geometry.scene(b.v, b.f)
    totals = {k: {z: np.zeros((8, 8, 8), np.int64) for z in pr.ZONES} for k in alts}
    changes = {k: [] for k in alts}
    for i, (cam, lab, _, _) in enumerate(
        pr.holdout.masks(items, views, directory, b.table, "val", None), 1
    ):
        idx, ref, hits, _ = pr.holdout.cast_grid(
            rt, cam, lab, grid, regions, info["step"]
        )
        for z in pr.ZONES:
            use = hits[z]
            ix = idx[use]
            raw = labels[ix]
            ref0 = ref[use]
            for name, v in alts.items():
                mat = joint(ref0, raw, v[ix])
                totals[name][z] += mat
                if z == "E":
                    changes[name].append(pr.measure(mat))
        if i % 25 == 0:
            print(i, flush=True)
    results = {}
    for name, v in alts.items():
        z = reconcile(totals[name], info["regions"])
        counts = changes[name]
        if len(counts) != len(items) or any(
            sum(row[key] for row in counts) != z["E"][key]
            for key in ("changed", "gained", "lost", "reference")
        ):
            raise ValueError("view coverage mismatch")
        by_view = dict(
            changed=sum(x["changed"] > 0 for x in counts),
            positive=sum(x["net_agreement"] > 0 for x in counts),
            negative=sum(x["net_agreement"] < 0 for x in counts),
        )
        results[name] = dict(regions=z, photos=photos[name], by_view=by_view)
        print(name, by_view, z["E"], flush=True)
    publish(
        out,
        dict(
            code=digest(Path(__file__)),
            product=product,
            trial=digest(folder / "trial.json"),
            baseline=digest(base / "consistency.json"),
            review=digest(reading),
            split="val",
            views=len(items),
            label_names=meta["classes"],
            grid_step=info["step"],
            variants=results,
            key=["reference_class", "building_to_tree", "building_to_unknown"],
            note="Paired diagnostic only. Zero proposal excluded from gain/loss. Counts reflect repeated validation rays, not area or independent truth. Photos reuse earlier paired readings and cannot be used as a fresh test. No instance or geometric change.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage frozen selection views directory folder first additional reading out".split():
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
