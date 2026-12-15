"""Evaluate frozen coarse context scores, without fitting from validation labels.

A proposal can leave the original water label only when every effective
top-view cell of its source face agrees on the same alternative. We also
report a narrow hard-ground-only trial and all abstentions. Neither trial
writes into the product or into material, instance or validation inputs.
"""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import (
    class_surface_review as review,
    coarse_context as cc,
    zone_summary as zs,
)
from scratch.m3.refine.terrain_grid import locations, xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def unanimous(ids, proposals):
    """Never split one triangle into two semantic outcomes."""
    if (
        ids.ndim != 1
        or ids.shape != proposals.shape
        or not len(ids)
        or any(v.dtype.kind not in "iu" or v.min() < 0 for v in (ids, proposals))
        or proposals.max() > 7
    ):
        raise ValueError("bad top cells")
    k, m = np.unique(ids, return_inverse=True)
    low = np.full(len(k), 8, dtype=np.uint8)
    high = np.zeros(len(k), dtype=np.uint8)
    np.minimum.at(low, m, proposals)
    np.maximum.at(high, m, proposals)
    return np.where(low == high, low, 0)[m]


def reconcile(raw, ids, faces):
    # For an effective surface crossing the acceptance boundary, any other
    # top-view cells of the same face outside the footprint are unscored.
    agreed = unanimous(ids, raw)
    outside = np.unique(faces[faces >= 0])
    return np.where(np.isin(ids, outside), 0, agreed)


def summarize(mask, stages):
    return {
        name: np.bincount(p[mask], minlength=8).tolist() for name, p in stages.items()
    }


def match(rows, recs, grid, raw_positions, source_ids, names, component):
    pos = np.array([p["xyz"] for p in recs])
    yy, xx, valid = locations(pos[:, :2], grid)
    flat = yy * grid["nx"] + xx
    ix = np.searchsorted(raw_positions, flat)
    if (
        not valid.all()
        or len(set(flat.tolist())) != len(flat)
        or len(rows) != len(recs)
        or (ix >= len(source_ids)).any()
        or not np.array_equal(raw_positions[ix], flat)
        or not np.allclose(xy_of(flat, grid), pos[:, :2], rtol=0, atol=1e-6)
    ):
        raise ValueError("shifted or duplicated controls")
    for k, (p, r, i) in enumerate(zip(rows, recs, ix, strict=True), 1):
        if (
            p["ordinal"] != k
            or r["id"] != k
            or source_ids[i] != r["face"]
            or names[component[i] - 1] != p["component"]
        ):
            raise ValueError("changed control binding")
    return ix


def read_scores(train, options, product, grid, mask, names):
    info = load_json(train / "summary.json")
    opt = load_json(options)
    link = info["inputs"]
    if (
        link["split"] != "train"
        or link["product"] != product
        or link["options"] != digest(options)
        or link["code"] != digest(Path(cc.__file__))
        or info["scores"] != digest(train / "scores_private.npz")
        or info["sources"] != digest(train / "sources_private.json")
        or info["classes"] != ["unresolved", *names[1:]]
        or opt["target"] != "water"
    ):
        raise ValueError("foreign model results")
    flat = np.flatnonzero(mask)
    mapping, centre = cc.blocks(mask, opt["spacing_m"] / grid["step"])
    sources = load_json(train / "sources_private.json")["views"]
    if len(sources) != len(centre):
        raise ValueError("unknown train controls")
    for view in sources:
        gi = [v[0] for v in view]
        if len(set(gi)) != len(gi) or any(x % 5 == 0 for x in gi):
            raise ValueError("held-out or duplicate view")
    with np.load(train / "scores_private.npz") as s:
        labels = cc.votes(s["keys"], s["scores"], s["counts"], opt, len(names) - 1)
        if (
            not np.array_equal(labels, s["labels"])
            or not np.array_equal(flat, s["flat"])
            or not np.array_equal(mapping, s["index"])
            or not np.array_equal(centre, s["centre"])
            or not np.array_equal([len(x) for x in sources], s["counts"])
            or np.bincount(labels[mapping], minlength=len(names)).tolist()
            != info["grid_votes"]
        ):
            raise ValueError("score-table drift")
    return labels[mapping], info


def run(root, coverage, train, options, review_dir, judgements, out):
    if out.exists():
        raise FileExistsError(out)
    doc, g, t, reg, lab, ev = zs.verify(root, coverage)
    product = digest(root / "product/manifest.json")
    base = load_json(review_dir / "summary.json")
    observations = load_json(judgements)
    projection = review_dir / "projection_private.json"
    if (
        base["product"] != product
        or base["class_id"] != 6
        or doc["classes"][6] != "water"
        or doc["classes"][2] != "hard_ground"
        or base["split"] != "val"
        or base["code"] != digest(Path(review.__file__))
        or digest(projection) != base["projection"]
        or observations["inspection"]["source"] != digest(review_dir / "summary.json")
        or base["samples"]
        != [
            {k: v for k, v in row.items() if k != "photo"}
            for row in observations["samples"]
        ]
    ):
        raise ValueError("unbound validation data")
    mask = ((reg & 1) > 0) & (lab == 6)
    ids = t["face"][mask]
    index, names = review.areas(mask, (reg & 2) > 0)
    prediction, info = read_scores(train, options, product, g, mask, doc["classes"])
    strict = reconcile(prediction, ids, t["face"][(lab == 6) & ~mask])
    only_paved = np.where(strict == 2, 2, 6)
    broad = np.where(strict == 0, 6, strict)
    stages = dict(
        blocks=prediction, face_agreement=strict, proposed=broad, paved_only=only_paved
    )
    groups = {}
    core = (reg[mask] & 2) > 0
    zones = {
        k: summarize(m, stages)
        for k, m in [("E", np.ones_like(core)), ("EC", core), ("outside", ~core)]
    }
    for ix, key in enumerate(names, 1):
        if (index == ix).sum() != base["components"][key]["total"]:
            raise ValueError("area mismatch")
        groups[key] = summarize(index == ix, stages)
    recs = load_json(projection)["records"]
    rows = observations["samples"]
    fixed = match(rows, recs, g, np.flatnonzero(mask), ids, names, index)
    paired = []
    for p, i, r in zip(rows, fixed, recs, strict=True):
        j = int(np.flatnonzero(mask)[i])
        if abs(t["top"].flat[j] - r["xyz"][2]) > 1e-4:
            raise ValueError("wrong surface")
        paired.append(
            dict(
                ordinal=p["ordinal"],
                photo=p["photo"],
                component=p["component"],
                **{k: int(v[i]) for k, v in stages.items()},
            )
        )
    by_photo = {
        k: summarize(
            np.array([p["photo"] == k for p in paired]),
            {s: v[fixed] for s, v in stages.items()},
        )
        for k in sorted(set(p["photo"] for p in paired))
    }
    report = dict(
        code=digest(Path(__file__)),
        product=product,
        context=info,
        review=digest(judgements),
        classes=info["classes"],
        cell_m2=g["step"] ** 2,
        regions=zones,
        components=groups,
        comparisons=paired,
        by_photo=by_photo,
        faces=dict(
            total=int(len(np.unique(ids))),
            broad=int(len(np.unique(ids[broad != 6]))),
            paved_only=int(len(np.unique(ids[only_paved == 2]))),
        ),
        note="Two fixed diagnostic alternatives. Zero at block or face level means abstain. Keep original water on abstentions. Paved-only can replace water with hard ground exclusively. Validation was used to identify the issue, not to train the classifier. Neither trial writes original layers. Comparisons are correlated and not an accuracy estimate.",
    )
    publish(out, report)
    print(report["faces"])
    print(zones["EC"]["face_agreement"], zones["outside"]["face_agreement"])
    for k in ("play", "water"):
        print(k, by_photo.get(k, {}).get("paved_only"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in "root coverage train options review_dir judgements out".split():
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
