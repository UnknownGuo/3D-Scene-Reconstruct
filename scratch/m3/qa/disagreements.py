"""Audit exactly the faces whose disposition changes after a cross-region swap."""

import argparse
from pathlib import Path
import numpy as np

from scratch.m3.qa import proposal_cards as cards, transfer
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation, holdout


def cohort(source, root, bundle, lab):
    ref = load_json(source / "transfer.json")
    if (
        ref["code"] != digest(Path(transfer.__file__))
        or ref["swap"] != digest(source / "swap.npz")
        or ref["target"] != digest(root / "probe/probe.json")
        or load_json(root / "probe/probe.json")["binding"] != bundle.binding
    ):
        raise ValueError("invalid swap")
    with np.load(source / "swap.npz") as z:
        ids = z["face"]
        remote = z["remote"]
        votes = z["vote"]
    if (
        remote.dtype != bool
        or len(set(ids)) != len(ids)
        or np.any(ids < 0)
        or np.any(ids >= len(bundle.f))
        or not np.isin(votes, [0, 1, 3]).all()
        or not np.isin(lab[ids], [0, 1, 3]).all()
    ):
        raise ValueError("inconsistent vote space")
    changed = remote & (lab[ids] != votes)
    return ids[changed], votes[changed]


def run(root, source, frozen, selection, views, options, out):
    bundle, variants = holdout.load_scene(root)
    lab = variants["product"][0]
    ids, pred = cohort(source, root, bundle, lab)
    items = evaluation.load(frozen, selection, views, "val")
    opt = load_json(options)
    points, choices = cards.pairs(bundle, ids, items, opt)
    valid = np.asarray(list(map(bool, choices)), bool)
    tri = bundle.v[bundle.f[ids]]
    areas = (
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        * 0.5
    )
    # Sample both directions of abstention independently, before reading photographs.
    st = np.where(lab[ids] == 0, 1, np.where(pred == 0, 2, 3))
    take = cards.spaced(points, st, valid, areas, opt)
    rows = [
        dict(id=i + 1, face=int(ids[j]), pair=choices[j]) for i, j in enumerate(take)
    ]
    out.mkdir(parents=True, exist_ok=False)
    plates = cards.draw(out, items, rows)
    publish(
        out / "samples.json",
        dict(
            code=digest(Path(__file__)),
            cards=digest(Path(cards.__file__)),
            product=digest(root / "product/manifest.json"),
            swap=digest(source / "transfer.json"),
            views=digest(views / "views.json"),
            options=opt,
            faces=len(ids),
            visible=int(valid.sum()),
            visible_area_m2=float(areas[valid].sum()),
            candidate_area_m2=float(areas.sum()),
            rows=rows,
            plates=plates,
        ),
    )
    print("disagreements", len(rows), len(plates), digest(out / "samples.json"))


def counts(reading, pred):
    if (
        not np.isin(reading, range(8)).all()
        or not np.isin(pred, [0, 1, 3]).all()
        or pred.shape != reading.shape
    ):
        raise ValueError("inconsistent labels")
    return dict(
        agreement=int(((reading > 0) & (reading == pred)).sum()),
        disagreement=int(((reading > 0) & (pred > 0) & (reading != pred)).sum()),
        abstain=int(((reading > 0) & (pred == 0)).sum()),
        unclear=int((reading == 0).sum()),
    )


def score(root, source, samples, reading, out):
    info = load_json(samples / "samples.json")
    study = load_json(reading)
    if (
        info["code"] != digest(Path(__file__))
        or info["cards"] != digest(Path(cards.__file__))
        or info["product"] != digest(root / "product/manifest.json")
        or info["swap"] != digest(source / "transfer.json")
        or study["samples"] != digest(samples / "samples.json")
        or len(study["labels"]) != len(info["rows"])
        or not set(study["labels"]) <= set("1234567?")
        or any(digest(samples / k) != v for k, v in info["plates"].items())
        or out.exists()
    ):
        raise ValueError("unbound readings")
    scene, variants = holdout.load_scene(root)
    lab = variants["product"][0]
    ids, votes = cohort(source, root, scene, lab)
    lookup = dict(zip(map(int, ids), map(int, votes), strict=True))
    order = np.array([r["face"] for r in info["rows"]], int)
    if len(set(order)) != len(order) or any(
        row["id"] != i + 1 for i, row in enumerate(info["rows"])
    ):
        raise ValueError("changed blind ordering")
    other = np.array([lookup[i] for i in order], int)
    reference = np.array([int(i) if i != "?" else 0 for i in study["labels"]])
    result = dict(
        samples=study["samples"],
        reading=digest(reading),
        local=counts(reference, lab[order]),
        transfer=counts(reference, other),
        by_class=np.bincount(reference, minlength=8).tolist(),
        note="Only geographically separated disagreements visible in at least two validation views. Not a global score. Visual agent labels, not independently surveyed truth.",
    )
    publish(out, result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    for key, args in [
        ("make", "root source frozen selection views options out"),
        ("score", "root source samples reading out"),
    ]:
        cmd = sub.add_parser(key)
        for a in args.split():
            cmd.add_argument(a, type=Path)
    kw = vars(p.parse_args())
    fn = run if kw.pop("task") == "make" else score
    fn(**kw)
