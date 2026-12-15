"""Compare changes at identical validation rays and prepare blinded, paired close-ups.

Only the validation partition can be loaded. No evaluation output is a model input.
The two diagnostics have different populations: individual sampled rays with a 2D
proposal versus spatially separated visible surface changes, stratified by method.
"""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import proposal_cards
from scratch.m3.refine import geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import evaluation, holdout

ZONES = ("E", "EC", "outside")
METHODS = (
    "unchanged",
    "roof",
    "roof_abstention",
    "tree_appearance",
    "tree_context",
    "building_context",
    "elevated_abstention",
)


def transitions(ref, raw, updated, method):
    values = (ref, raw, updated, method)
    if any(
        x.ndim != 1
        or x.shape != ref.shape
        or x.dtype.kind not in "iu"
        or np.any(x < 0)
        or np.any(x >= n)
        for x, n in zip(values, [8, 8, 8, len(METHODS)], strict=True)
    ):
        raise ValueError("invalid transition inputs")
    if np.any((method == 0) != (raw == updated)):
        raise ValueError("changed label without attribution")
    idx = ((method.astype(np.int64) * 8 + ref) * 8 + raw) * 8 + updated
    return np.bincount(idx, minlength=len(METHODS) * 512).reshape(len(METHODS), 8, 8, 8)


def measure(m):
    # Reference zero has no proposal and must not act as a correct abstention.
    if m.shape != (8, 8, 8) or np.any(m < 0):
        raise ValueError("invalid joint counts")
    r, x, y = np.indices(m.shape)

    def part(a):
        return int(m[(r > 0) & a].sum())

    before, after = x == r, y == r
    return dict(
        reference=int(m[1:].sum()),
        unchanged=part(x == y),
        changed=part(x != y),
        gained=part(~before & after),
        lost=part(before & ~after),
        net_agreement=part(after) - part(before),
        loss_to_unknown=part(before & (y == 0)),
        loss_to_conflict=part(before & (y != 0) & ~after),
        net_unknown=part(y == 0) - part(x == 0),
        net_conflict=part((y > 0) & ~after) - part((x > 0) & ~before),
    )


def reconcile(joint, summary):
    if not np.array_equal(joint["E"], joint["EC"] + joint["outside"]):
        raise ValueError("core/outside mismatch")
    report = {}
    for k in ZONES:
        j = joint[k]
        m = j.sum(axis=0)
        for variant, axis in (("raw", 2), ("product", 1)):
            if not np.array_equal(
                m.sum(axis), summary[k][variant]["confusion_ref_by_prediction"]
            ):
                raise ValueError("inconsistent original contingency " + variant)
        result = measure(m)
        if (
            result["net_agreement"] + result["net_conflict"] + result["net_unknown"]
            != 0
        ):
            raise ValueError("outcomes not exhaustive")
        report[k] = dict(
            total=result,
            methods={name: measure(v) for name, v in zip(METHODS, j, strict=True)},
            by_reference_net=[
                int(m[i, :, i].sum() - m[i, i, :].sum()) for i in range(1, 8)
            ],
            transitions=[
                [*map(int, key), int(j[tuple(key)])] for key in np.argwhere(j)
            ],
        )
    return report


def select(geom, categories, pool, opt):
    # Exponential priorities give a PPS order without replacement within each stratum.
    if (
        not 0 < opt["per_label"] <= opt["pool"]
        or not pool.ndim == 1
        or pool.dtype != bool
    ):
        raise ValueError("bad sample design")
    rng = np.random.default_rng(opt["seed"])
    picked = []
    for k in range(1, len(METHODS)):
        i = np.flatnonzero(pool & (categories == k))
        if not len(i):
            continue
        q = geom.v[geom.f[i]].astype(float)
        weights = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("invalid triangle area")
        order = rng.exponential(size=len(i)) / weights
        picked.extend(i[np.argsort(order)[: opt["pool"]]])
    return rng.permutation(np.asarray(picked, dtype=int))


def make_cards(root, b, method, view_items, coverage, out, opt, views):
    grid, regions = geometry.grid_data(coverage)
    inside = np.zeros(len(method), bool)
    for i in range(0, len(method), 200000):
        sl = slice(i, i + 200000)
        inside[sl] = geometry.contains(b.v[b.f[sl], :2].mean(1), grid, regions["E"])
    ids = select(b, method, inside, opt)
    rows = []
    nv = 0
    if len(ids):
        centers, pairs = proposal_cards.pairs(b, ids, view_items, opt)
        ok = np.asarray(list(map(bool, pairs)))
        nv = int(ok.sum())
        order = proposal_cards.spaced(centers, method[ids], ok, np.ones(len(ids)), opt)
        rows = [
            dict(id=i + 1, face=int(ids[k]), pair=pairs[k]) for i, k in enumerate(order)
        ]
    out.mkdir(parents=True, exist_ok=False)
    plates = proposal_cards.draw(out, view_items, rows, size=opt["width"])
    path = out / "samples.json"
    publish(
        path,
        dict(
            code=digest(Path(__file__)),
            options=opt,
            draw=digest(Path(proposal_cards.__file__)),
            views=digest(views / "views.json"),
            product=digest(root / "product/manifest.json"),
            candidates=len(ids),
            visible=nv,
            plates=plates,
            rows=rows,
        ),
    )
    print("validation only:", len(rows), len(plates), digest(path), flush=True)


def read_score(root, folder, reading, out):
    if out.exists():
        raise ValueError("refusing to replace a reading")
    sample = folder / "samples.json"
    info = load_json(sample)
    data = load_json(reading)
    codes = data["labels"]
    if (
        info["code"] != digest(Path(__file__))
        or info["draw"] != digest(Path(proposal_cards.__file__))
        or data["samples"] != digest(sample)
        or info["product"] != digest(root / "product/manifest.json")
        or any(digest(folder / name) != h for name, h in info["plates"].items())
        or not set(codes) <= set("1234567?")
        or len(codes) != len(info["rows"])
        or not data.get("reader")
    ):
        raise ValueError("unbound paired reading")
    meta = load_json(root / "product/manifest.json")
    faces = root / "product/faces.npz"
    if digest(faces) != meta["outputs"]["faces.npz"] or meta["method"] != list(METHODS):
        raise ValueError("wrong product")
    idx = np.array([row["face"] for row in info["rows"]], dtype=int)
    with np.load(faces) as d:
        if (
            len(set(idx)) != len(idx)
            or np.any(idx < 0)
            or np.any(idx >= len(d["method"]))
            or any(row["id"] != i + 1 for i, row in enumerate(info["rows"]))
        ):
            raise ValueError("changed sample index")
        joint = transitions(
            np.array([0 if ch == "?" else int(ch) for ch in codes], int),
            d["raw_label_id"][idx],
            d["label_id"][idx],
            d["method"][idx],
        )

    def summary(m):
        return {
            **measure(m),
            "unclear": int(m[0].sum()),
            "same_before": int(m.sum(2)[1:, 1:].trace()),
            "same_after": int(m.sum(1)[1:, 1:].trace()),
            "unknown_before": int(m[1:, 0, :].sum()),
            "unknown_after": int(m[1:, :, 0].sum()),
        }

    ans = dict(
        samples=digest(sample),
        reading=digest(reading),
        reader=data["reader"],
        total=summary(joint.sum(0)),
        methods={name: summary(m) for name, m in zip(METHODS, joint, strict=True)},
        transitions=[
            [*map(int, key), int(joint[tuple(key)])] for key in np.argwhere(joint)
        ],
        note="Spatially spaced, paired validation photos of changed surfaces. Ambiguities retained. No human verification or area extrapolation.",
    )
    publish(out, ans)
    print(ans["total"])


def run(root, coverage, frozen, selection, views, directory, options, out):
    if out.exists():
        raise ValueError("existing audit")
    items = evaluation.load(frozen, selection, views, "val")
    b, variants = holdout.load_scene(root)
    meta = load_json(root / "product/manifest.json")
    if meta["method"] != list(METHODS):
        raise ValueError("unexpected methods")
    with np.load(root / "product/faces.npz") as z:
        method = z["method"]
        if not np.array_equal(z["raw_label_id"], variants["raw"][0]):
            raise ValueError("wrong raw labels")
    base = root / "val_consistency"
    info = load_json(base / "consistency.json")
    manifest = dict(
        run=digest(Path(holdout.__file__)),
        product=digest(root / "product/manifest.json"),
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
    if any(info[k] != v for k, v in manifest.items()):
        raise ValueError("incompatible baseline")
    grid, regions = geometry.grid_data(coverage)
    rt = geometry.scene(b.v, b.f)
    joint = {k: np.zeros((len(METHODS), 8, 8, 8), np.int64) for k in ZONES}
    split_by_view = []
    for cam, lab, _, _ in holdout.masks(items, views, directory, b.table, "val", None):
        idx, ref, hits, _ = holdout.cast_grid(rt, cam, lab, grid, regions, info["step"])
        for k in ZONES:
            use = hits[k]
            ix = idx[use]
            v = transitions(
                ref[use], variants["raw"][0][ix], variants["product"][0][ix], method[ix]
            )
            joint[k] += v
            if k == "E":
                split_by_view.append(measure(v.sum(axis=0)))
    del rt
    zones = reconcile(joint, info["regions"])
    out.mkdir(parents=True, exist_ok=False)
    publish(
        out / "deltas.json",
        dict(
            code=digest(Path(__file__)),
            reference=digest(base / "consistency.json"),
            classes=meta["classes"],
            methods=list(METHODS),
            views=len(items),
            grid_step=info["step"],
            regions=zones,
            by_view=split_by_view,
            key=["method", "2d_reference", "raw", "product", "rays"],
            note="Same-view references are model proposals. Not independent truth; no-hit and zero-proposal excluded from rate denominators.",
        ),
    )
    print("exact marginal match", zones["E"]["total"], flush=True)
    make_cards(
        root, b, method, items, coverage, out / "blind", load_json(options), views
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for key, names in (
        ("compare", "root coverage frozen selection views directory options out"),
        ("score", "root folder reading out"),
    ):
        cmd = sub.add_parser(key)
        for name in names.split():
            cmd.add_argument(name, type=Path)
    args = vars(p.parse_args())
    (run if args.pop("op") == "compare" else read_score)(**args)
