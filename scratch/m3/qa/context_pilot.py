"""Compare a frozen contextual classifier and existing votes at preselected checks.

Positions are conditioned on visibility in validation pairs. No validation photo,
answer, or region hint is part of inference. The second command joins answers
only after train outputs have been written. Exploratory, not a test result.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import coarse_context as cc, stratified_sample as strata, vote_trace
from scratch.m3.refine.patch_probe import setup
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def source(options, sample):
    return dict(
        code=digest(Path(__file__)),
        model_code=digest(Path(cc.__file__)),
        settings=digest(options),
        sample=digest(sample / "summary.json"),
    )


def locations(plan, anchors):
    points = anchors["records"]
    if (
        len(points) != len(plan["sample"])
        or not points
        or any(
            p["id"] != w["ordinal"] or w["ordinal"] != i or "photo" in w
            for i, (p, w) in enumerate(zip(points, plan["sample"]), 1)
        )
    ):
        raise ValueError("unexpected input rows")
    ids = np.array([v["face"] for v in points])
    xyz = np.array([v["xyz"] for v in points], float)
    if (
        ids.shape != (len(points),)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or len(set(ids)) != len(ids)
        or xyz.shape != (len(ids), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("invalid survey")
    return ids, xyz


def infer(
    root, coverage, selection, cache, options, params, weights, sample, out, device
):
    from common import load_config
    import cv2
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    sig = source(options, sample)
    meta, *_ = cc.zone_summary.verify(root, coverage)
    plan = load_json(sample / "summary.json")
    if (
        plan["code"] != digest(Path(strata.__file__))
        or plan["projection"] != digest(sample / "projection_private.json")
        or plan["product"] != digest(root / "product/manifest.json")
        or plan["classes"] != meta["classes"]
    ):
        raise ValueError("different diagnostic sample")
    ids, xyz = locations(plan, load_json(sample / "projection_private.json"))
    cams, token, _, receipts = setup(root, selection, cache)
    ref = load_json(root / "probe/probe.json")
    seg = root / "semantic/verified_seg"
    if (
        ref["binding"] != meta["binding"]
        or ref["cache"] != token
        or ref["selection"] != digest(selection)
        or meta["binding"]["frame_index"] != digest(seg / "index.json")
        or len(cams) != len(receipts)
        or any(c[0] % 5 == 0 for c in cams)
    ):
        raise ValueError("different training photographs")
    opt = load_json(options)
    names = meta["classes"][1:]
    if (
        set(opt["classes"]) != set(names)
        or len(names) != 7
        or len(set(len(lst) for lst in opt["classes"].values())) != 1
        or min(opt["windows_m"]) <= 0
        or len(set(opt["windows_m"])) < 2
    ):
        raise ValueError("incomplete prompts")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(entry["path"])) != meta["binding"]["mesh"] or ids.max() >= len(f):
        raise ValueError("wrong faces")
    normal = cc.surface_pairs.check_xyz(v[f[ids]].astype(float), xyz)
    views = cc.sightlines(xyz, ids, normal, cams, cc.scene(v, f), opt)
    counts = np.array([len(k) for k in views])
    print("targets", len(ids), "sightlines", counts.sum(), flush=True)
    media = cc.images(
        views,
        {c[0]: c for c in cams},
        seg,
        receipts,
        Path(load_config()["project"]["photo_root"]),
        opt["windows_m"],
    )
    files, keys, scores = cc.predict(media, names, opt, params, weights, device)
    votes = cc.votes(keys, scores, counts, opt, len(names))
    if sig != source(options, sample):
        raise ValueError("definitions changed")
    out.mkdir(parents=True)
    source_file = out / "sources_private.json"
    value_file = out / "values_private.npz"
    np.savez_compressed(
        value_file, keys=keys, scores=scores, counts=counts, votes=votes
    )
    publish(source_file, dict(views=[[gi for _, gi, *_ in view] for view in views]))
    data = dict(
        **sig,
        split="train",
        product=plan["product"],
        selection=digest(selection),
        frames=len(cams),
        classes=meta["classes"],
        targets=len(ids),
        views=int(counts.sum()),
        images=len(keys),
        values=digest(value_file),
        sources=digest(source_file),
        model_files=files,
    )
    publish(out / "train.json", data)
    print("predictions", np.bincount(votes, minlength=8))


def options_for(base, counts, context):
    if (
        base.ndim != 1
        or context.shape != base.shape
        or counts.shape != (len(base), 8)
        or any(
            y.dtype.kind not in "iu" or ((y < 0) | (y > 7)).any()
            for y in (base, context)
        )
    ):
        raise ValueError("malformed predictions")
    more = vote_trace.tally(counts)
    switch = (base == 5) & (context == 2)
    return dict(
        original=base,
        context_all=np.where(context, context, base),
        soil_context=np.where(switch, 2, base),
        soil_supported=np.where(switch & (counts[:, 2] > 0), 2, base),
        soil_plurality=np.where((base == 5) & (more == 2), 2, base),
    )


def compare(base, candidate, observed):
    if (
        observed.shape != base.shape
        or candidate.shape != base.shape
        or observed.dtype.kind not in "iu"
        or ((observed < 0) | (observed > 7)).any()
    ):
        raise ValueError("invalid photo reading")
    diff = candidate != base
    known = observed > 0
    correct = (base == observed) & known
    new = (candidate == observed) & known
    data = {
        k: int(v.sum())
        for k, v in dict(
            changed=diff,
            comparable=known,
            agree=new,
            gained=new & ~correct,
            lost=correct & ~new,
            still_wrong=diff & known & ~(new | correct),
            unclear=diff & ~known,
        ).items()
    }
    assert data["changed"] == sum(
        data[n] for n in ("gained", "lost", "still_wrong", "unclear")
    )
    return data


def join(plan, ratings, trace, winner, counts):
    keys = plan["sample"]
    if (
        len(keys) != len(winner)
        or len(keys) != len(counts)
        or trace["classes"] != plan["classes"]
        or ratings["classes"] != plan["classes"]
        or plan["classes"][2] != "hard_ground"
        or plan["classes"][5] != "bare_soil"
    ):
        raise ValueError("misaligned labels")
    for k, d, t in zip(keys, ratings["sample"], trace["sampled"], strict=True):
        if (
            d != {**k, "photo": d["photo"]}
            or k["ordinal"] != t["ordinal"]
            or plan["strata"][k["group"] - 1]["label"] != t["final"]
            or (
                d["photo"] is not None
                and (type(d["photo"]) is not int or not 1 <= d["photo"] <= 7)
            )
        ):
            raise ValueError("unaligned photo readings")
    base = np.array([r["final"] for r in trace["sampled"]])
    views = np.array([r["counts"] for r in trace["sampled"]])
    observed = np.array([r["photo"] or 0 for r in ratings["sample"]])
    versions = options_for(base, views, winner)
    controls = dict(
        all=np.ones(len(base), bool),
        soil=base == 5,
        soil_photo_paving=(base == 5) & (observed == 2),
        soil_photo_soil=(base == 5) & (observed == 5),
    )
    totals = {
        k: {
            name: compare(base[m], row[m], observed[m])
            for name, row in versions.items()
        }
        for k, m in controls.items()
    }
    rows = [
        dict(
            ordinal=s["ordinal"],
            views=int(counts[i]),
            context=int(winner[i]),
            decisions={k: int(v[i]) for k, v in versions.items()},
        )
        for i, s in enumerate(keys)
    ]
    return totals, rows


def audit(sample, options, out, trace, ratings, report):
    if report.exists():
        raise FileExistsError(report)
    data = load_json(out / "train.json")
    src = source(options, sample)
    private = out / "values_private.npz"
    sources = out / "sources_private.json"
    if (
        any(data[k] != v for k, v in src.items())
        or data["split"] != "train"
        or digest(private) != data["values"]
        or digest(sources) != data["sources"]
    ):
        raise ValueError("unbound training results")
    opt = load_json(options)
    with np.load(private) as f:
        counts = f["counts"]
        winner = cc.votes(f["keys"], f["scores"], counts, opt, 7)
        if (
            not np.array_equal(f["votes"], winner)
            or len(winner) != data["targets"]
            or len(f["keys"]) != data["images"]
            or int(counts.sum()) != data["views"]
        ):
            raise ValueError("votes changed")
    for n, group in zip(counts, load_json(sources)["views"], strict=True):
        if (
            n != len(group)
            or len(set(group)) != n
            or n > opt["max_views"]
            or any(g % 5 == 0 for g in group)
        ):
            raise ValueError("incorrect training support")
    plan = load_json(sample / "summary.json")
    vt = load_json(trace)
    obs = load_json(ratings)
    if (
        data["product"] != plan["product"]
        or data["classes"] != plan["classes"]
        or src["sample"] != vt["sample"]
        or src["sample"] != obs["sources"]["sample"]
        or vt["split"] != "train"
        or vt["selection"] != data["selection"]
        or vt["product"] != data["product"]
        or obs["product"] != data["product"]
        or vt["code"] != digest(Path(vote_trace.__file__))
        or vt["frames"] != data["frames"]
    ):
        raise ValueError("wrong comparisons")
    totals, rows = join(plan, obs, vt, winner, counts)
    publish(
        report,
        dict(
            train=data,
            train_receipt=digest(out / "train.json"),
            vote_trace=digest(trace),
            photo_checks=digest(ratings),
            stats=totals,
            sample=rows,
            settings={
                k: opt[k]
                for k in (
                    "model",
                    "windows_m",
                    "min_views",
                    "min_agreement",
                    "min_angle",
                )
            },
            note="Pre-existing multiscale classifier on training images at diagnostic checks. Keep original when context abstains. context_all treats every confident suggestion as a replacement, including originally unresolved sites. Other rules only consider original bare soil to paving, requiring respectively context, context and previous paving support, or unique highest support by view count. Unclear readings never count as wins or losses. Positions conditioned on paired visibility. Exploratory comparison on the same checks that motivated this investigation. No test photos, no model changes.",
        ),
    )
    print(totals["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, keys in (
        ("infer", "root coverage selection cache options params weights sample out"),
        ("audit", "sample options out trace ratings report"),
    ):
        parser = sub.add_parser(mode)
        for k in keys.split():
            parser.add_argument(k, type=Path)
        if mode == "infer":
            parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    kw = vars(p.parse_args())
    (infer if kw.pop("mode") == "infer" else audit)(**kw)
