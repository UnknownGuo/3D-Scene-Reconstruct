"""Paired photo controls and a full mask replay at fixed proposal geometry."""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa import whole_face_validation as wv, ground_verify as check
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

gs = check.gs
gc = gs.gc
gl = gs.gl


def partition(centre, whole):
    for part in (centre, whole):
        if (
            part.ndim != 1
            or not len(part)
            or part.dtype.kind not in "iu"
            or part.min() < 0
            or (np.diff(part.astype(np.int64)) <= 0).any()
        ):
            raise ValueError("bad candidate face set")
    result = np.union1d(centre, whole)
    old = np.isin(result, centre)
    proposed = np.isin(result, whole)
    group = np.where(~proposed, 3, np.where(old, 1, 2))
    if not np.array_equal(result[group != 2], centre) or not np.array_equal(
        result[group != 3], whole
    ):
        raise ValueError("lost or gained faces")
    return result, group


def get_history(src, study, proof, sample, last, prior):
    before, _, bindings = gl.prior_sites(sample, last, prior, proof["bound"]["product"])
    prev = load_json(study / "summary.json")
    path = study / "projection_private.json"
    lib = load_json(src / "summary.json")
    if (
        prev["split"] != "val"
        or prev["train_hash"] != proof["hold"]
        or bindings != prev["exclusions"]
        or prev["projection"] != digest(path)
        or len(before) != prev["previous"]
        or digest(src / "summary.json") != proof["bound"]["library"]
        or lib["points"] != digest(src / "train_private.json")
        or lib["split"] != "train"
    ):
        raise ValueError("unbound earlier positions")
    return (
        before + load_json(path)["records"],
        load_json(src / "train_private.json")["records"],
        bindings + [digest(path), lib["points"]],
        lib["options"]["exclusion_m"],
    )


def choose_pairs(obj, rt, items, ids, group, g, reg, hist, out):
    old, train, bindings, separate = hist
    opt = gc.pair_settings()
    tri = obj.v[obj.f[ids]].astype(float)
    pts = tri.mean(1)
    row, col, inside = gl.terrain_grid.locations(pts[:, :2], g)
    if not inside.all() or not (reg[row, col] & 1).all():
        raise ValueError("outside survey")
    tags = group + 3 * ((reg[row, col] & 2) == 0)
    fresh = gl.st.available(pts[:, :2], ids, old, opt["spacing"]) & gl.st.available(
        pts[:, :2], ids, train, separate
    )
    normals = gc.sp.check_xyz(tri, pts)
    selected = np.flatnonzero(fresh)
    counts, pairs = gc.sp.visible(
        pts[selected], ids[selected], normals[selected], items, rt, opt
    )
    paired = np.array([bool(x) for x in pairs])
    pick = wv.cr.choose(ids[selected], pts[selected], tags[selected], paired, old, opt)
    indices = selected[pick]
    actual = pts[indices, :2]
    if (
        len(pick) < 2
        or len(np.unique(ids[indices])) != len(pick)
        or not paired[pick].all()
    ):
        raise ValueError("invalid pairs")
    nearest = dict(
        previous=float(cKDTree([h["xyz"][:2] for h in old]).query(actual)[0].min()),
        training=float(cKDTree([h["xyz"][:2] for h in train]).query(actual)[0].min()),
        within=float(cKDTree(actual).query(actual, k=2)[0][:, 1].min()),
    )
    if (
        min(nearest["within"], nearest["previous"]) < opt["spacing"]
        or nearest["training"] < separate
    ):
        raise ValueError("insufficient separation")
    private = []
    pub = []
    for j, (i, m) in enumerate(zip(indices, pick, strict=True), 1):
        private.append(dict(id=j, face=int(ids[i]), xyz=pts[i].tolist(), pair=pairs[m]))
        pub.append(dict(ordinal=j, group=int(tags[i]), eligible=int(counts[m, 3])))
    totals = []
    for k in range(1, 7):
        m = tags == k
        totals.append(
            dict(
                id=k,
                zone="EC" if k <= 3 else "outside",
                group=["retained", "added", "withdrawn"][(k - 1) % 3],
                size=int(m.sum()),
                available=int((m & fresh).sum()),
                paired=int((m[selected] & paired).sum()),
                selected=int(m[indices].sum()),
            )
        )
    dest = out / "check"
    dest.mkdir(parents=True)
    plates = gl.proposal_cards.draw(dest, items, private, size=opt["width"])
    publish(dest / "projection_private.json", dict(records=private, plates=plates))
    data = dict(
        options=opt,
        projection=digest(dest / "projection_private.json"),
        plates=plates,
        counts=totals,
        sample=pub,
        min_distance_m=nearest,
        excluded=bindings,
        prior=len(old),
        training=len(train),
    )
    publish(dest / "summary.json", data)
    return data


def run(
    root,
    coverage,
    proposal,
    verification,
    src,
    study,
    views,
    frozen,
    selection,
    directory,
    out,
    sample,
    last,
    prior,
):
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    meta, g, t, reg, _, _ = gl.cc.zone_summary.verify(root, coverage)
    proof, a, base, _, ids, mask = check.load_delta(root, proposal, t)
    report = load_json(verification)
    if (
        report["delta_digest"] != digest(proposal / "summary.json")
        or report["audit_code"] != digest(Path(check.__file__))
        or report["patch"] != proof["patch"]
        or report["projection"]["outside"] != 0
    ):
        raise ValueError("unverified geometry")
    centre = gs.unanimous_sources(t["face"], np.flatnonzero(mask))
    union, tags = partition(centre, ids)
    history = get_history(src, study, proof, sample, last, prior)
    obj, variants = wv.pr.holdout.load_scene(root)
    if not np.array_equal(variants["product"][0], base):
        raise ValueError("foreign baseline")
    items = wv.pr.evaluation.load(frozen, selection, views, "val")
    folder = root / "val_consistency"
    info = load_json(folder / "consistency.json")
    required = dict(
        run=digest(Path(wv.pr.holdout.__file__)),
        product=proof["bound"]["product"],
        images=digest(views / "views.json"),
        masks=digest(directory / "evaluation.json"),
        grid=digest(coverage / "coverage_masks.npz"),
        summary=digest(coverage / "coverage_summary.json"),
        per_view=digest(folder / "per_view.csv"),
        split="val",
        lock=None,
        views=len(items),
        classes=meta["classes"],
    )
    if any(info[k] != v for k, v in required.items()):
        raise ValueError("wrong validation population")
    rt = gl.cc.scene(obj.v, obj.f)
    rows = choose_pairs(obj, rt, items, union, tags, g, reg, history, out)
    print(
        "fresh sample", len(rows["sample"]), len(rows["plates"]), "plates", flush=True
    )
    variants = {"whole": (ids, 5, 2), "centres": (centre, 5, 2)}
    result = wv.replay(coverage, views, directory, items, obj, base, rt, variants, info)
    publish(
        out / "summary.json",
        dict(
            code=digest(Path(__file__)),
            checks=digest(out / "check/summary.json"),
            split="val",
            verification=digest(verification),
            digest=proof["patch"],
            product=info["product"],
            n_views=len(items),
            source=digest(folder / "consistency.json"),
            step=info["step"],
            classes=meta["classes"],
            replay=result,
            note="Source masks use a similar classifier. Also compare paired photos at fixed new face centroids. Neither represents independent truth. Original ground suggestions are frozen. No test images or scene edits.",
        ),
    )
    print("finished", len(items))


def compare(data, obs):
    tags = np.array([k["group"] for k in data["sample"]])
    n = len(tags)
    if (
        not n
        or [k["ordinal"] for k in data["sample"]] != list(range(1, n + 1))
        or tags.min() < 1
        or tags.max() > 6
        or len(obs) != n
        or len(data["counts"]) != 6
    ):
        raise ValueError("misaligned group")
    summary = []
    for k, row in enumerate(data["counts"], 1):
        take = tags == k
        if (
            row["id"] != k
            or row["selected"] != int(take.sum())
            or row["group"] != ["retained", "added", "withdrawn"][(k - 1) % 3]
            or row["zone"] != ("EC" if k <= 3 else "outside")
            or not row["size"] >= row["available"] >= row["paired"] >= row["selected"]
        ):
            raise ValueError("invalid denominators")
        summary.append(dict(**row, photo=np.bincount(obs[take], minlength=8).tolist()))
    decisions = dict(centres=~np.isin(tags, [2, 5]), whole=~np.isin(tags, [3, 6]))
    results = {}
    for key, z in (("E", tags >= 1), ("EC", tags <= 3), ("outside", tags >= 4)):
        results[key] = {k: gc.totals(obs[z], m[z]) for k, m in decisions.items()}
    return summary, results


def score(out, answers, report):
    if report.exists():
        raise FileExistsError(report)
    raw = load_json(out / "summary.json")
    dest = out / "check"
    data = load_json(dest / "summary.json")
    r = load_json(answers)
    if (
        raw["split"] != "val"
        or raw["code"] != digest(Path(__file__))
        or raw["checks"] != digest(dest / "summary.json")
        or r["split"] != "val"
        or r["study"] != raw["checks"]
        or data["projection"] != digest(dest / "projection_private.json")
        or any(digest(dest / k) != v for k, v in data["plates"].items())
    ):
        raise ValueError("unbound photo readings")
    observed = gs.gv.decode(r["labels"], len(data["sample"]))
    table, res = compare(data, observed)
    rows = [
        dict(**p, photo=int(c) if c else None)
        for p, c in zip(data["sample"], observed, strict=True)
    ]
    publish(
        report,
        dict(
            **raw,
            **{k: v for k, v in data.items() if k not in ("sample", "counts")},
            observer=r["observer"],
            score=res,
            counts=table,
            sample=rows,
            readings=digest(answers),
            replay_source=digest(out / "summary.json"),
        ),
    )
    print(res["E"], raw["replay"]["whole"]["regions"]["E"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, keys in (
        (
            "run",
            "root coverage proposal verification src study views frozen selection directory out sample last",
        ),
        ("score", "out answers report"),
    ):
        a = sub.add_parser(mode)
        for k in keys.split():
            a.add_argument(k, type=Path)
        if mode == "run":
            a.add_argument("prior", nargs="+", type=Path)
    kw = vars(p.parse_args())
    (run if kw.pop("mode") == "run" else score)(**kw)
