"""Frozen training-only predictions on spatially held out ground.

Predict before consulting validation visibility. Then draw paired checks away
from training sites and all previous diagnostic anchors. Report abstentions,
mistargets and changes by zone. No raw photos, points or paths are exported.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa import ground_vote as gv, surface_pairs as sp
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

gl = gv.gl


def controls(zone, labels, views, minimum):
    if (
        zone.shape != labels.shape
        or views.shape != labels.shape
        or labels.ndim != 1
        or any(z.dtype.kind not in "iu" or (z < 0).any() for z in (zone, labels, views))
        or not np.isin(zone, [1, 3]).all()
        or (labels > 7).any()
        or minimum < 1
        or ((views < minimum) & (labels > 0)).any()
    ):
        raise ValueError("misaligned audit group")
    return (
        1
        + np.select([labels == 2, labels == 5, views >= minimum], [0, 1, 2], default=3)
        + 4 * (zone == 1)
    )


def names():
    return [
        (s, t)
        for s in ("EC", "outside")
        for t in ("propose_paving", "suggest_soil", "other_or_unclear", "too_few_views")
    ]


def pair_settings():
    p = load_json(Path(__file__).with_name("paired_review.json"))
    return {**p, "per_label": 4 * p["per_label"]}


def bindings(src, config, evidence):
    r, lab, table, ref = gv.library(src, config, src / "blind_private.json")
    fit = src / "fit1.json"
    proof = load_json(evidence)
    if (
        proof["train_receipt"] != digest(fit)
        or proof["split"] != "train"
        or proof["code"] != digest(Path(gv.__file__))
        or proof["library"] != digest(src / "summary.json")
        or proof["training"] != r
        or proof["training_labels"] != lab.tolist()
        or proof["labels_sha"] != digest(src / "blind_private.json")
    ):
        raise ValueError("unbound training classifier")
    bound = dict(
        rules=digest(Path(gv.__file__)),
        examples=digest(Path(gl.__file__)),
        library=proof["library"],
        fit=digest(fit),
        labels=proof["labels_sha"],
        config=digest(config),
        product=r["product"],
        selection=r["selection"],
    )
    return bound, r, ref


def compute(xyz, face, v, f, ctx, rt, ref, opt):
    normals = sp.check_xyz(v[f[face]].astype(float), xyz)
    views = gl.cc.sightlines(xyz, face, normals, ctx[0], rt, opt["sight"])
    z, src, pool = gl.gather(views, *ctx, opt["sight"]["max_views"])
    center, n, support, label = gv.compare_vectors(z, src, pool, ref, opt)
    return dict(views=n, support=support, central=center, agreed=label)


def infer(root, coverage, selection, cache, config, src, evidence, out):
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    bound, r, ref = bindings(src, config, evidence)
    if (
        digest(root / "product/manifest.json") != r["product"]
        or digest(selection) != r["selection"]
    ):
        raise ValueError("changed train selection")
    meta, g, t, reg, lab, ev, v, f, ctx = gl.bind(root, coverage, selection, cache)
    opt = r["options"]
    ok = gl.ground_mask(t, reg, opt["geometry"]) & (lab == 5)
    ix = np.flatnonzero(ok)
    xy = gl.terrain_grid.xy_of(ix, g)
    train = load_json(src / "train_private.json")["records"]
    hold = gl.pp.split(xy, opt["split"])
    free = gl.st.available(xy, t["face"][ok], train, opt["exclusion_m"])
    flat = ix[hold & free]
    if not len(flat):
        raise ValueError("empty holdout")
    pts = np.c_[xy[hold & free], t["top"].ravel()[flat]]
    face = t["face"].ravel()[flat]
    region = reg.ravel()[flat] & 3
    print("held-out ground", len(flat), flush=True)
    arrays = compute(pts, face, v, f, ctx, gl.cc.scene(v, f), ref, opt)
    tags = controls(
        region, arrays["agreed"], arrays["views"], opt["sight"]["min_views"]
    )
    out.mkdir(parents=True)
    p = out / "trained_private.npz"
    np.savez_compressed(
        p, flat=flat, face=face, pts=pts, zone=region, group=tags, **arrays
    )
    details = dict(
        bound=bound,
        code=digest(Path(__file__)),
        split="train",
        cell_m2=g["step"] ** 2,
        total=len(ix),
        held=int(hold.sum()),
        available=len(flat),
        counts=np.bincount(tags, minlength=9)[1:].tolist(),
        source=digest(p),
        camera_count=r["frames"],
        views=int(arrays["views"].sum()),
        note="Predictions at grid centres of existing bare-soil faces with ground support. Spatial holdout cells only, training examples at least 12m away. Not a whole face or area claim.",
    )
    publish(out / "train.json", details)
    print("training results frozen", len(flat), digest(out / "train.json"))


def training_data(out):
    p = out / "trained_private.npz"
    record = load_json(out / "train.json")
    if (
        record["source"] != digest(p)
        or record["code"] != digest(Path(__file__))
        or record["split"] != "train"
    ):
        raise ValueError("training results modified")
    with np.load(p) as z:
        a = dict(z)
    return record, a


def pairs(
    root,
    coverage,
    config,
    src,
    evidence,
    out,
    views,
    frozen,
    selection,
    sample,
    last,
    prior,
):
    import cv2
    import building_instances as bi

    cv2.setNumThreads(1)
    dest = out / "check"
    if dest.exists():
        raise FileExistsError(dest)
    rec, a = training_data(out)
    bound, r, _ = bindings(src, config, evidence)
    earlier, _, digests = gl.prior_sites(sample, last, prior, r["product"])
    if (
        r["exclusions"] != digests
        or rec["bound"] != bound
        or r["product"] != digest(root / "product/manifest.json")
    ):
        raise ValueError("mismatched exclusions")
    meta, g, t, reg, lab, ev = gl.cc.zone_summary.verify(root, coverage)
    v, f, e, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if digest(Path(e["path"])) != meta["binding"]["mesh"]:
        raise ValueError("unbound mesh")
    opt = r["options"]
    cfg = pair_settings()
    face, pts, region, flat = (a[k] for k in ("face", "pts", "zone", "flat"))
    train = load_json(src / "train_private.json")["records"]
    ok = gl.ground_mask(t, reg, opt["geometry"]) & (lab == 5)
    idx = np.flatnonzero(ok)
    xy = gl.terrain_grid.xy_of(idx, g)
    expected = idx[
        gl.pp.split(xy, opt["split"])
        & gl.st.available(xy, t["face"][ok], train, opt["exclusion_m"])
    ]
    if (
        not np.array_equal(flat, expected)
        or not np.array_equal(t["face"].ravel()[flat], face)
        or not np.array_equal(
            np.c_[gl.terrain_grid.xy_of(flat, g), t["top"].ravel()[flat]], pts
        )
        or not np.array_equal(reg.ravel()[flat] & 3, region)
    ):
        raise ValueError("audit population changed")
    own = controls(region, a["agreed"], a["views"], opt["sight"]["min_views"])
    if not np.array_equal(own, a["group"]):
        raise ValueError("different site assignment")
    fresh = gl.st.available(pts[:, :2], face, earlier, cfg["spacing"])
    items = gl.st.wv.pr.evaluation.load(frozen, selection, views, "val")
    norms = sp.check_xyz(v[f[face]].astype(float), pts)
    counts, pair = sp.visible(pts, face, norms, items, gl.cc.scene(v, f), cfg)
    good = np.array([len(x) == 2 for x in pair]) & fresh
    chosen = gl.st.wv.cr.choose(face, pts, own, good, earlier, cfg)
    if (
        not chosen
        or not good[chosen].all()
        or len(np.unique(face[chosen])) != len(chosen)
    ):
        raise ValueError("no distinct testable sites")
    actual = pts[chosen, :2]
    dist = dict(
        previous=float(cKDTree([o["xyz"][:2] for o in earlier]).query(actual)[0].min()),
        training=float(cKDTree([o["xyz"][:2] for o in train]).query(actual)[0].min()),
        within=float(cKDTree(actual).query(actual, k=2)[0][:, 1].min()),
    )
    if (
        dist["training"] < opt["exclusion_m"]
        or min(dist["previous"], dist["within"]) < cfg["spacing"]
    ):
        raise ValueError("contaminated sample")
    cells = np.floor(actual / opt["split"]["salt_cell_m"]).astype(int)
    blocks = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    private = [
        dict(face=int(face[i]), xyz=pts[i].tolist(), id=j + 1, pair=pair[i])
        for j, i in enumerate(chosen)
    ]
    public = [
        dict(
            ordinal=j + 1,
            group=int(own[i]),
            block=int(blocks[j]) + 1,
            views=int(a["views"][i]),
            support=int(a["support"][i]),
            suggested=int(a["agreed"][i]),
            eligible=int(counts[i, 3]),
        )
        for j, i in enumerate(chosen)
    ]
    summary = []
    for k, (zone, kind) in enumerate(names(), 1):
        m = own == k
        summary.append(
            dict(
                id=k,
                zone=zone,
                action=kind,
                screened=int(m.sum()),
                fresh=int((m & fresh).sum()),
                paired=int((m & good).sum()),
                selected=int(m[chosen].sum()),
            )
        )
    dest.mkdir(parents=True)
    plates = gl.proposal_cards.draw(dest, items, private, size=cfg["width"])
    publish(dest / "projection_private.json", dict(records=private, plates=plates))
    note = dict(
        train=rec,
        train_hash=digest(out / "train.json"),
        split="val",
        cohort=digest(views / "binding.json"),
        n_views=len(items),
        options=cfg,
        exclusions=digests,
        previous=len(earlier),
        min_distance_m=dist,
        pairing=digest(Path(sp.__file__)),
        classes=meta["classes"],
        groups=summary,
        sample=public,
        plates=plates,
        projection=digest(dest / "projection_private.json"),
        note="Paired validation positions are conditioned on visibility and sampled per decision group, not area estimates. No test photos or applied labels. No other steps use validation images to make the predictions.",
    )
    publish(dest / "summary.json", note)
    print("fresh controls", len(chosen), "sheets", len(plates), "spacing", dist)


def totals(actual, selected):
    if (
        actual.ndim != 1
        or selected.shape != actual.shape
        or selected.dtype != bool
        or actual.dtype.kind not in "iu"
        or ((actual < 0) | (actual > 7)).any()
    ):
        raise ValueError("unknown class")
    base = np.full_like(actual, 5)
    scores = gv.cp.compare(base, np.where(selected, 2, base), actual)
    return dict(
        **scores,
        n=len(base),
        original=int((actual == 5).sum()),
        paved=int((actual == 2).sum()),
        unclear_total=int((actual == 0).sum()),
        still_soil_but_paved=int(((actual == 2) & ~selected).sum()),
        readings=np.bincount(actual, minlength=8).tolist(),
    )


def join(doc, observed):
    v = doc["sample"]
    if len(observed) != len(v) or [s["ordinal"] for s in v] != list(
        range(1, len(v) + 1)
    ):
        raise ValueError("site order changed")
    tags = np.array([s["group"] for s in v])
    blocks = np.array([s["block"] for s in v])
    if not len(tags) or tags.min() < 1 or tags.max() > 8 or blocks.min() < 1:
        raise ValueError("invalid group")
    selected = np.isin(tags, [1, 5])
    if not np.array_equal(selected, np.array([s["suggested"] == 2 for s in v])):
        raise ValueError("unexpected suggestion")
    groups = []
    for i, (row, (zone, action)) in enumerate(
        zip(doc["groups"], names(), strict=True), 1
    ):
        m = tags == i
        if (
            row["id"] != i
            or row["zone"] != zone
            or row["action"] != action
            or row["selected"] != int(m.sum())
            or not (row["screened"] >= row["fresh"] >= row["paired"] >= row["selected"])
        ):
            raise ValueError("inconsistent group")
        groups.append(
            dict(
                **row,
                checks=totals(observed[m], selected[m]),
                blocks=len(np.unique(blocks[m])),
            )
        )
    comparisons = {}
    for zone, mask in (("all", tags >= 1), ("EC", tags <= 4), ("outside", tags > 4)):
        comparisons[zone] = dict(
            before_after=totals(observed[mask], selected[mask]),
            changed=totals(observed[mask & selected], selected[mask & selected]),
            retained=totals(observed[mask & ~selected], selected[mask & ~selected]),
            blocks=len(np.unique(blocks[mask])),
            proposed_blocks=len(np.unique(blocks[mask & selected])),
        )
    return groups, comparisons


def audit(out, answers, report):
    if report.exists():
        raise FileExistsError(report)
    rec, _ = training_data(out)
    path = out / "check"
    doc = load_json(path / "summary.json")
    note = load_json(answers)
    if (
        note["split"] != "val"
        or note["study"] != digest(path / "summary.json")
        or doc["train"] != rec
        or doc["train_hash"] != digest(out / "train.json")
        or doc["options"] != pair_settings()
        or doc["pairing"] != digest(Path(sp.__file__))
        or doc["split"] != "val"
        or doc["projection"] != digest(path / "projection_private.json")
        or any(digest(path / k) != v for k, v in doc["plates"].items())
    ):
        raise ValueError("changed comparison")
    obs = gv.decode(note["labels"], len(doc["sample"]))
    groups, scores = join(doc, obs)
    rows = [
        dict(**s, photo=int(k) if k else None)
        for s, k in zip(doc["sample"], obs, strict=True)
    ]
    data = dict(
        **{k: v for k, v in doc.items() if k not in ("groups", "sample")},
        groups=groups,
        sample=rows,
        summary=scores,
        observer=note["observer"],
        study=digest(path / "summary.json"),
        readings=digest(answers),
    )
    publish(report, data)
    for zone, q in scores.items():
        print(zone, q["proposed_blocks"], q["changed"], q["retained"]["readings"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, keys in (
        ("infer", "root coverage selection cache config src evidence out"),
        (
            "pairs",
            "root coverage config src evidence out views frozen selection sample last",
        ),
        ("audit", "out answers report"),
    ):
        a = sub.add_parser(mode)
        for k in keys.split():
            a.add_argument(k, type=Path)
        if mode == "pairs":
            a.add_argument("prior", nargs="+", type=Path)
    kw = vars(p.parse_args())
    {"infer": infer, "pairs": pairs, "audit": audit}[kw.pop("mode")](**kw)
