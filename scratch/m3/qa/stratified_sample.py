"""Spatially separated diagnostic sample across all seven classes plus unknown.

A uniform pool of top-view cells per zone, class and evidence level precedes
any validation projection. Draw equal numbers where separated pairs exist.
This deliberately over-samples small strata. No test photos or formal scores.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa import whole_face_validation as wv, zone_summary as zs
from scratch.m3.refine.terrain_grid import xy_of
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def buckets(core, labels, evidence):
    if (
        core.dtype != bool
        or core.ndim != 1
        or not len(core)
        or any(
            a.dtype.kind not in "iu" or a.shape != core.shape or a.min() < 0
            for a in (labels, evidence)
        )
        or labels.max() > 7
        or evidence.max() > 2
        or not np.array_equal(labels == 0, evidence == 0)
    ):
        raise ValueError("unbound zone or class")
    keys = [
        (zone, label, source)
        for zone in ("EC", "outside")
        for label in range(8)
        for source in ((0,) if label == 0 else (1, 2))
    ]
    tags = (
        (~core).astype(int) * 15
        + np.where(labels == 0, 0, 2 * labels.astype(int) + evidence - 2)
        + 1
    )
    return keys, tags


def draw_pool(tags, eligible, options):
    n = options["pool"]
    if (
        type(n) is not int
        or not 0 < options["per_label"] <= n
        or tags.ndim != 1
        or tags.dtype.kind not in "iu"
        or tags.shape != eligible.shape
        or eligible.dtype != bool
        or not len(tags)
        or tags.min() < 1
    ):
        raise ValueError("bad pool")
    result = []
    for k in np.unique(tags):
        ids = np.flatnonzero(eligible & (tags == k))
        # Independent streams avoid changing another class's draw when one is sparse.
        rng = np.random.default_rng([options["seed"], int(k)])
        result.extend(rng.choice(ids, size=min(len(ids), n), replace=False))
    return np.array(result, dtype=int)


def available(xy, faces, old, spacing):
    if (
        not old
        or not np.isfinite(spacing)
        or spacing <= 0
        or xy.shape != (len(faces), 2)
        or not np.isfinite(xy).all()
        or faces.ndim != 1
        or faces.dtype.kind not in "iu"
        or (faces < 0).any()
    ):
        raise ValueError("invalid exclusion request")
    before = np.asarray([r["xyz"][:2] for r in old], float)
    if before.shape != (len(old), 2) or not np.isfinite(before).all():
        raise ValueError("bad earlier location")
    distance = cKDTree(before).query(xy)[0]
    return (~np.isin(faces, [r["face"] for r in old])) & (distance >= spacing)


def history(dirs, last, product):
    old, refs = wv.exclude(dirs, product)
    info = load_json(last / "summary.json")
    path = last / "projection_private.json"
    if (
        info["sample"]["projection"] != digest(path)
        or info["sample"]["exclusions"] != refs
        or info["product"] != product
        or info["split"] != "val"
        or info["code"] != digest(Path(wv.__file__))
    ):
        raise ValueError("earlier checks changed")
    return old + load_json(path)["records"], refs + [digest(path)]


def run(root, coverage, options, views, frozen, selection, out, last, prior):
    import cv2
    import building_instances as bi

    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    product = digest(root / "product/manifest.json")
    old, refs = history(prior, last, product)
    opt = load_json(options)
    meta, g, t, reg, lab, ev = zs.verify(root, coverage)
    mask = ((reg & 1) != 0) & (t["face"] >= 0)
    xy = xy_of(np.flatnonzero(mask), g)
    ids = t["face"][mask]
    keys, tag = buckets((reg[mask] & 2) != 0, lab[mask], ev[mask])
    eligible = available(xy, ids, old, opt["spacing"])
    take = draw_pool(tag, eligible, opt)
    if not len(take):
        raise ValueError("no candidates")
    points = np.column_stack([xy[take], t["top"][mask][take]])
    face = ids[take]
    groups = tag[take]
    items = wv.pr.evaluation.load(frozen, selection, views, "val")
    v, f, entry, _ = bi.load_mesh_entry(root / "bound/mesh_manifest.json", "A")
    if meta["binding"]["mesh"] != digest(Path(entry["path"])):
        raise ValueError("unexpected mesh")
    normal = wv.cr.sp.check_xyz(v[f[face]].astype(float), points)
    counts, pairs = wv.cr.sp.visible(points, face, normal, items, scene(v, f), opt)
    passed = np.array([bool(p) for p in pairs])
    chosen = wv.cr.choose(face, points, groups, passed, old, opt)
    if not chosen:
        raise ValueError("no paired views")
    print(
        "pool", len(face), "paired", passed.sum(), "selected", len(chosen), flush=True
    )
    private = []
    pub = []
    for n, i in enumerate(chosen, 1):
        private.append(
            dict(id=n, face=int(face[i]), xyz=points[i].tolist(), pair=pairs[i])
        )
        pub.append(dict(ordinal=n, group=int(groups[i]), eligible=int(counts[i, 3])))
    denom = []
    for i, (zone, cl, evidence) in enumerate(keys, 1):
        m = tag == i
        denom.append(
            dict(
                id=i,
                zone=zone,
                label=cl,
                evidence=evidence,
                total=int(m.sum()),
                available=int((m & eligible).sum()),
                pool=int((groups == i).sum()),
                paired=int((passed & (groups == i)).sum()),
                selected=int((groups[chosen] == i).sum()),
            )
        )
    checks = {
        "total": len(ids),
        "available": int(eligible.sum()),
        "pool": len(take),
        "paired": int(passed.sum()),
        "selected": len(chosen),
    }
    if (
        any(n != sum(r[k] for r in denom) for k, n in checks.items())
        or len(set(face[chosen])) != len(chosen)
        or not available(points[chosen, :2], face[chosen], old, opt["spacing"]).all()
        or cKDTree(points[chosen, :2]).query(points[chosen, :2], k=2)[0][:, 1].min()
        < opt["spacing"]
    ):
        raise ValueError("sample does not reconcile")
    out.mkdir(parents=True)
    plates = wv.proposal_cards.draw(out, items, private, size=opt["width"])
    publish(out / "projection_private.json", dict(records=private, plates=plates))
    publish(
        out / "summary.json",
        dict(
            product=product,
            code=digest(Path(__file__)),
            split="val",
            n_views=len(items),
            cohort=digest(views / "binding.json"),
            masks=digest(coverage / "coverage_masks.npz"),
            pairing=digest(Path(wv.cr.sp.__file__)),
            classes=meta["classes"],
            evidence=meta["evidence"],
            cell_m2=g["step"] ** 2,
            options=opt,
            earlier=len(old),
            exclusions=refs,
            totals=checks,
            strata=denom,
            sample=pub,
            plates=plates,
            projection=digest(out / "projection_private.json"),
            note="Fixed original mesh. Uniform pool without replacement per zone x predicted class x evidence. Exclude faces and planar neighbourhoods of five earlier checks. Sample only separated paired view positions, shuffle before inspection. Availability and pooled visibility differ. Diagnostic conditional sample, no accuracy inference, no test images.",
        ),
    )
    print("sheets", len(plates))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root coverage options views frozen selection out last".split():
        p.add_argument(k, type=Path)
    p.add_argument("prior", nargs="+", type=Path)
    run(**vars(p.parse_args()))
