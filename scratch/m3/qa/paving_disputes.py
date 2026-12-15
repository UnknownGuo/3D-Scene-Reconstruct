"""Trace validation disagreement on the actual pixel grid, without fitting.

The detailed index stays local. Inspect the same evaluation pixel at two
scales, not two cameras. Sample before looking at these crops. A ray is
the unit of this diagnostic; neither faces nor views are independent.
"""

import argparse
from pathlib import Path
import numpy as np
from scratch.m3.qa import ground_validation as gv
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest

pr = gv.wv.pr
hold = pr.holdout
LIMIT = 40
SEED = 245913
WIDTH = 186


def cast_pixels(rt, cam, lab, g, regions, step, selected):
    if step < 2 or step >= min(lab.shape) or int(cam[0]) % 10 != 5:
        raise ValueError("wrong validation grid")
    y, x = np.mgrid[step // 2 : lab.shape[0] : step, step // 2 : lab.shape[1] : step]
    pixels = np.c_[x.ravel(), y.ravel()]
    rays = hold.rays_for(pixels, lab.shape, cam)
    idx, t = hold.cast(rt, rays)
    use = np.flatnonzero((idx >= 0) & selected[np.maximum(idx, 0)])
    if not len(use):
        return np.zeros((0, 7))
    xyz = rays[use, :3] + rays[use, 3:] * t[use, None]
    inside, core, other = [
        pr.geometry.contains(xyz[:, :2], g, regions[z]) for z in ("E", "EC", "outside")
    ]
    if (core & other).any() or not np.array_equal(inside, core | other):
        raise ValueError("overlapping zones")
    use = use[inside]
    p = pixels[use]
    uv = (p.astype(float) + 0.5) * cam[-1] / np.array(lab.shape[::-1])
    pitch = t[use] / np.diag(cam[4])[:2].mean()
    return np.column_stack(
        (
            np.full(len(use), cam[0]),
            idx[use],
            core[inside],
            lab[p[:, 1], p[:, 0]],
            uv,
            pitch,
        )
    )


def pick(table, expected, quota=LIMIT, seed=SEED):
    if (
        not isinstance(quota, int)
        or quota < 1
        or table.ndim != 2
        or table.shape[1] != 7
        or not len(table)
        or not np.isfinite(table).all()
        or np.any(table[:, 6] <= 0)
        or (table[:, :4] != np.floor(table[:, :4])).any()
        or (table[:, 0] % 10 != 5).any()
        or (table[:, 1] < 0).any()
        or not np.isin(table[:, 2], [0, 1]).all()
        or not np.isin(table[:, 3], np.arange(8)).all()
        or len(np.unique(table[:, [0, 4, 5]], axis=0)) != len(table)
    ):
        raise ValueError("invalid rays")
    gi, face, core, ref = table[:, :4].astype(np.int64).T
    rng = np.random.default_rng(seed)
    counts = {}
    rows = []
    for zone, area in (("E", core >= 0), ("EC", core == 1), ("outside", core == 0)):
        totals = np.bincount(ref[area], minlength=8)
        old = expected[zone]
        if (
            totals.tolist() != old["changed_by_reference"]
            or totals[0] != old["no_reference"]
            or totals[1:].sum() != old["changed"]
            or totals[2] != old["gained"]
            or totals[5] != old["lost"]
            or totals[2] - totals[5] != old["net_agreement"]
        ):
            raise ValueError("different ray population")
        focus = area & np.isin(ref, [2, 5])

        def balance(vals):
            labels, idx = np.unique(vals[focus], return_inverse=True)
            sign = np.where(ref[focus] == 2, 1, -1)
            n = np.bincount(idx)
            s = np.bincount(idx, weights=sign).astype(np.int64)
            rank = np.argsort(s)
            return dict(
                total=len(labels),
                more_paving=int((s > 0).sum()),
                more_soil=int((s < 0).sum()),
                tie=int((s == 0).sum()),
                mixed=int((abs(s) < n).sum()),
                most_soil_net=int(s.min(initial=0)),
                most_paving_net=int(s.max(initial=0)),
                smallest_five_sum=int(np.minimum(s[rank[:5]], 0).sum()),
                largest_five_sum=int(np.maximum(s[rank[-5:]], 0).sum()),
            )

        counts[zone] = dict(
            by_reference=totals.tolist(),
            views=balance(gi),
            triangles=balance(face),
            faces_hit=len(np.unique(face[area])),
        )
        if zone == "E":
            continue
        for key in (2, 5):
            pool = np.flatnonzero(area & (ref == key))
            if len(pool) < quota:
                raise ValueError("inadequate population")
            rows.extend(rng.choice(pool, size=quota, replace=False))
    chosen = np.array(rows)[rng.permutation(len(rows))]
    if len(np.unique(chosen)) != len(chosen):
        raise ValueError("duplicate samples")
    return counts, chosen


def run(
    root,
    coverage,
    proposal,
    verify,
    earlier,
    study,
    views,
    frozen,
    selection,
    directory,
    out,
):
    import cv2

    cv2.setNumThreads(1)
    if out.exists():
        raise FileExistsError(out)
    audit = load_json(study)
    control = load_json(verify)
    loc = earlier / "projection_private.json"
    if (
        audit["code"] != digest(Path(gv.__file__))
        or audit["verification"] != digest(verify)
        or audit["digest"] != control["patch"]
        or audit["product"] != control["bound"]["product"]
        or audit["projection"] != digest(loc)
        or audit["checks"] != digest(earlier / "summary.json")
        or audit["split"] != "val"
        or control["split"] != "train"
        or control["projection"]["outside"] != 0
    ):
        raise ValueError("unverified input")
    obj, variants = hold.load_scene(root)
    patch = proposal / "soil_to_paving.npz"
    if (
        digest(patch) != audit["digest"]
        or digest(root / "product/manifest.json") != audit["product"]
    ):
        raise ValueError("unverified patch")
    with np.load(patch, allow_pickle=False) as src:
        ids = gv.check.validate_arrays(dict(src), *variants["product"])
    if len(ids) != control["steps"]["anchored"]:
        raise ValueError("wrong number of triangles")
    changed = np.zeros(len(obj.f), bool)
    changed[ids] = True
    items = pr.evaluation.load(frozen, selection, views, "val")
    grid, masks = pr.geometry.grid_data(coverage)
    path = root / "val_consistency/consistency.json"
    v = load_json(path)
    if (
        digest(path) != audit["source"]
        or v["run"] != digest(Path(hold.__file__))
        or v["grid"] != digest(coverage / "coverage_masks.npz")
        or v["summary"] != digest(coverage / "coverage_summary.json")
        or v["images"] != digest(views / "views.json")
        or v["masks"] != digest(directory / "evaluation.json")
        or v["split"] != "val"
        or v["step"] != audit["step"]
        or audit["n_views"] != len(items)
    ):
        raise ValueError("changed validation data")
    rt = gv.gl.cc.scene(obj.v, obj.f)
    parts = []
    for cam, lab, _, _ in hold.masks(items, views, directory, obj.table, "val", None):
        parts.append(cast_pixels(rt, cam, lab, grid, masks, v["step"], changed))
    if len(parts) != len(items):
        raise ValueError("incomplete evaluation")
    table = np.vstack(parts)
    counts, pick_ix = pick(table, audit["replay"]["whole"]["regions"])
    seen = counts["E"]["views"]
    if (
        seen["more_paving"] != audit["replay"]["whole"]["positive"]
        or seen["more_soil"] != audit["replay"]["whole"]["negative"]
    ):
        raise ValueError("changed view signs")
    private = []
    old_faces = {p["face"] for p in load_json(loc)["records"]}
    for i, (gi, face, core, lab, u, w, mpp) in enumerate(table[pick_ix], 1):
        view = dict(gi=int(gi), uv=[float(u), float(w)], mpp=float(mpp))
        private.append(
            dict(
                id=i,
                face=int(face),
                zone="EC" if core else "outside",
                mask=int(lab),
                pair=[view, view],
            )
        )
    out.mkdir(parents=True)
    plates = gv.gl.proposal_cards.draw(out, items, private, size=WIDTH)
    publish(out / "pixels_private.json", dict(records=private))
    meta = dict(
        source=digest(study),
        code=digest(Path(__file__)),
        split="val",
        step=v["step"],
        product=audit["product"],
        patch=audit["digest"],
        views=len(parts),
        faces=len(ids),
        counts=counts,
        seed=SEED,
        quota=LIMIT,
        sampled=len(private),
        sample_faces=len(set(int(z) for z in table[pick_ix, 1])),
        sample_views=len(set(int(z) for z in table[pick_ix, 0])),
        earlier_face_rays=sum(p["face"] in old_faces for p in private),
        resolution=WIDTH,
        index=digest(out / "pixels_private.json"),
        plates=plates,
        image_code=digest(Path(gv.gl.proposal_cards.__file__)),
        note="Uniform sample without replacement within each region by changed reference label (2/5). Same validation photo and pixel shown twice with different crop scales. Repeated photos, surfaces and objects are possible. Not a scene estimate or independent truth. No fitting or test data.",
    )
    publish(out / "summary.json", meta)
    print("Validation pixels and crops saved", len(private), len(plates))


def compare(rows, obs, quota):
    n = len(rows)
    if (
        n != 4 * quota
        or quota < 1
        or [p["id"] for p in rows] != list(range(1, n + 1))
        or obs.shape != (n,)
        or obs.dtype.kind not in "iu"
        or not np.isin(obs, np.arange(8)).all()
    ):
        raise ValueError("invalid observations")
    sample = []
    for p, k in zip(rows, obs, strict=True):
        if (
            p["mask"] not in [2, 5]
            or p["zone"] not in ["EC", "outside"]
            or len(p["pair"]) != 2
            or p["pair"][0] != p["pair"][1]
        ):
            raise ValueError("wrong reference or mismatched view")
        sample.append(
            dict(
                ordinal=p["id"],
                zone=p["zone"],
                mask=p["mask"],
                photo=int(k) if k else None,
            )
        )
    records = {}
    for zone in ("E", "EC", "outside"):
        results = {}
        for mask in (2, 5):
            valid = np.asarray(
                [p["mask"] == mask and (zone == "E" or p["zone"] == zone) for p in rows]
            )
            if valid.sum() != quota * (2 if zone == "E" else 1):
                raise ValueError("incorrect sample size")
            a = np.bincount(obs[valid].astype(np.int64), minlength=8)
            results["gained" if mask == 2 else "lost"] = dict(
                n=int(valid.sum()),
                photographed_paving=int(a[2]),
                photographed_soil=int(a[5]),
                unclear=int(a[0]),
                other=int(valid.sum() - a[0] - a[2] - a[5]),
                readings=a.tolist(),
                views=len({p["pair"][0]["gi"] for i, p in enumerate(rows) if valid[i]}),
                faces=len({p["face"] for i, p in enumerate(rows) if valid[i]}),
            )
        records[zone] = results
    return records, sample


def score(out, answers, report):
    if report.exists():
        raise FileExistsError(report)
    src = out / "summary.json"
    q = load_json(src)
    loc = out / "pixels_private.json"
    notes = load_json(answers)
    if (
        q["split"] != "val"
        or q["code"] != digest(Path(__file__))
        or q["index"] != digest(loc)
        or q["image_code"] != digest(Path(gv.gl.proposal_cards.__file__))
        or any(digest(out / k) != v for k, v in q["plates"].items())
        or notes["split"] != "val"
        or notes["study"] != digest(src)
    ):
        raise ValueError("different validation photos")
    labels = gv.gs.gv.decode(notes["labels"], q["sampled"])
    result, sample = compare(load_json(loc)["records"], labels, q["quota"])
    publish(
        report,
        dict(
            **q,
            study=digest(src),
            readings=digest(answers),
            observer=notes["observer"],
            result=result,
            sample=sample,
        ),
    )
    print(result["E"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="mode", required=True)
    for mode, names in (
        (
            "run",
            "root coverage proposal verify earlier study views frozen selection directory out",
        ),
        ("score", "out answers report"),
    ):
        s = cmd.add_parser(mode)
        for a in names.split():
            s.add_argument(a, type=Path)
    d = vars(p.parse_args())
    (run if d.pop("mode") == "run" else score)(**d)
