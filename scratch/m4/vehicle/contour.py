"""Refine only the instanced transform by first-hit training silhouettes.

The coarse, released mesh never moves. Re-score the scene using the same
footing and collision tests. Rejected poses keep their preliminary transform
and failed tracks keep the original scene. No validation or test photos here.
"""

import argparse
from pathlib import Path
from collections import Counter
import time

import cv2
import numpy as np
from scratch.m3.refine import geometry, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout
from scratch.m4.vehicle import clearance, ownership, tracks, fit_library as fit
from scratch.m4.vehicle import envelope as ev


def inputs(root, kit):
    b, dec, assets = clearance.scene_inputs(root, kit)
    veh = root / "vehicle"
    reg = veh / "ownership/regions.npz"
    audit = load_json(veh / "ownership/ownership.json")
    initial = load_json(veh / "clearance/clearance.json")
    if (
        audit["code"] != digest(Path(ownership.__file__))
        or audit["binding"] != b.binding
        or audit["regions"] != digest(reg)
        or audit["clearance"] != digest(veh / "clearance/clearance.json")
        or audit["review"] != digest(veh / "reviewed/decisions.json")
        or initial["code"] != digest(Path(clearance.__file__))
        or audit["product"] != digest(root / "product/manifest.json")
    ):
        raise ValueError("ownership inputs changed")
    with np.load(reg) as z:
        pair = z["paired"]
        inferred = z["inferred"]
    keep = {row["track"]: row for row in audit["rows"] if not row["reasons"]}
    if (
        pair.shape != (len(b.f),)
        or np.any(pair < 0)
        or inferred.shape != pair.shape
        or set(np.unique(pair[pair > 0])) != set(keep)
        or np.any(inferred & (pair == 0))
        or np.any((pair > 0) & (b.data["label_id"] != np.where(inferred, 0, 7)))
    ):
        raise ValueError("unpaired counterfactual or non-car removal")
    return b, dec, assets, keep, pair, inferred, initial["options"]


def samples(obs, opt):
    blocks = []
    truth = []
    sizes = []
    used = set()
    for cam, mask in obs:
        gi = cam[0]
        if gi in used or gi % 5 == 0:
            raise ValueError("duplicate or held-out train image")
        used.add(gi)
        pos = mask["pos"]
        wh = np.rint(cam[-1] / mask["scale"]).astype(int)
        margin = (
            np.ceil((pos.max(0) + 1 - pos.min(0)) * opt["margin_fraction"]).astype(int)
            + 2
        )
        low = np.maximum(pos.min(0) - margin, 1)
        high = np.minimum(pos.max(0) + margin + 1, wh - 1)
        if np.any(pos < low) or np.any(pos >= high):
            raise ValueError("truncated silhouette")
        target = np.zeros(tuple((high - low)[::-1]), bool)
        target[tuple((pos - low).T[::-1])] = True
        y, x = np.indices(target.shape)
        pix = np.c_[x.ravel(), y.ravel()] + low
        rays = holdout.rays_for(pix, tuple(wh[::-1]), cam)
        truth.append(target.ravel())
        blocks.append(rays)
        sizes.append(len(pix))
    if not blocks:
        raise ValueError("no fit masks")
    return np.concatenate(blocks), np.concatenate(truth), np.cumsum([0, *sizes])[:-1]


def score_cast(data, rt, matrix):
    rays, target, offsets = data
    # The detector masks are in image space. Transform rays to the fixed
    # asset; avoiding re-building the BVH makes this usable on a CPU.
    a = matrix[:3, :3]
    local = np.empty_like(rays)
    local[:, :3] = (rays[:, :3] - matrix[:3, 3]) @ a / (a[:, 0] @ a[:, 0])
    local[:, 3:] = rays[:, 3:] @ a
    pred = rt.test_occlusions(local, nthreads=2).numpy()
    numerator = np.add.reduceat((target & pred).astype(np.int32), offsets)
    union = np.add.reduceat((target | pred).astype(np.int32), offsets)
    return numerator / union


def constraints(obj, shape, asset, cfg, opt):
    p = np.array(shape["p"])
    limits = fit.scale_interval(p, asset["dims"], shape["height_hint"], cfg)
    if not limits:
        raise ValueError("invalid scale prior")
    start = np.r_[obj["base"][:2], np.radians(obj["yaw_deg"]), obj["scale"]]
    ref = np.r_[p[:2], p[2] + np.pi * obj["front_axis"]]
    start[2] += np.round((ref[2] - start[2]) / (2 * np.pi)) * 2 * np.pi
    prior = np.array([cfg["center_limit_m"]] * 2 + [np.radians(cfg["axis_limit_deg"])])
    change = np.array(
        [opt["max_adjustment_xy_m"]] * 2
        + [np.radians(opt["max_adjustment_deg"]), opt["max_adjustment_scale"]]
    )
    lo = np.maximum(np.r_[ref - prior, limits[0]], start - change)
    hi = np.minimum(np.r_[ref + prior, limits[1]], start + change)
    if (
        np.any(start < lo - 1.0e-8)
        or np.any(start > hi + 1.0e-8)
        or not np.allclose(
            fit.similarity(start, shape["plane"]), obj["matrix"], rtol=0, atol=1e-8
        )
    ):
        raise ValueError("initial pose outside frozen prior")
    return start, lo, hi


def search(score, start, lo, hi, opt):
    step = np.r_[
        [opt["initial_step_xy_m"]] * 2,
        np.radians(opt["initial_step_deg"]),
        opt["initial_step_scale"],
    ]
    x = start.copy()
    if np.any(hi < lo) or np.any(step <= 0) or not np.isfinite([lo, hi, start]).all():
        raise ValueError("invalid contour search")
    trials = 1
    best = score(x)
    initial = best
    for i in range(opt["reductions"]):
        for _ in range(opt["rounds"]):
            moved = False
            for axis in (3, 0, 1, 2):
                base = x.copy()
                for sign in (-1, 1):
                    q = base.copy()
                    q[axis] = np.clip(q[axis] + sign * step[axis], lo[axis], hi[axis])
                    if q[axis] == base[axis]:
                        continue
                    value = score(q)
                    trials += 1
                    if value > best + 1e-8:
                        x, best, moved = q, value, True
            if not moved:
                break
        step *= 0.5
    if not np.isfinite([initial, best]).all():
        raise ValueError("nonfinite optimization")
    return x, dict(before=float(initial), after=float(best), evaluations=trials)


def trial(obj, shape, asset, cfg, opt, cams, views, masks):
    start, lo, hi = constraints(obj, shape, asset, cfg, opt)
    used = shape["used"]
    check = shape["check"]
    if (
        not used
        or not check
        or set(used) & set(check)
        or not set(used) <= set(obj["fit"])
    ):
        raise ValueError("overlapping fit groups")
    data = samples([(cams[views[j]["gi"]], masks[j]) for j in used], opt)
    rt = geometry.scene(asset["v"], asset["f"])

    def f(q):
        return score_cast(data, rt, fit.similarity(q, shape["plane"])).mean()

    x, progress = search(f, start, lo, hi, opt)
    mat = fit.similarity(x, shape["plane"])
    err = fit.check_pose(asset, shape["plane"], mat)
    xyz = fit.world(asset["v"], mat)
    marks = []
    for j in used + check:
        view = views[j]
        cam = cams[view["gi"]]
        uv, ok = fit.project(xyz, cam)
        val = fit.raster(uv, asset["f"], masks[j]) if ok.all() else 0.0
        marks.append(dict(view=j, gi=cam[0], iou=val, hull=ev.validate(xyz, cam, view)))
    first, second = marks[: len(used)], marks[len(used) :]
    val = np.array([v["iou"] for v in second])
    train = float(np.median([v["iou"] for v in first]))
    hold = float(np.median(val))
    reasons = []
    if train < max(
        obj["fit_iou"] + opt["trial_min_median_improvement"], cfg["fit_iou"]
    ):
        reasons.append("no_fit_gain")
    if hold < cfg["internal_iou"] or val.min() < cfg["min_individual"]:
        reasons.append("internal_check")
    if (
        np.median([v["hull"] for v in second])
        < shape["check_iou"] - cfg["delta_fit_hull"]
    ):
        reasons.append("hull_regression")
    dimensions = asset["dims"] * x[3]
    return dict(
        obj,
        matrix=mat.tolist(),
        dimensions=dimensions.tolist(),
        base=mat[:3, 3].tolist(),
        yaw_deg=float(np.degrees(x[2]) % 360),
        scale=float(x[3]),
        wheel_error_m=err,
        footprint=ev.area(np.r_[x[:3], dimensions], shape["plane"]).tolist(),
        fit_iou=train,
        check_iou=hold,
        marks=marks,
        trial_reasons=reasons,
        displacement=(mat[:3, 3] - obj["base"]).tolist(),
        search=progress,
    )


def recheck(obj, asset, b, local, ground, opts, pair):
    audit, car = clearance.inspect(obj, asset, b, local, ground, opts)
    n = obj["track"]
    reasons = [k for k in audit["reasons"] if k != "unresolved_inside"]
    if any(pair[i] != n for i in audit["other_inside"]):
        reasons.append("new_or_unresolved_overlap")
    if np.any((pair[car] != n) & (pair[car] > 0)):
        reasons.append("foreign_neighbour")
    mat = np.asarray(obj["matrix"])
    xyz = fit.world(asset["v"], mat)
    poly = cv2.convexHull(xyz[:, :2].astype("f"))[:, 0]
    area = np.array(obj["dimensions"]) * 0.5
    pad = np.array(opts["body_inset_m"])
    localtri = (b.v[b.f[car]] - mat[:3, 3]) @ mat[:3, :3] / obj["scale"] - [
        0,
        0,
        area[2],
    ]
    lo = pad - area
    lo[2] = opts["ground_clearance_m"] - area[2]
    inside = clearance.sat(localtri, lo, area - pad)
    if np.any(pair[car[inside]] != n):
        reasons.append("outside_paired_region")
    return dict(
        audit,
        reasons=reasons,
        outline=poly.tolist(),
        fit_iou=obj["fit_iou"],
        base=obj["base"],
        height=obj["dimensions"][2],
    )


def run(root, table, kit, options, out):
    ts = time.monotonic()
    b, dec, assets, keep, pair, inferred, opts = inputs(root, kit)
    folder = root / "vehicle"
    track = load_json(folder / "tracks.json")
    alt = load_json(folder / "aligned/alternatives.json")
    shapes = load_json(folder / "dims/fits.json")["objects"]
    cfg = alt["options"]
    opt = load_json(options)
    cams, poses, seg = tracks.table_for(root, table)
    if (
        track["table"] != digest(table)
        or track["poses"] != poses
        or track["split"] != "train"
        or opt["min_iou"] < 0.85
        or opt["min_group_views"] < 2
    ):
        raise ValueError("invalid fit data or lowered gate")
    masks = fit.mask_cache(cams, seg, track, [shapes[i - 1] for i in keep])
    g, t = terrain_grid.load_survey(root / "terrain", b)
    ground = clearance.support(b, g, t)
    trials = []
    for i in sorted(keep):
        original = dec["objects"][i - 1]
        if (
            original["track"] != i
            or original["reasons"]
            or original["check"] != shapes[i - 1]["check"]
        ):
            raise ValueError("incompatible candidate")
        proposal = trial(
            original,
            shapes[i - 1],
            assets[original["body"]],
            cfg,
            opt,
            cams,
            track["views"],
            masks,
        )
        trials.append(proposal)
        print(
            i,
            np.round(
                [
                    original["fit_iou"],
                    proposal["fit_iou"],
                    original["check_iou"],
                    proposal["check_iou"],
                ],
                4,
            ),
            proposal["trial_reasons"],
            round(time.monotonic() - ts, 1),
            flush=True,
        )
    boxes = ownership.regions(trials, opts["outer_margin_m"])
    checks = {}
    for candidate, ids in zip(trials, clearance.nearby(b.v, b.f, boxes), strict=True):
        n = candidate["track"]
        check = recheck(
            candidate, assets[candidate["body"]], b, ids, ground, opts, pair
        )
        candidate["trial_reasons"].extend(check["reasons"])
        checks[n] = check
    # Compare every change against all other placements. Reverting a
    # conflicting trial cannot create a new overlap without a second pass.
    while True:
        active = [
            checks[c["track"]] if not c["trial_reasons"] else keep[c["track"]]
            for c in trials
        ]
        changed = False
        for j, c in enumerate(trials):
            if c["trial_reasons"]:
                continue
            copies = [
                dict(row, reasons=[], fit_iou=0.0 if i == j else 1.0)
                for i, row in enumerate(active)
            ]
            clearance.plan_overlap(copies, opts)
            if copies[j]["reasons"]:
                c["trial_reasons"].append("new_pair_overlap")
                changed = True
        if not changed:
            break
    accepted = []
    ready = []
    for item in trials:
        n = item["track"]
        obj = item if not item["trial_reasons"] else dec["objects"][n - 1]
        flags = []
        if len(obj["check"]) < opt["min_group_views"]:
            flags.append("short_check")
        if min(obj["fit_iou"], obj["check_iou"]) < opt["min_iou"]:
            flags.append("silhouette")
        if not flags:
            ready.append(n)
        accepted.append(
            dict(
                track=n,
                chosen="trial" if obj is item else "initial",
                limits=flags,
                pose=obj,
                check=checks[n],
                trial=item,
            )
        )
    report = dict(
        eligible=len(trials),
        changes=sum(not t["trial_reasons"] for t in trials),
        fit=np.median([a["pose"]["fit_iou"] for a in accepted]).item()
        if trials
        else None,
        held=np.median([a["pose"]["check_iou"] for a in accepted]).item()
        if trials
        else None,
        ready=ready,
        rejections=dict(Counter(r for a in accepted for r in a["limits"])),
        trial_rejections=dict(Counter(r for a in trials for r in a["trial_reasons"])),
        seconds=time.monotonic() - ts,
    )
    out.mkdir(parents=True, exist_ok=False)
    publish(
        out / "refinement.json",
        dict(
            input=digest(folder / "ownership/ownership.json"),
            code=digest(Path(__file__)),
            sampler=digest(Path(holdout.__file__)),
            summary=report,
            rows=accepted,
            options=opt,
            note="Training split only. Both fit and reserved medians must meet 0.85 with multiple reserved views. Independent photos and scene occlusion review still required.",
        ),
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "table", "kit", "options", "out"]:
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
