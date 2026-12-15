"""Pair vehicle representations on the same held-out pixels, including occlusion.

Match by the frozen measured centre only. Never pick a box, mask, pose or
object by its test IoU. Report lost views, ambiguous proposals, and all
visible pairs. Temporary render layers must not be exported as RF geometry.
"""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from scratch.m3.photo_surface import project
from scratch.m3.refine import geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4 import holdout, evaluation
from scratch.m4.vehicle import contour, fit_library as fit, ownership


def placements(root, kit):
    p = root / "vehicle/contour/refinement.json"
    b, dec, assets, keep, pair, inferred, _ = contour.inputs(root, kit)
    data = load_json(p)
    if (
        data["code"] != digest(Path(contour.__file__))
        or data["sampler"] != digest(Path(holdout.__file__))
        or data["input"] != digest(root / "vehicle/ownership/ownership.json")
        or [v["track"] for v in data["rows"]] != sorted(keep)
    ):
        raise ValueError("stale or incomplete refinement")
    by = {}
    for row in data["rows"]:
        i = row["track"]
        original = dec["objects"][i - 1]
        pose = row["pose"]
        if (
            pose["track"] != i
            or pose["body"] != original["body"]
            or pose["reasons"]
            or pose["footing"] != original["footing"]
            or pose["front_axis"] != original["front_axis"]
            or (row["chosen"] == "trial") != (not row["trial"]["trial_reasons"])
            or pose != (row["trial"] if row["chosen"] == "trial" else original)
        ):
            raise ValueError("inconsistent accepted pose")
        asset = assets[pose["body"]]
        m = np.asarray(pose["matrix"])
        fit.check_pose(asset, pose["footing"], m)
        if not np.allclose(
            asset["dims"] * pose["scale"], pose["dimensions"]
        ) or not np.allclose(m[:3, 3], pose["base"]):
            raise ValueError("asset size drift")
        center = fit.world(
            np.array([[0.0, 0.0, asset["dims"][2] * 0.5]]), np.array(original["matrix"])
        )[0]
        by[i] = dict(
            anchor=center,
            pose=pose,
            asset=asset,
            v=fit.world(asset["v"], m),
            f=asset["f"],
            flags=row["limits"],
            source=np.flatnonzero(pair == i),
        )
    return b, by, pair, inferred


def compact(v, f):
    ids, idx = np.unique(f.ravel(), return_inverse=True)
    return v[ids], idx.reshape(-1, 3)


def layered(b, by, pair, inferred):
    selected = np.isin(pair, list(by))
    if not selected.any() or not (~selected).any():
        raise ValueError("empty pairing")
    # One shared static BVH. Each alternative only contains its own car geometries.
    static = geometry.scene(b.v, b.f[~selected])
    v, f = compact(b.v, b.f[selected])
    original = geometry.scene(v, f)
    old = np.where(inferred[selected], 0, pair[selected])
    newv = []
    newf = []
    owner = []
    nv = 0
    for i, obj in by.items():
        newv.append(obj["v"])
        newf.append(obj["f"] + nv)
        owner.append(np.full(len(obj["f"]), i, dtype=np.int32))
        nv += len(obj["v"])
    new = geometry.scene(np.concatenate(newv), np.concatenate(newf))
    return static, dict(
        macro=(original, old),
        paired=(original, pair[selected]),
        kit=(new, np.concatenate(owner)),
    )


def visible_owner(ids, t, wall, owner):
    if ids.shape != t.shape or t.shape != wall.shape or np.any(ids >= len(owner)):
        raise ValueError("invalid ray ownership")
    visible = (ids >= 0) & np.isfinite(t) & (t < wall)
    result = np.zeros(len(ids), np.int32)
    result[visible] = owner[ids[visible]]
    return result


def render(scenes, cam, shape, lo, hi, n):
    static, variants = scenes
    y, x = np.indices(tuple((hi - lo)[::-1]))
    pix = np.c_[x.ravel(), y.ravel()] + lo
    rays = holdout.rays_for(pix, shape, cam)
    _, wall = holdout.cast(static, rays)
    out = {}
    cache = {}
    for name, (rt, owner) in variants.items():
        if id(rt) not in cache:
            cache[id(rt)] = holdout.cast(rt, rays)
        ids, t = cache[id(rt)]
        ids = visible_owner(ids, t, wall, owner)
        out[name] = (ids == n).reshape(y.shape)
    return out


def proposals(boxes, packed, width, opts):
    rows = []
    vehicles = boxes[boxes[:, 0] == 7]
    if len(vehicles) != len(packed):
        raise ValueError("box/mask order error")
    for j, (box, bits) in enumerate(zip(vehicles, packed, strict=True)):
        if box[2] < opts["min_mask_quality"]:
            continue
        size = box[5:7] - box[3:5]
        if min(size) < opts["min_box_short_px"]:
            continue
        mask = np.unpackbits(bits, axis=1, count=width).astype(bool)
        iy, ix = np.nonzero(mask)
        if len(ix) < max(opts["min_pixels"], opts["min_box_fill"] * np.prod(size)):
            continue
        lo, hi = np.array([ix.min(), iy.min()]), np.array([ix.max() + 1, iy.max() + 1])
        if (lo < 1).any() or (hi >= mask.shape[::-1]).any():
            continue
        rows.append(
            dict(
                index=j,
                mask=mask,
                lo=lo,
                hi=hi,
                quality=float(box[2]),
                center=np.array([ix.mean() + 0.5, iy.mean() + 0.5]),
                pixels=len(ix),
                ambiguous=False,
            )
        )
    for j, a in enumerate(rows):
        for z in rows[j + 1 :]:
            lower = np.maximum(a["lo"], z["lo"])
            upper = np.minimum(a["hi"], z["hi"])
            if np.any(lower >= upper):
                continue
            area = np.s_[lower[1] : upper[1], lower[0] : upper[0]]
            if (a["mask"][area] & z["mask"][area]).sum() > min(
                a["pixels"], z["pixels"]
            ) * opts["max_mask_overlap"]:
                a["ambiguous"] = z["ambiguous"] = True
    return rows


def match(centers, boxes, opts):
    status = {k: "no_mask" for k in centers}
    if not boxes or not centers:
        return status, {}
    tracks = list(centers)
    pts = np.array(list(centers.values()))
    ref = np.array([p["center"] for p in boxes])
    size = np.array([p["hi"] - p["lo"] for p in boxes])
    d = np.linalg.norm((pts[:, None, :] - ref[None, :, :]) / size[None, :, :], axis=2)
    use = {}
    for ix, k in enumerate(tracks):
        j = int(d[ix].argmin())
        value = d[ix, j]
        if value > opts["max_center_offset"]:
            continue
        # Require a mutual nearest, separated in both directions.
        if (
            boxes[j]["ambiguous"]
            or (d[:, j] <= value + opts["mask_ambiguity"]).sum() != 1
            or (d[ix] <= value + opts["mask_ambiguity"]).sum() != 1
        ):
            status[k] = "ambiguous"
            continue
        status[k] = "candidate"
        use[k] = j
    if len(set(use.values())) != len(use):
        raise ValueError("duplicated assignment")
    return status, use


def overlap(ref, pred):
    if (
        ref.shape != pred.shape
        or ref.dtype != bool
        or pred.dtype != bool
        or not ref.any()
    ):
        raise ValueError("invalid paired masks")
    both = int((ref & pred).sum())
    either = int((ref | pred).sum())
    return dict(iou=both / either, intersect=both, union=either, area=int(pred.sum()))


def visible_bounds(points, cam, shape):
    uv, valid = project(points, cam)
    if not valid.all():
        return None
    xy = uv * np.array(shape[::-1]) / cam[-1]
    return np.floor(xy.min(0)).astype(int), np.ceil(xy.max(0)).astype(int)


def inspect(cam, lab, packed, boxes, by, b, scenes, opts, retain=False):
    shape = lab.shape
    detections = proposals(boxes, packed, shape[1], opts)
    centers = {}
    bounds = {}
    excluded = {}
    for n, obj in by.items():
        q, good = project(obj["anchor"][None], cam)
        if not good[0]:
            excluded[n] = "outside"
            continue
        pts = np.r_[b.v[np.unique(b.f[obj["source"]])], obj["v"]]
        bound = visible_bounds(pts, cam, shape)
        if bound is None:
            excluded[n] = "truncated"
            continue
        centers[n] = q[0] * np.array(shape[::-1]) / cam[-1]
        bounds[n] = bound
    status, use = match(centers, detections, opts)
    status.update(excluded)
    paired = []
    for n, j in use.items():
        det = detections[j]
        lo = np.minimum(bounds[n][0], det["lo"]) - opts["margin_px"]
        hi = np.maximum(bounds[n][1], det["hi"]) + opts["margin_px"]
        if np.any(lo < 1) or np.any(hi >= shape[::-1]):
            status[n] = "truncated"
            continue
        ref = det["mask"][lo[1] : hi[1], lo[0] : hi[0]]
        preds = render(scenes, cam, shape, lo, hi, n)
        if any(
            x[0].any() or x[-1].any() or x[:, 0].any() or x[:, -1].any()
            for x in preds.values()
        ):
            raise ValueError("cropped projection")
        status[n] = "paired"
        row = dict(
            track=n,
            gi=cam[0],
            mask=det["index"],
            quality=det["quality"],
            pixels=det["pixels"],
            box=[*lo.tolist(), *hi.tolist()],
            scores={v: overlap(ref, p) for v, p in preds.items()},
        )
        if retain:
            row.update(ref=ref, renders=preds)
        paired.append(row)
    if (
        set(status) != set(by)
        or "candidate" in status.values()
        or status
        and list(status.values()).count("paired") != len(paired)
    ):
        raise ValueError("unaccounted comparison")
    return paired, status


def summarize(cases, by, items, ledger, opt):
    rows = []
    for n, candidate in by.items():
        pairs = [p for p in cases if p["track"] == n]
        centers = [items[p["gi"]][0][2] for p in pairs]
        angle = ownership.span(centers, candidate["anchor"])
        if len(set(p["gi"] for p in pairs)) != len(pairs) or sum(
            ledger[n].values()
        ) != len(items):
            raise ValueError("duplicate or incomplete frame")
        medians = {
            name: float(np.median([p["scores"][name]["iou"] for p in pairs]))
            if pairs
            else None
            for name in ("macro", "paired", "kit")
        }
        flags = candidate["flags"].copy()
        if len(pairs) < opt["min_photos"]:
            flags.append("insufficient_photos")
        if angle < opt["min_baseline_deg"]:
            flags.append("angle")
        if not pairs or medians["kit"] < opt["min_iou"]:
            flags.append("external_silhouette")
        if pairs and medians["kit"] <= max(medians["paired"], medians["macro"]):
            flags.append("no_improvement")
        rows.append(
            dict(
                track=n,
                body=candidate["pose"]["body"],
                fit=candidate["pose"]["fit_iou"],
                held=candidate["pose"]["check_iou"],
                angle_deg=angle,
                summary=medians,
                pairs=len(pairs),
                status=dict(ledger[n]),
                limitations=flags,
            )
        )
    return rows


def run(
    root,
    kit,
    frozen,
    selection,
    views,
    directory,
    options,
    out,
    split="val",
    lock=None,
    expected=None,
    selection_file=None,
):
    cfg = root / "vehicle/contour/refinement.json"
    items = evaluation.load(frozen, selection, views, split, lock, expected)
    if split == "test":
        if not selection_file:
            raise ValueError("missing validation selection")
        holdout.require_bound(
            lock,
            expected,
            [
                root / "product/manifest.json",
                cfg,
                Path(__file__),
                Path(holdout.__file__),
                options,
                selection_file,
                kit / "library.json",
            ],
        )
    opt = load_json(options)
    if opt["min_iou"] < 0.85 or opt["min_photos"] < 2:
        raise ValueError("unsupported target")
    b, by, pair, inferred = placements(root, kit)
    active = None
    if selection_file:
        prior = load_json(selection_file)
        if (
            prior["split"] != "val"
            or prior["cfg"] != digest(cfg)
            or prior["options"] != opt
            or prior["code"] != digest(Path(__file__))
        ):
            raise ValueError("changed development run")
        active = prior["eligible"]
        if sorted(active) != sorted(
            q["track"] for q in prior["rows"] if not q["limitations"]
        ):
            raise ValueError("selection drift")
        by = {n: by[n] for n in active}
    cases = []
    ledger = {n: Counter() for n in by}
    if by:
        scenes = layered(b, by, pair, inferred)
        for cam, labels, packed, boxes in holdout.masks(
            items, views, directory, b.table, split, expected
        ):
            observations, status = inspect(
                cam, labels, packed, boxes, by, b, scenes, opt
            )
            cases.extend(observations)
            for n, k in status.items():
                ledger[n][k] += 1
    rows = summarize(cases, by, items, ledger, opt)
    eligible = [q["track"] for q in rows if not q["limitations"]]
    report = dict(
        split=split,
        expected=expected,
        development=active,
        options=opt,
        code=digest(Path(__file__)),
        cfg=digest(cfg),
        items=len(items),
        n_pairs=len(cases),
        rows=rows,
        eligible=eligible,
        cases=cases,
        masks=digest(directory / "evaluation.json"),
        views=digest(views / "views.json"),
        note="SAM masks on distinct photos are a consistency check only. One vote per matched view. Macro excludes unresolved faces, paired includes inferred islands. Test assesses a frozen cohort, never refits it.",
    )
    out.mkdir(parents=True, exist_ok=False)
    publish(out / "comparison.json", report)
    print(split, len(items), "photos", len(cases), "matched", "passed", eligible)
    for row in rows:
        print(row["track"], row["pairs"], row["summary"], row["limitations"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in [
        "root",
        "kit",
        "frozen",
        "selection",
        "views",
        "directory",
        "options",
        "out",
    ]:
        p.add_argument(key, type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--lock", type=Path)
    p.add_argument("--expected")
    p.add_argument("--selection-file", type=Path)
    run(**vars(p.parse_args()))
