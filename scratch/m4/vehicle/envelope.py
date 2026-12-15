"""Infer physical length, width, height and a ground-constrained axis from camera silhouettes.

No candidate dimension is obtained from a CLIP prediction. Pixel hulls (not instance
masks) give an optimistic check here. Final approval needs the rasterized asset.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scratch.m3.photo_surface import project
from scratch.m3.refine.patch_probe import directions
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import tracks, crops


def rounded():
    """Symmetric coarse envelope, unknown front/rear. Height origin at wheel contact."""
    sections = [
        (0.35, 0.37, 0),
        (0.48, 0.45, 0.15),
        (0.5, 0.42, 0.47),
        (0.405, 0.5, 0.49),
        (0.37, 0.44, 0.72),
        (0.245, 0.375, 1.0),
    ]
    return np.array(
        [[x * a, y * b, z] for a, b, z in sections for x in [-1, 1] for y in [-1, 1]]
    )


def frame(p, plane):
    x, y, yaw = p[:3]
    grad = np.array(plane["dz_dxy"])
    origin = np.array(plane["origin_xy"])
    fwd = np.array([np.cos(yaw), np.sin(yaw)])
    ex = np.r_[fwd, grad @ fwd]
    ex /= np.linalg.norm(ex)
    up = np.r_[-grad, 1.0]
    up /= np.linalg.norm(up)
    ey = np.cross(up, ex)
    return np.array([x, y, plane["z_at_origin"] + grad @ ([x, y] - origin)]), np.stack(
        (ex, ey, up)
    )


def place(p, plane, shape):
    xyz, rot = frame(p, plane)
    return shape * p[3:] @ rot + xyz


def matrix(p, plane):
    base, rot = frame(p, plane)
    transform = np.eye(4)
    transform[:3, :3] = rot.T * p[3:]
    transform[:3, 3] = base
    return transform


def observation(row, cam):
    if row["gi"] != cam[0] or cam[0] % 5 == 0:
        raise ValueError("invalid or held-out camera")
    unit = directions(np.array([row["uv"]]), cam)[0]
    side = cam[3][0].copy()
    side -= unit * (side @ unit)
    side /= np.linalg.norm(side)
    return (
        cam[2],
        np.stack([side, np.cross(unit, side), unit], axis=1),
        directions(np.asarray(row["hull"]), cam),
    )


def poles(n):
    if n < 8 or n % 2:
        raise ValueError("expected paired support directions")
    angle = 2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(angle), np.sin(angle)])


def polar(source, origin, n):
    axis = poles(n)
    centers, basis, rays = zip(*source)
    centers, basis = np.array(centers), np.array(basis)
    lever = ((origin - centers) * basis[:, :, 2]).sum(1)
    if not np.isfinite(lever).all() or np.min(lever) < 4:
        raise ValueError("unsafe camera range")
    offsets = []
    for d, b, v in zip(lever, basis, rays):
        rel = v @ b
        if np.min(rel[:, 2]) <= 0:
            raise ValueError("invalid view angle")
        offsets.append(((rel[:, :2] / rel[:, 2:]) @ axis).max(0) * d)
    return centers, basis, lever, axis, np.array(offsets)


def errors(xyz, spec):
    center, basis, lever, axis, obs = spec
    local = (xyz[None] - center[:, None]) @ basis
    if (local[..., 2] <= 0).any():
        raise ValueError("behind camera")
    return ((local[..., :2] / local[..., 2:]) @ axis).max(1) * lever[:, None] - obs


def diverse(ids, views, opt):
    if len(ids) <= opt["maximum_views"]:
        return list(ids)
    a = np.array([views[i]["unit"] for i in ids])
    sel = [int(np.argmax([views[i]["pixels"] for i in ids]))]
    for _ in range(opt["maximum_views"] - 1):
        similar = (a @ a[sel].T).max(1)
        similar[sel] = np.inf
        sel.append(int(np.argmin(similar)))
    return [ids[k] for k in sel]


def span(ids, views):
    a = np.array([views[i]["unit"] for i in ids])
    return float(np.degrees(np.arccos(np.clip((a @ a.T).min(), -1, 1))))


def solve(spec, center, plane, shape, h, opt, initial=None, local_angle=np.pi / 3):
    lo = np.r_[center[:2] - opt["max_translation_m"], -np.inf, opt["min_dimensions_m"]]
    hi = np.r_[center[:2] + opt["max_translation_m"], np.inf, opt["max_dimensions_m"]]

    def fun(v):
        err = errors(place(v, plane, shape), spec).ravel()
        return np.r_[err, np.repeat(opt["roof_weight"] * (v[5] - h), len(spec[0]))]

    if initial is None:
        n = opt["coarse_angle_steps"]
        old = spec[-1]
        width = old + np.roll(old, old.shape[1] // 2, axis=1)
        dims = np.median(
            np.c_[width.max(1), width.min(1), np.full(len(width), h)], axis=0
        )

        def cost(yaw):
            p = np.clip(np.r_[center[:2], yaw, dims], lo, hi)
            return np.median(abs(fun(p))), p

        initial = min((cost(k * np.pi / n) for k in range(n)), key=lambda x: x[0])[1]
    else:
        lo[2] = initial[2] - local_angle
        hi[2] = initial[2] + local_angle
    fit = least_squares(
        fun,
        np.clip(initial, lo, hi),
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=opt["loss_scale_m"],
        max_nfev=opt["max_iterations"],
        ftol=2e-6,
        xtol=2.0e-7,
    )
    if not np.isfinite(fit.x).all():
        raise ValueError("nonfinite solution")
    near = min(np.min(fit.x - lo), np.min(hi - fit.x)) < 0.001
    return fit.x, dict(
        converged=bool(fit.success),
        bound=bool(near),
        iterations=fit.nfev,
        mae_m=float(np.mean(abs(fit.fun[: spec[-1].size]))),
    )


def hull_iou(p, q):
    a, b = [cv2.convexHull(np.asarray(x, "f")) for x in [p, q]]
    overlap = cv2.intersectConvexConvex(a, b)[0]
    union = cv2.contourArea(a) + cv2.contourArea(b) - overlap
    return float(np.clip(overlap / union, 0.0, 1.0)) if union > 0 else 0.0


def validate(xyz, cam, v):
    uv, good = project(xyz, cam)
    if not good.all():
        return 0.0
    return hull_iou(uv, v["hull"])


def area(p, plane):
    q = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
    return place(p, plane, q)[:, :2]


def collisions(cases, threshold):
    """The better independent fit survives. Suppression is explicit, never count overlaps twice."""
    keep = []
    for s in sorted(cases, key=lambda t: (-t["fit_iou"], -len(t["fit"]), t["track"])):
        if s["reasons"]:
            continue
        poly = np.asarray(s["footprint"], "f")
        overlap = [
            (
                cv2.intersectConvexConvex(poly, np.asarray(r["footprint"], "f"))[0],
                r["track"],
            )
            for r in keep
            if abs(s["base"][2] - r["base"][2])
            < max(s["dimensions"][2], r["dimensions"][2])
        ]
        size, key = max(overlap, default=(0, None))
        if size > threshold:
            s["reasons"].append("occupancy_conflict")
            s["conflict_with"] = key
            s["conflict_m2"] = size
        else:
            keep.append(s)
    return keep


def compare(x, y):
    dyaw = (x[2] - y[2] + np.pi / 2) % np.pi - np.pi / 2
    return dict(
        center_m=float(np.linalg.norm(x[:2] - y[:2])),
        axis_deg=float(abs(np.degrees(dyaw))),
        lwh_m=abs(x[3:] - y[3:]).tolist(),
    )


def measure(obj, part, views, cams, opts):
    fit = part["fit"]
    check = part["check"]
    if (
        set(fit) & set(check)
        or sorted(fit + check) != sorted(obj["views"])
        or len(set(obj["views"])) != len(obj["views"])
        or not check
    ):
        raise ValueError("leaking internal comparison")
    shape = rounded()
    plane = obj["ground"]
    ids = diverse(fit, views, opts)
    reasons = []
    result = dict(
        track=obj["track"],
        fit=fit,
        used=ids,
        check=check,
        plane=plane,
        reasons=reasons,
        fit_iou=0.0,
    )
    if not plane:
        reasons.append(obj["ground_state"])
        return result
    if (
        len(ids) < opts["min_support"]
        or span(ids, views) < opts["min_fit_separation_deg"]
    ):
        reasons.append("low_parallax")
        return result
    origin = np.median([views[j]["anchor"] for j in ids], axis=0)
    h = np.median([views[j]["roof_z"] for j in ids]) - plane["z_at_origin"]
    obs = {j: observation(views[j], cams[views[j]["gi"]]) for j in ids}

    def fit_on(keys, initial=None):
        spec = polar([obs[j] for j in keys], origin, opts["directions"])
        return solve(spec, origin, plane, shape, h, opts, initial)

    p, info = fit_on(ids)
    # Alternating acquisition times expose sensitivity to the view choice.
    first, ia = fit_on(sorted(ids, key=lambda j: views[j]["gi"])[::2], p)
    second, ib = fit_on(sorted(ids, key=lambda j: views[j]["gi"])[1::2], p)
    jitter = compare(first, second)
    xyz = place(p, plane, shape)
    marks = [
        dict(view=j, iou=validate(xyz, cams[views[j]["gi"]], views[j]))
        for j in fit + check
    ]
    mid = float(np.median([s["iou"] for s in marks[: len(fit)]]))
    internal = [s["iou"] for s in marks[len(fit) :]]
    pose = matrix(p, plane)
    if not info["converged"] or info["bound"]:
        reasons.append("poor_geometry_fit")
    if mid < opts["min_fit_iou"]:
        reasons.append("low_fit_overlap")
    if (
        np.median(internal) < opts["min_check_iou"]
        or min(internal) < opts["min_check_single_iou"]
    ):
        reasons.append("check_disagrees")
    if abs(p[5] - h) > opts["max_height_gap_m"]:
        reasons.append("height_disagrees")
    if (
        not ia["converged"]
        or not ib["converged"]
        or jitter["center_m"] > opts["max_center_jitter_m"]
        or np.any(np.array(jitter["lwh_m"]) > opts["max_lwh_jitter_m"])
        or jitter["axis_deg"] > opts["max_axis_jitter_deg"]
    ):
        reasons.append("unstable")
    result.update(
        base=pose[:3, 3].tolist(),
        p=p.tolist(),
        matrix=pose.tolist(),
        dimensions=p[3:].tolist(),
        yaw_deg=float(np.degrees(p[2]) % 180),
        height_hint=float(h),
        jitter=jitter,
        fit_info=info,
        fit_iou=mid,
        check_iou=float(np.median(internal)),
        marks=marks,
        footprint=area(p, plane).tolist(),
        pose_uncertainty="No front/rear from a symmetric envelope. Ground interpolated from road pixels. Silhouette and shared calibration errors remain.",
    )
    return result


def run(root, selection, options, out):
    opts = load_json(options)
    if opts["shape"] != "rounded_midroof_v1":
        raise ValueError("unrecognized envelope")
    m = root / "vehicle"
    tr = m / "tracks.json"
    plan = m / "crops/plan.json"
    data = load_json(tr)
    config = load_json(plan)
    cams, poses, seg = tracks.table_for(root, selection)
    if (
        data["split"] != "train"
        or data["table"] != digest(selection)
        or data["poses"] != poses
        or data["code"] != digest(Path(tracks.__file__))
        or data["binding"]["frame_index"] != digest(seg / "index.json")
        or config["tracks"] != digest(tr)
        or config["code"] != digest(Path(crops.__file__))
        or len(config["objects"]) != len(data["tracks"])
    ):
        raise ValueError("input tracks changed")
    objects = []
    for group, parts in zip(data["tracks"], config["objects"]):
        if group["track"] != parts["track"] or crops.partition(
            data["views"], group["views"], config["options"]
        ) != (parts["fit"], parts["check"]):
            raise ValueError("repartitioned")
        objects.append(measure(group, parts, data["views"], cams, opts))
    kept = collisions(objects, opts["max_lw_overlap_m2"])
    summary = dict(
        total=len(objects),
        usable=len(kept),
        reasons=dict(Counter(k for q in objects for k in q["reasons"])),
    )
    out.mkdir(exist_ok=False, parents=True)
    publish(
        out / "fits.json",
        dict(
            options=opts,
            code=digest(Path(__file__)),
            plan=digest(plan),
            tracks=digest(tr),
            summary=summary,
            objects=objects,
            note="Ground ring and association use training observations. Check silhouettes withheld only from the shape solve; no val or test data used here.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
