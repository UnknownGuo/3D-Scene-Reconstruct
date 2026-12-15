"""Fit frozen metric assets to silhouette support functions at both headings.

Except for a single uniform scale, only rotation in the tangent plane and two
horizontal translations are optimized. Quality checks use the actual triangle
union in bound masks, not just a projected 3-D box or convex hull.
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

from scratch.m3.photo_surface import project
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import tracks, envelope as ev, library


def similarity(x, ground):
    base, rot = ev.frame(x, ground)
    matrix = np.eye(4)
    matrix[:3, :3] = x[3] * rot.T
    matrix[:3, 3] = base
    return matrix


def world(v, mat):
    return v @ mat[:3, :3].T + mat[:3, 3]


def check_pose(asset, plane, mat):
    a = mat[:3, :3]
    gram = a.T @ a
    if (
        not np.isfinite(mat).all()
        or not np.allclose(mat[3], [0, 0, 0, 1])
        or not np.allclose(gram, np.eye(3) * gram[0, 0], rtol=1.0e-8, atol=1.0e-9)
        or np.linalg.det(a) <= 0
    ):
        raise ValueError("not a positive similarity transform")
    p = world(asset["contacts"], mat)
    err = np.max(
        abs(
            p[:, 2]
            - plane["z_at_origin"]
            - (p[:, :2] - plane["origin_xy"]) @ plane["dz_dxy"]
        )
    )
    if err > 0.002:
        raise ValueError("wheel not grounded")
    return float(err)


def scale_interval(p, d, h, opt):
    delta = np.asarray(opt["max_asset_delta_m"])
    lo = max(
        opt["scale_min"],
        np.max((p[3:] - delta) / d),
        (h - opt["max_road_height_delta_m"]) / d[2],
    )
    hi = min(
        opt["scale_max"],
        np.min((p[3:] + delta) / d),
        (h + opt["max_road_height_delta_m"]) / d[2],
    )
    return (float(lo), float(hi)) if hi - lo > 0.008 else None


def align(p, plane, d, shape, spec, bounds, flip, opt):
    yaw = p[2] + np.pi * flip
    init = np.r_[p[:2], yaw, np.median(p[3:] / d)]
    limit = np.array([opt["center_limit_m"]] * 2 + [np.radians(opt["axis_limit_deg"])])
    lo = np.r_[init[:3] - limit, bounds[0]]
    hi = np.r_[init[:3] + limit, bounds[1]]

    def fun(x):
        return ev.errors(world(shape, similarity(x, plane)), spec).ravel()

    obj = least_squares(
        fun,
        np.clip(init, lo, hi),
        bounds=(lo, hi),
        max_nfev=opt["max_iter"],
        loss="soft_l1",
        f_scale=opt["loss_scale_m"],
        ftol=2.0e-6,
        xtol=5.0e-7,
    )
    e = abs(obj.fun.reshape(len(spec[0]), -1))
    return obj.x, e.mean(axis=1), bool(obj.success)


def compare_headings(left, right, opts):
    a, b = left[1], right[1]
    select = int(np.median(b - a) < 0)
    best, other = (right, left) if select else (left, right)
    gap = other[1] - best[1]
    resolved = (
        best[2]
        and other[2]
        and np.mean(gap > 0) >= opts["agreement"]
        and np.median(gap) >= opts["heading_separation_m"]
    )
    return best[0], dict(
        best=select,
        converged=best[2],
        other_converged=other[2],
        resolved=bool(resolved),
        support=float(np.mean(gap > 0)),
        advantage_m=float(np.median(gap)),
        mae_m=float(np.mean(best[1])),
    )


def mask_cache(cams, seg, track, rows):
    selected = {}
    for s in rows:
        if s["reasons"]:
            continue
        for j in s["used"] + s["check"]:
            v = track["views"][j]
            selected.setdefault(v["gi"], {})[v["box_id"]] = j
    index = load_json(seg / "index.json")
    output = {}
    for gi, keys in selected.items():
        for k, entry, status in tracks.masks(cams[gi], seg, index, track["options"]):
            if k not in keys:
                continue
            i = keys[k]
            if status != "ok" or not np.array_equal(
                entry["hull"], track["views"][i]["hull"]
            ):
                raise ValueError("mask was altered")
            output[i] = entry
    if len(output) != sum(
        len(s["used"]) + len(s["check"]) for s in rows if not s["reasons"]
    ):
        raise ValueError("duplicated or missing masks")
    return output


def raster(uv, faces, info):
    """Compare union of all projected triangles at label pixel centers."""
    pos = info["pos"]
    xy = uv / info["scale"] - 0.5
    low = np.floor(np.minimum(xy.min(0), pos.min(0))).astype(int) - 1
    high = np.ceil(np.maximum(xy.max(0), pos.max(0))).astype(int) + 2
    if min(high - low) < 1 or max(high - low) > 4096:
        raise ValueError("invalid image window")
    mask = np.zeros((high - low)[::-1], np.uint8)
    # Subpixel fixed-point coordinates, rasterize at 3x to reduce edge bias.
    buf = np.zeros(tuple(3 * np.array(mask.shape)), np.uint8)
    coords = np.rint(((xy - low) * 3 + 1) * 32).astype(np.int32)
    for tri in coords[faces]:
        cv2.fillConvexPoly(buf, tri, 1, shift=5)
    z = pos - low
    mask[z[:, 1], z[:, 0]] = 1
    pred = buf[1::3, 1::3]
    return float((pred & mask).sum() / (pred | mask).sum())


def try_asset(item, asset, shape, spec, views, masks, cams, opt):
    p = np.array(item["p"])
    d = asset["dims"]
    plane = item["plane"]
    limits = scale_interval(p, d, item["height_hint"], opt)
    if not limits:
        return None
    x, heading = compare_headings(
        *[align(p, plane, d, shape, spec, limits, flip, opt) for flip in [0, 1]], opt
    )
    mat = similarity(x, plane)
    contacts = check_pose(asset, plane, mat)
    vertices = world(asset["v"], mat)
    hull = world(shape, mat)
    marks = []
    keys = item["used"] + item["check"]
    for j in keys:
        v = views[j]
        cam = cams[v["gi"]]
        uv, ok = project(vertices, cam)
        iou = raster(uv, asset["f"], masks[j]) if ok.all() else 0.0
        marks.append(dict(view=j, hull=ev.validate(hull, cam, v), iou=iou))
    n = len(item["used"])
    train = float(np.median([r["iou"] for r in marks[:n]]))
    check = np.array([r["iou"] for r in marks[n:]])
    errors = []
    if not heading["converged"]:
        errors.append("unconverged")
    if train < opt["fit_iou"]:
        errors.append("mask_fit")
    if np.median(check) < opt["internal_iou"] or min(check) < opt["min_individual"]:
        errors.append("mask_check")
    dims = x[3] * d
    if (
        np.median([r["hull"] for r in marks[n:]])
        < item["check_iou"] - opt["delta_fit_hull"]
    ):
        errors.append("hull_regression")
    return dict(
        heading=heading,
        base=mat[:3, 3].tolist(),
        matrix=mat.tolist(),
        scale=float(x[3]),
        scale_limits=limits,
        dimensions=dims.tolist(),
        yaw_deg=float(np.degrees(x[2]) % 360),
        fit_iou=train,
        check_iou=float(np.median(check)),
        footprint=ev.area(np.r_[x[:3], dims], plane).tolist(),
        wheel_error_m=contacts,
        marks=marks,
        reasons=errors,
    )


def run(root, table, kit, options, out):
    opt = load_json(options)
    veh = root / "vehicle"
    assets = library.read(kit)
    shapes = {k: a["v"][ConvexHull(a["v"]).vertices] for k, a in assets.items()}
    f = veh / "dims/fits.json"
    t = veh / "tracks.json"
    data = load_json(t)
    fit = load_json(f)
    cams, poses, seg = tracks.table_for(root, table)
    if (
        fit["code"] != digest(Path(ev.__file__))
        or fit["tracks"] != digest(t)
        or data["table"] != digest(table)
        or data["poses"] != poses
        or data["code"] != digest(Path(tracks.__file__))
        or data["binding"]["frame_index"] != digest(seg / "index.json")
        or fit["plan"] != digest(veh / "crops/plan.json")
    ):
        raise ValueError("altered scene or cameras")
    rows = fit["objects"]
    views = data["views"]
    masks = mask_cache(cams, seg, data, rows)
    items = []
    reasons = Counter()
    for item in rows:
        matches = {}
        if not item["reasons"]:
            obs = [ev.observation(views[j], cams[views[j]["gi"]]) for j in item["used"]]
            spec = ev.polar(obs, np.array(item["base"]), opt["hull_directions"])
            for key, a in assets.items():
                q = try_asset(item, a, shapes[key], spec, views, masks, cams, opt)
                if q is not None:
                    matches[key] = q
                    reasons.update(q["reasons"] or ["compatible"])
        items.append(dict(track=item["track"], matches=matches))
        if len(items) % 10 == 0:
            print(len(items), len(rows), dict(reasons))
    n = sum(any(not q["reasons"] for q in r["matches"].values()) for r in items)
    out.mkdir(exist_ok=False, parents=True)
    publish(
        out / "alternatives.json",
        dict(
            code=digest(Path(__file__)),
            fits=digest(f),
            library=digest(kit / "library.json"),
            options=opt,
            summary=dict(possible=n, candidates=dict(reasons)),
            objects=items,
            note="Shape alternatives only. A compatible silhouette does not independently establish a body type.",
        ),
    )
    print(n, len(items), dict(reasons))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "table", "kit", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
