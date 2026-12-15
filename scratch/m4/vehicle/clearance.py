"""Screen stationary templates against observed surfaces without moving any source vertex."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine.terrain_grid import load_survey, xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import library, decisions, fit_library as fit


def sat(tris, low, high):
    """Triangle-box separating axes. Touch counts, degenerate axes cannot separate."""
    low, high = np.array(low), np.array(high)
    if (
        np.any(low >= high)
        or not np.isfinite([low, high]).all()
        or tris.ndim != 3
        or tris.shape[1:] != (3, 3)
        or not np.isfinite(tris).all()
    ):
        raise ValueError("bad clearance test")
    v = tris - (low + high) * 0.5
    half = (high - low) * 0.5
    ok = ((v.min(axis=1) <= half) & (v.max(axis=1) >= -half)).all(axis=1)
    ids = np.flatnonzero(ok)
    if len(ids):
        xyz = v[ids]
        edges = np.roll(xyz, -1, axis=1) - xyz
        normals = np.cross(edges[:, 0], edges[:, 1])[:, None]
        axes = np.concatenate(
            (normals, np.cross(edges[:, :, None, :], np.eye(3)).reshape(-1, 9, 3)),
            axis=1,
        )
        proj = xyz @ axes.transpose(0, 2, 1)
        span = np.abs(axes) @ half
        ok[ids] = (
            (proj.min(1) <= span + 1.0e-10) & (proj.max(1) >= -span - 1.0e-10)
        ).all(1)
    return ok


def nearby(v, f, regions):
    # Triangle bounds, not just centroids: include long edges or large horizontal patches.
    res = [[] for _ in regions]
    for a in range(0, len(f), 150000):
        tri = v[f[a : a + 150000]]
        lower = tri.min(1).T.copy()
        upper = tri.max(1).T.copy()
        for i, (lo, hi) in enumerate(regions):
            hits = (lower[0] <= hi[0]) & (upper[0] >= lo[0])
            for k in [1, 2]:
                hits &= (lower[k] <= hi[k]) & (upper[k] >= lo[k])
            if hits.any():
                res[i].append(np.flatnonzero(hits) + a)
    return [np.concatenate(q) if q else np.empty(0, int) for q in res]


def support(b, g, t):
    ids = t["face"].clip(min=0)
    chosen = t["observed_ground"] & (b.data["label_id"][ids] == 2)
    flat = np.flatnonzero(chosen)
    xy = xy_of(flat, g)
    if len(xy) < 8:
        raise ValueError("no observed pavement")
    return cKDTree(xy), t["top"].ravel()[flat]


def wheel_test(pts, plane, survey, opts):
    tree, z = survey
    k = int(opts["neighbours"])
    if k < 2 or k > len(z):
        raise ValueError("invalid ground support count")
    dist, ids = tree.query(pts[:, :2], k=k)
    # Take residuals against the local sloped plane, not against a constant global height.
    predicted = (
        plane["z_at_origin"] + (tree.data[ids] - plane["origin_xy"]) @ plane["dz_dxy"]
    )
    err = np.median(abs(predicted - z[ids]), axis=1)
    ok = bool(
        (dist[:, 0] <= opts["maximum_wheel_distance_m"]).all()
        and (err <= opts["maximum_road_residual_m"]).all()
    )
    return dict(nearest_m=dist[:, 0].tolist(), median_residual_m=err.tolist(), ok=ok)


def inspect(obj, asset, b, ids, ground, opts):
    mat = np.asarray(obj["matrix"])
    foot = obj["footing"]
    fit.check_pose(asset, foot, mat)
    scalar = obj["scale"]
    d = asset["dims"] * scalar
    rot = mat[:3, :3] / scalar
    if (
        not np.allclose(rot.T @ rot, np.eye(3))
        or not np.allclose(d, obj["dimensions"])
        or scalar <= 0
    ):
        raise ValueError("changed metric placement")
    wheels = wheel_test(fit.world(asset["contacts"], mat), foot, ground, opts)
    half = d / 2
    inset = np.asarray(opts["body_inset_m"])
    pad = np.asarray(opts["outer_margin_m"])
    tri = (b.v[b.f[ids]] - mat[:3, 3]) @ rot - [0, 0, half[2]]
    low = -half + inset
    low[2] = opts["ground_clearance_m"] - half[2]
    inside = ids[sat(tri, low, half - inset)]
    envelope = ids[sat(tri, -half - pad, half + pad)]
    label = b.data["label_id"]
    obs = b.data["evidence_type"] == 1
    source = inside[(label[inside] == 7) & obs[inside]]
    car = envelope[label[envelope] == 7]
    collision = inside[(label[inside] != 7) & obs[inside]]
    uncertain = inside[(label[inside] != 7) & ~obs[inside]]
    reasons = []
    if len(source) < opts["minimum_observed_vehicle_faces"]:
        reasons.append("observed_support")
    if not wheels["ok"]:
        reasons.append("ground_unstable")
    if len(collision):
        reasons.append("locked_observation")
    if len(uncertain):
        reasons.append("unresolved_inside")
    rec = dict(
        track=obj["track"],
        body=obj["body"],
        reasons=reasons,
        wheels=wheels,
        overlap_observed=collision.tolist(),
        other_inside=uncertain.tolist(),
        overlap_labels=dict(Counter(map(str, label[collision].tolist()))),
        source_candidates=np.unique(b.data["vehicle_instance_id"][car]).tolist(),
        direct_observed_faces=len(source),
        vicinity_vehicle_faces=len(car),
        movement_m=[0.0, 0.0, 0.0],
    )
    return rec, car


def plan_overlap(rows, opts):
    """Include asset mirrors in this pass. Prefer the fit views, not the withheld score."""
    keep = []
    for row in sorted(rows, key=lambda r: (-r["fit_iou"], r["track"])):
        if row["reasons"]:
            continue
        for other in keep:
            if abs(other["base"][2] - row["base"][2]) >= max(
                other["height"], row["height"]
            ):
                continue
            area = cv2.intersectConvexConvex(
                np.array(row["outline"], "f"), np.array(other["outline"], "f")
            )[0]
            if area > opts["max_shared_area_m2"]:
                row["reasons"].append("asset_overlap")
                row.update(other=other["track"], area_overlap_m2=float(area))
                break
        if not row["reasons"]:
            keep.append(row)
    return keep


def scene_inputs(root, kit):
    folder = root / "vehicle"
    dec = load_json(folder / "reviewed/decisions.json")
    if (
        dec["library"] != digest(kit / "library.json")
        or dec["code"] != digest(Path(decisions.__file__))
        or any(digest(folder / k) != v for k, v in dec["files"].items())
    ):
        raise ValueError("changed review")
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    data = load_json(folder / "tracks.json")
    if data["binding"] != b.binding or data["terrain"] != digest(
        root / "terrain/survey.json"
    ):
        raise ValueError("different support surface")
    return b, dec, library.read(kit)


def run(root, kit, options, out):
    b, dec, assets = scene_inputs(root, kit)
    opts = load_json(options)
    g, t = load_survey(root / "terrain", b)
    ground = support(b, g, t)
    objects = [row for row in dec["objects"] if not row["reasons"]]
    boxes = []
    for row in objects:
        d = np.asarray(row["dimensions"])
        q = np.array(row["matrix"])
        size = np.abs(q[:3, :3] / row["scale"]) @ (d * 0.5 + opts["outer_margin_m"])
        center = q[:3, 3] + q[:3, 2] / row["scale"] * d[2] * 0.5
        boxes.append((center - size, center + size))
    rows = []
    vicinity = {}
    for row, ids in zip(objects, nearby(b.v, b.f, boxes), strict=True):
        asset = assets[row["body"]]
        audit, car = inspect(row, asset, b, ids, ground, opts)
        xyz = fit.world(asset["v"], np.array(row["matrix"]))
        poly = cv2.convexHull(xyz[:, :2].astype("f"))[:, 0]
        audit.update(
            outline=poly.tolist(),
            fit_iou=row["fit_iou"],
            base=row["base"],
            height=row["dimensions"][2],
        )
        rows.append(audit)
        vicinity[row["track"]] = car
    keep = plan_overlap(rows, opts)
    who = np.zeros(len(b.f), np.int32)
    distance = np.full(len(b.f), np.inf, np.float32)
    # Index only for isolated counterfactual comparisons. No deletion from the bound mesh.
    for r in keep:
        obj = dec["objects"][r["track"] - 1]
        ids = vicinity[r["track"]]
        center = b.v[b.f[ids]].mean(1)
        mat = np.array(obj["matrix"])
        xyz = (center - mat[:3, 3]) @ mat[:3, :3] / obj["scale"]
        delta = np.linalg.norm(xyz[:, :2] / np.array(obj["dimensions"][:2]), axis=1)
        pick = delta < distance[ids]
        who[ids[pick]] = r["track"]
        distance[ids[pick]] = delta[pick]
    for row in keep:
        row["comparison_faces"] = int((who == row["track"]).sum())
        if row["comparison_faces"] < 1:
            raise ValueError("unpaired region")
    if np.any((who > 0) & (b.data["label_id"] != 7)):
        raise ValueError("nonvehicle ownership")
    summary = dict(
        assessed=len(rows),
        eligible=len(keep),
        rejected=len(rows) - len(keep),
        reasons=dict(Counter(q for a in rows for q in a["reasons"])),
        labels=dict(Counter(a["body"] for a in keep)),
        faces=int((who > 0).sum()),
        moved_observed=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "regions.npz", paired=who)
    publish(
        out / "clearance.json",
        dict(
            code=digest(Path(__file__)),
            summary=summary,
            review=digest(root / "vehicle/reviewed/decisions.json"),
            options=opts,
            sha256=digest(out / "regions.npz"),
            rows=rows,
            note="Envelope clearance is a conservative inner-volume screen, not a proof of exact surface disjointness. Regions pair competing representations, not edits to the RF baseline.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "kit", "options", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
