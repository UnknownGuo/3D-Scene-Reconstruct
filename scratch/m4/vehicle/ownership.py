"""Propose exclusive ownership of tiny unknown islands for a separate visual experiment.

Do not change the source mesh, its macro classes, or the evidence raster.
Require a closed ring of agreed vehicle faces and no conflicting fit-view
mask. A purely topological inference requires more direct neighbours.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from scratch.m3.photo_surface import project
from scratch.m3.refine.geometry import scene
from scratch.m3.refine.terrain_grid import load_survey
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.vehicle import clearance as first
from scratch.m4.vehicle import fit_library as fit
from scratch.m4.vehicle import tracks


def regions(objects, pad):
    boxes = []
    for row in objects:
        d = np.array(row["dimensions"])
        m = np.array(row["matrix"])
        rot = m[:3, :3] / row["scale"]
        size = np.abs(rot) @ (0.5 * d + pad)
        center = m[:3, 3] + rot[:, 2] * d[2] * 0.5
        boxes.append((center - size, center + size))
    return boxes


def islands(faces, local, targets):
    """Components on true shared edges. Even a single open or non-manifold edge vetoes."""

    def edges(i):
        a, b, c = map(int, faces[i])
        return [tuple(sorted(q)) for q in [(a, b), (a, c), (b, c)]]

    incident = defaultdict(list)
    for i in local:
        for e in edges(i):
            incident[e].append(int(i))
    left = set(map(int, targets))
    while left:
        stack = [min(left)]
        comp, border = set(), set()
        manifold = True
        while stack:
            i = stack.pop()
            if i not in left:
                continue
            left.remove(i)
            comp.add(i)
            for e in edges(i):
                owners = set(incident[e])
                if len(owners) != 2 or i not in owners or e[0] == e[1]:
                    manifold = False
                for j in owners:
                    if j in left:
                        stack.append(j)
                    elif j not in comp:
                        border.add(j)
        yield sorted(comp), sorted(border), manifold


def samples(rt, vertices, f, ids, obs):
    """Project subpixel triangle interiors, require first hit of exactly this primitive.
    The fit mask is indexed in the label raster with half-open pixel cells.
    Never infer a contradiction from an occluded or ambiguous sub-sample.
    """
    weights = np.asarray(
        [[1 / 3] * 3, [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]]
    )
    xyz = (weights @ vertices[f[ids]]).reshape(-1, 3)
    want = np.repeat(ids, len(weights))
    report = {int(i): dict(pro=[], contra=[], partial=[], miss=[]) for i in ids}
    centers = {}
    for cam, entry in obs:
        gi, _, c, *_ = cam
        if gi in centers or gi % 5 == 0:
            raise ValueError("duplicate or held-out photo")
        centers[gi] = c
        uv, good = project(xyz, cam)
        rays = np.concatenate([np.broadcast_to(c, xyz.shape), xyz - c], axis=1)
        ans = rt.cast_rays(np.ascontiguousarray(rays, np.float32), nthreads=1)
        visible = good & (ans["primitive_ids"].numpy() == want)
        pix = np.floor(uv / entry["scale"]).astype(int)
        points = entry["pos"]
        lo = points.min(0)
        up = points.max(0) + 1
        inside = np.all((pix >= lo) & (pix < up), axis=1)
        mask = np.zeros(tuple((up - lo)[::-1]), bool)
        mask[tuple((points - lo).T[::-1])] = True
        inside[inside] = mask[tuple((pix[inside] - lo).T[::-1])]
        n = visible.reshape(len(ids), -1).sum(1)
        hits = (inside & visible).reshape(len(ids), -1).sum(1)
        for i, total, agree in zip(ids, n, hits, strict=True):
            k = (
                "miss"
                if total == 0
                else "contra"
                if total != agree
                else "pro"
                if total == len(weights)
                else "partial"
            )
            report[int(i)][k].append(gi)
    for i, data in report.items():
        data["span_deg"] = span(
            [centers[g] for g in data["pro"]], vertices[f[i]].mean(0)
        )
    return report


def span(centers, p):
    if len(centers) < 2:
        return 0.0
    dirs = np.asarray(centers) - p
    norm = np.linalg.norm(dirs, axis=1)
    if (norm <= 0).any() or not np.isfinite(norm).all():
        raise ValueError("invalid centers")
    unit = dirs / norm[:, None]
    return float(np.degrees(np.arccos(np.clip((unit @ unit.T).min(), -1, 1))))


def verdict(items, ring, manifold, area, diam, observed, compatible, notes, opts):
    reasons = []
    if not manifold or not ring or not compatible:
        reasons.append("open_or_mixed_ring")
    if not (0 < area <= opts["max_area_m2"] and 0 < diam <= opts["max_extent_m"]):
        reasons.append("size")
    if any(notes[i]["contra"] for i in items):
        reasons.append("mask_conflict")
    supported = all(
        len(notes[i]["pro"]) >= opts["minimum_fit_views"]
        and notes[i]["span_deg"] >= opts["minimum_fit_span_deg"]
        for i in items
    )
    minimum = opts[
        "observed_ring_with_photos" if supported else "observed_ring_without_photos"
    ]
    if observed < minimum:
        reasons.append("few_direct_neighbours")
    return dict(
        faces=items,
        ring=ring,
        manifold=manifold,
        area_m2=area,
        extent_m=diam,
        observed_neighbours=observed,
        compatible=compatible,
        source="multi_view_and_ring" if supported else "ring_only",
        reasons=reasons,
    )


def inspect(b, prod, candidates, row, local, vehicle, neutral, agree, trace, opts):
    ids = row["other_inside"]
    car = set(map(int, vehicle))
    out = []
    for items, ring, closed in islands(b.f, local, ids):
        xyz = b.v[b.f[items]].astype(float)
        areas = (
            np.linalg.norm(
                np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1
            )
            * 0.5
        )
        extent = np.linalg.norm(np.ptp(xyz.reshape(-1, 3), axis=0))
        seen = int(np.sum((b.data["evidence_type"][ring] == 1) & (prod[ring] == 1)))
        compatible = bool(
            neutral[items].all()
            and agree[ring].all()
            and set(ring) <= car
            and (areas > 0).all()
        )
        note = verdict(
            items,
            ring,
            closed,
            float(areas.sum()),
            float(extent),
            seen,
            compatible,
            trace,
            opts,
        )
        note["counterpart_ids"] = np.unique(candidates[ring]).tolist()
        out.append(note)
    return out


def pair(rows, vicinities, b, dec, opts):
    keep = first.plan_overlap(rows, opts)
    who = np.zeros(len(b.f), np.int32)
    distance = np.full(len(b.f), np.inf, np.float32)
    inferred = np.zeros(len(b.f), bool)
    for r in keep:
        n = r["track"]
        obj = dec["objects"][n - 1]
        ids = vicinities[n]
        center = b.v[b.f[ids]].mean(1)
        mat = np.array(obj["matrix"])
        xyz = (center - mat[:3, 3]) @ mat[:3, :3] / obj["scale"]
        delta = np.linalg.norm(xyz[:, :2] / np.array(obj["dimensions"][:2]), axis=1)
        pick = delta < distance[ids]
        who[ids[pick]] = n
        distance[ids[pick]] = delta[pick]
        for item in r["islands"]:
            ix = item["faces"]
            if item["reasons"] or (who[ix] != 0).any():
                raise ValueError("double ownership or disputed island")
            who[ix] = n
            inferred[ix] = True
    for row in keep:
        n = row["track"]
        if any((who[item["ring"]] != n).any() for item in row["islands"]):
            raise ValueError("foreign ring owner")
        row["paired_faces"] = int((who == n).sum())
        if not row["paired_faces"]:
            raise ValueError("empty counterfactual")
    return keep, who, inferred


def run(root, table, kit, options, out):
    path = root / "vehicle"
    opts = load_json(options)
    b, dec, assets = first.scene_inputs(root, kit)
    clearance = path / "clearance/clearance.json"
    initial = load_json(clearance)
    report = load_json(root / "product/manifest.json")
    tracks_data = load_json(path / "tracks.json")
    shapes = load_json(path / "dims/fits.json")["objects"]
    cams, poses, seg = tracks.table_for(root, table)
    if (
        initial["code"] != digest(Path(first.__file__))
        or initial["review"] != digest(path / "reviewed/decisions.json")
        or initial["sha256"] != digest(path / "clearance/regions.npz")
        or report["binding"] != b.binding
        or report["outputs"]["faces.npz"] != digest(root / "product/faces.npz")
        or tracks_data["table"] != digest(table)
        or tracks_data["poses"] != poses
        or tracks_data["split"] != "train"
    ):
        raise ValueError("input binding failed")
    with np.load(root / "product/faces.npz") as z:
        lab, prod = z["label_id"], z["evidence_type"]
        candidates = z["vehicle_candidate_id"]
    with np.load(root / "semantic/vote/A_04_mesh_attributes.npz") as z:
        neutral = ~z["all_class_view_count"][:, 1:7].any(axis=1)
    neutral &= (lab == 0) & (b.data["label_id"] == 0) & (b.data["source_label_id"] == 0)
    agree = (lab == 7) & (b.data["label_id"] == 7) & (b.data["source_label_id"] == 7)
    opts0 = initial["options"]
    g, t = load_survey(root / "terrain", b)
    ground = first.support(b, g, t)
    objects = [o for o in dec["objects"] if not o["reasons"]]
    local = first.nearby(b.v, b.f, regions(objects, opts0["outer_margin_m"]))
    if len(initial["rows"]) != len(objects):
        raise ValueError("wrong cohort")
    frames = {}
    for obj, row in zip(objects, initial["rows"], strict=True):
        n = obj["track"]
        shape = shapes[n - 1]
        used = shape["used"]
        if (
            shape["track"] != n
            or shape["reasons"]
            or not set(used) <= set(obj["fit"])
            or set(used) & set(obj["check"])
            or len(used) != len(set(used))
        ):
            raise ValueError("unpaired or leaked fit masks")
        if row["other_inside"]:
            frames[n] = dict(used=used, check=[], reasons=[])
    cache = fit.mask_cache(cams, seg, tracks_data, list(frames.values()))
    rt = scene(b.v, b.f)
    rows = []
    vicinity = {}
    for obj, row, ids in zip(objects, initial["rows"], local, strict=True):
        n = obj["track"]
        asset = assets[obj["body"]]
        repeated, car = first.inspect(obj, asset, b, ids, ground, opts0)
        poly = fit.world(asset["v"], np.array(obj["matrix"]))
        hull = cv2.convexHull(poly[:, :2].astype("f"))[:, 0]
        repeated.update(
            outline=hull.tolist(),
            fit_iou=obj["fit_iou"],
            base=obj["base"],
            height=obj["dimensions"][2],
        )
        for k, value in repeated.items():
            old = row[k]
            if k == "reasons":
                old = [x for x in old if x != "asset_overlap"]
            if old != value:
                raise ValueError(f"screen replay drift {n} {k}")
        trace = {}
        if n in frames:
            obs = [
                (cams[tracks_data["views"][j]["gi"]], cache[j])
                for j in frames[n]["used"]
            ]
            trace = samples(rt, b.v, b.f, row["other_inside"], obs)
        inferred = inspect(
            b, prod, candidates, row, ids, car, neutral, agree, trace, opts
        )
        repeated.update(
            initial_reasons=row["reasons"], islands=inferred, fit_samples=trace
        )
        if inferred and not any(item["reasons"] for item in inferred):
            repeated["reasons"].remove("unresolved_inside")
        if not agree[car].all():
            repeated["reasons"].append("counterpart_changed")
        rows.append(repeated)
        vicinity[n] = car
    keep, who, inferred = pair(rows, vicinity, b, dec, opts0)
    if np.any(inferred & ~neutral) or np.any((who > 0) & ~inferred & ~agree):
        raise ValueError("unapproved pairing")
    summary = dict(
        screened=len(rows),
        initial=initial["summary"]["eligible"],
        eligible=len(keep),
        reasons=dict(Counter(r for row in rows for r in row["reasons"])),
        kind=dict(Counter(row["body"] for row in keep)),
        inferred_faces=int(inferred.sum()),
        original_vehicle_faces=int((who > 0).sum() - inferred.sum()),
        passed_islands=dict(
            Counter(a["source"] for row in keep for a in row["islands"])
        ),
        inferred_area_m2=sum(a["area_m2"] for row in keep for a in row["islands"]),
        edited_source_faces=0,
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "regions.npz", paired=who, inferred=inferred)
    publish(
        out / "ownership.json",
        dict(
            code=digest(Path(__file__)),
            binding=b.binding,
            clearance=digest(clearance),
            product=digest(root / "product/manifest.json"),
            review=initial["review"],
            options=opts,
            regions=digest(out / "regions.npz"),
            summary=summary,
            rows=rows,
            note="Fit photos only. These are visual experiment correspondences. Ring ownership is inferred even with masks. Do not relabel unknowns or move observed geometry in the master or RF export.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "table", "kit", "options", "out"]:
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
