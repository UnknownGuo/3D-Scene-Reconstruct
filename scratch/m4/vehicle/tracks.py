"""Match distinct training detections on the measured surface, with explicit abstentions.

A semantic connected component is provenance, not a car. Each track can cite many
source components and a component can span multiple parked cars. No test images.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree

from scratch.m3.photo_surface import cameras
from scratch.m3.qa.scene_bundle import frame_table, read
from scratch.m3.refine.geometry import scene
from scratch.m3.refine.patch_probe import directions
from scratch.m3.refine.terrain_grid import load_survey, locations, xy_of
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def table_for(root, table):
    from common import load_config

    poses = Path(load_config()["project"]["stage1_sem"]) / "gate3/poses_local.json"
    seg = root / "semantic/verified_seg"
    frames = frame_table(table, root / "semantic")
    with table.open(encoding="utf-8-sig") as stream:
        cams = {v[0]: v for v in cameras(csv.DictReader(stream), load_json(poses)["A"])}
    if len(cams) != len(frames):
        raise ValueError("camera index mismatch")
    return cams, digest(poses), seg


def source(cam, seg, index):
    gi, name, *_, wh = cam
    pre = f"seg_{gi}"
    done, jf, nf = [seg / "A" / (pre + s) for s in [".done.json", ".json", ".npz"]]
    if gi % 5 == 0 or digest(done) != index["receipts"][pre]:
        raise ValueError("changed or held-out frame")
    rec = load_json(done)
    if (
        rec["status"] != "complete"
        or rec["image"] != name
        or rec["global_index"] != gi
        or rec["config_sha256"] != index["config_sha256"]
        or rec["vocab_sha256"] != index["vocab_sha256"]
        or digest(jf) != rec["json_sha256"]
        or digest(nf) != rec["npz_sha256"]
    ):
        raise ValueError("changed label payload")
    meta = load_json(jf)
    with np.load(nf) as z:
        labels = z["label_map"]
        if (
            z["classes"].tolist()[6] != "vehicle"
            or int(z["global_index"].item()) != gi
            or z["image"].item() != name
            or z["source_sha256"].item() != rec["source_sha256"]
            or z["vocab_sha256"].item() != rec["vocab_sha256"]
            or z["config_sha256"].item() != rec["config_sha256"]
        ):
            raise ValueError("label contract mismatch")
    if (
        meta["image"] != name
        or meta["global_index"] != gi
        or meta["source_wh"] != wh.tolist()
        or meta["label_wh"] != list(labels.shape[::-1])
        or not (
            meta["boxes"]
            == len(meta["box_xyxy"])
            == len(meta["box_labels"])
            == len(meta["mask_quality"])
        )
    ):
        raise ValueError("wrong mask dimensions or mapping")
    return meta, labels == 7


def intersection(box, a):
    sizes = np.maximum(
        0, np.minimum(box[2:], a[..., 2:]) - np.maximum(box[:2], a[..., :2])
    )
    return np.prod(sizes, axis=-1)


def isolate(mask, b, other, opt):
    """Retain one complete object component, rejecting drift and conflated neighbors."""
    span = b[2:] - b[:2]
    if (span <= 0).any() or not np.isfinite(b).all():
        raise ValueError("invalid vehicle proposal")
    if (
        len(other)
        and np.max(intersection(b, other)) > np.prod(span) * opt["max_overlap"]
    ):
        return None, "neighbour"
    pad = np.maximum(2, np.ceil(span * opt["component_margin"]))
    x, y = np.maximum(np.floor(b[:2] - pad), 0).astype(int)
    u, v = np.minimum(np.ceil(b[2:] + pad), mask.shape[::-1]).astype(int)
    if min(x, y) < 1 or u >= mask.shape[1] - 1 or v >= mask.shape[0] - 1:
        return None, "border"
    n, c, stats, _ = cv2.connectedComponentsWithStats(
        mask[y:v, x:u].astype(np.uint8), 8
    )
    if n <= 1:
        return None, "empty"
    j = int(np.argmax(stats[1:, 4])) + 1
    comp = c == j
    area = stats[j, 4]
    if area < opt["min_label_pixels"] or area < opt["min_mask_fraction"] * np.prod(
        span
    ):
        return None, "insufficient_mask"
    yy, xx = np.where(comp)
    touch = ((xx == 0) | (yy == 0) | (xx == u - x - 1) | (yy == v - y - 1)).sum()
    if touch > opt["max_edge_contact"] * np.sum(span):
        return None, "connected"
    pos = np.column_stack((xx + x, yy + y))
    rect = np.r_[pos.min(0), pos.max(0) + 1]
    i = intersection(rect, b)
    overlap = i / (np.prod(span) + np.prod(rect[2:] - rect[:2]) - i)
    if overlap < opt["min_mask_box_iou"]:
        return None, "shape_disagrees"
    return pos, "ok"


def masks(cam, seg, index, opt):
    meta, mask = source(cam, seg, index)
    keys = [k for k, v in enumerate(meta["box_labels"]) if v == "vehicle"]
    model = np.asarray(meta["model_wh"])
    mscale = np.array(meta["label_wh"]) / model
    scale = cam[-1] / np.array(mask.shape[::-1])
    boxes = np.asarray(meta["box_xyxy"], float).reshape(-1, 4)[keys]
    for j, (key, b) in enumerate(zip(keys, boxes)):
        q = meta["mask_quality"][key]
        if q["class"] != "vehicle":
            raise ValueError("unpaired mask proposal")
        if (
            q["truncated"]
            or not q["cap_ok"]
            or q["sam_predicted_iou"] < opt["min_sam_iou"]
            or (b[2:] - b[:2]).min() < opt["min_box_short_model_px"]
        ):
            yield key, None, "weak_or_truncated"
            continue
        dims = np.tile(mscale, 2)
        pos, status = isolate(mask, b * dims, np.delete(boxes, j, axis=0) * dims, opt)
        if pos is None:
            yield key, None, status
            continue
        xy = (pos + 0.5) * scale
        hull = cv2.convexHull(xy.astype("f"))[:, 0].astype(float)
        yield (
            key,
            dict(
                pos=pos,
                scale=scale,
                xy=xy,
                hull=hull,
                box=b * np.tile(cam[-1] / model, 2),
                sam=q["sam_predicted_iou"],
                score=q["score"],
            ),
            status,
        )


def trace(cam, key, q, rt, b, t, g, opt):
    uv = q["xy"]
    xy = uv[
        np.linspace(0, len(uv) - 1, min(len(uv), opt["samples_per_mask"])).astype(int)
    ]
    aim = directions(np.vstack((uv.mean(0), xy)), cam)
    if -aim[0, 2] < opt["min_sin_elevation"]:
        return None, "grazing"
    start = cam[2]
    shot = np.column_stack((np.broadcast_to(start, (len(xy), 3)), aim[1:]))
    h = rt.cast_rays(shot.astype(np.float32), nthreads=1)
    ranges = h["t_hit"].numpy()
    ok = np.isfinite(ranges) & (ranges > 0)
    if ok.mean() < opt["min_hits"]:
        return None, "no_surface"
    ids = h["primitive_ids"].numpy()[ok].astype(np.int64)
    hit = b.data["label_id"][ids] == 7
    obs = hit & (b.data["evidence_type"][ids] == 1)
    if (
        hit.sum() / len(xy) < opt["min_vehicle_hits"]
        or obs.sum() / len(xy) < opt["min_observed_hits"]
    ):
        return None, "no_observed_car"
    xyz = start + aim[1:][ok][hit] * ranges[ok][hit, None]
    mid = np.median(xyz, axis=0)
    lo, hi = np.percentile(xyz[:, 2], [25, 75])
    if hi - lo > opt["max_surface_iqr_m"]:
        return None, "split_depth"
    j, i, good = locations(xyz[:, :2], g)
    good &= (t["nearest"][j, i] <= opt["max_terrain_distance_m"]) & np.isfinite(
        t["terrain"][j, i]
    )
    if good.sum() < len(xyz) * 0.5:
        return None, "terrain_absent"
    floor = np.median(t["terrain"][j[good], i[good]])
    high = float(np.percentile(xyz[:, 2], 90))
    if not opt["min_surface_height_m"] <= high - floor <= opt["max_surface_height_m"]:
        return None, "implausible_height"
    z0 = floor + (high - floor) * opt["mid_height_fraction"]
    anchor = start + aim[0] * ((z0 - start[2]) / aim[0, 2])
    if np.linalg.norm(anchor[:2] - mid[:2]) > opt["max_anchor_offset_m"]:
        return None, "unstable_range"
    counts = Counter(map(int, b.data["vehicle_instance_id"][ids[hit]]))
    return dict(
        gi=cam[0],
        box_id=key,
        wh=cam[-1].tolist(),
        unit=aim[0].tolist(),
        uv=uv.mean(0).tolist(),
        hull=q["hull"].tolist(),
        box=q["box"].tolist(),
        pixel_scale=q["scale"].tolist(),
        pixels=len(uv),
        p_sam=q["sam"],
        score=q["score"],
        ray_count=len(xy),
        observed_hits=int(obs.sum()),
        vehicle_hits=int(hit.sum()),
        candidate_hits={str(k): n for k, n in counts.items()},
        faces=np.unique(ids[hit]).tolist(),
        anchor=anchor.tolist(),
        roof_z=high,
        ground_seed=float(floor),
    ), "ok"


def cluster(views, opt):
    """Greedy consensus modes instead of chaining through adjacent parking spaces."""
    if not views:
        return [], []
    pos = np.array([d["anchor"] for d in views])
    pos[:, 2] *= opt["context_depth_scale"]
    radius = opt["group_distance_m"]
    tree = cKDTree(pos)
    pockets = tree.query_ball_point(pos, radius)
    taken = np.zeros(len(pos), bool)
    output = []
    for seed in sorted(range(len(pos)), key=lambda i: -len(pockets[i])):
        if taken[seed]:
            continue
        center = pos[seed]
        for _ in range(3):
            ids = sorted(
                j for j in tree.query_ball_point(center, radius) if not taken[j]
            )
            unique = {}
            for j in sorted(ids, key=lambda j: (np.linalg.norm(pos[j] - center), j)):
                unique.setdefault(views[j]["gi"], j)
            chosen = sorted(unique.values())
            if not chosen:
                break
            center = np.median(pos[chosen], axis=0)
        if len(chosen) < opt["min_cameras"]:
            continue
        rays = np.array([views[j]["unit"] for j in chosen])
        diversity = np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))
        if diversity < opt["min_angle_deg"]:
            continue
        taken[chosen] = True
        output.append(
            dict(
                track=len(output) + 1,
                views=chosen,
                span_deg=float(diversity),
                center=np.median([views[j]["anchor"] for j in chosen], axis=0).tolist(),
            )
        )
    return output, np.flatnonzero(~taken).tolist()


def plane(xyz, center, opt):
    """Robust local z(x,y), only using external ground pixels around the track."""
    a = xyz[:, :2] - center[:2]
    z = xyz[:, 2]
    rad = np.linalg.norm(a, axis=1)
    ok = (rad >= opt["ground_annulus_m"][0]) & (rad <= opt["ground_annulus_m"][1])
    if ok.sum() < opt["min_ground_pixels"]:
        return None, "no_ground_ring"
    ref = ok.copy()
    coeff = np.array([0.0, 0.0, np.median(z[ok])])
    design = np.c_[a, np.ones(len(a))]
    for tol in [0.65, 0.4, 0.25, opt["ground_residual_m"], opt["ground_residual_m"]]:
        keep = ref & (np.abs(z - design @ coeff) <= tol)
        if keep.sum() < max(
            opt["min_ground_pixels"], ref.sum() * opt["min_ground_inliers"]
        ):
            return None, "ground_clutter"
        coeff = np.linalg.lstsq(design[keep], z[keep], rcond=None)[0]
    sectors = np.unique(
        np.floor(np.arctan2(a[keep, 1], a[keep, 0]) * 4 / np.pi).astype(int) % 8
    )
    if (
        len(sectors) < opt["min_ground_sectors"]
        or np.linalg.matrix_rank(design[keep]) < 3
    ):
        return None, "ground_one_side"
    if np.linalg.norm(coeff[:2]) > opt["max_ground_slope"]:
        return None, "slope"
    return dict(
        origin_xy=list(map(float, center[:2])),
        z_at_origin=float(coeff[2]),
        dz_dxy=coeff[:2].tolist(),
        support=int(keep.sum()),
        sectors=len(sectors),
        residual_median_m=float(np.median(abs(z[keep] - design[keep] @ coeff))),
    ), "ground"


def run(root, selection, options, out):
    o = load_json(options)
    cams, poses, seg = table_for(root, selection)
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, t = load_survey(root / "terrain", b)
    index = load_json(seg / "index.json")
    if index["vocab_sha256"] != b.table.digest:
        raise ValueError("wrong vocabulary")
    ground = t["observed_ground"] & (b.data["label_id"][t["face"].clip(min=0)] == 2)
    idx = np.flatnonzero(ground)
    bases = np.c_[xy_of(idx, g), t["top"].ravel()[idx]]
    near = cKDTree(bases[:, :2])
    rt = scene(b.v, b.f)
    views = []
    audit = []
    for n, cam in enumerate(cams.values(), 1):
        for k, q, status in masks(cam, seg, index, o):
            row = None
            if q is not None:
                row, status = trace(cam, k, q, rt, b, t, g, o)
            if row is not None:
                views.append(row)
            audit.append([cam[0], k, status])
        if n % 100 == 0:
            print(n, len(audit), len(views), flush=True)
    tracks, unused = cluster(views, o)
    for obj in tracks:
        loc = np.array(obj["center"])
        obj["ground"], obj["ground_state"] = plane(
            bases[near.query_ball_point(loc[:2], o["ground_annulus_m"][1])], loc, o
        )
        ids = Counter()
        for i in obj["views"]:
            ids.update(views[i]["candidate_hits"])
        obj["candidate_hits"] = dict(ids)
    summary = dict(
        frames=len(cams),
        detections=len(audit),
        gate=dict(Counter(x[-1] for x in audit)),
        views=len(views),
        tracks=len(tracks),
        planes=dict(Counter(r["ground_state"] for r in tracks)),
        unclustered=len(unused),
    )
    out.mkdir(parents=True, exist_ok=False)
    publish(
        out / "tracks.json",
        dict(
            summary=summary,
            split="train",
            code=digest(Path(__file__)),
            options=o,
            table=digest(selection),
            poses=poses,
            binding=b.binding,
            terrain=digest(root / "terrain/survey.json"),
            tracks=tracks,
            audit=audit,
            views=views,
            unclustered=unused,
            note="A track is a candidate. Component 0 denotes unassigned vehicle faces. No identity or motion inference.",
        ),
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "options", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
