"""Resolve elevated 'ground' conflicts without moving surfaces or inventing observations."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from scratch.m3.photo_surface import cameras
from scratch.m3.qa.scene_bundle import frame_table, read
from scratch.m3.refine import appearance, canopy, terrain_grid
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def elevated(p, ground, nearest, spread, inside, opt):
    return (
        inside
        & np.isfinite(ground)
        & (p - ground > opt["min_gap_m"])
        & (nearest <= opt["max_nearest_m"])
        & (spread <= opt["max_spread_m"])
    )


def candidates(b, g, t, a, opt):
    parts = []
    for j in range(0, len(b.f), 200000):
        ids = np.flatnonzero(np.isin(a["label_id"][j : j + 200000], [2, 4, 5])) + j
        p = b.v[b.f[ids]].astype(float).mean(1)
        y, x, ok = terrain_grid.locations(p[:, :2], g)
        flag = elevated(
            p[:, 2], t["terrain"][y, x], t["nearest"][y, x], t["spread"][y, x], ok, opt
        )
        parts.append(ids[flag])
    return np.concatenate(parts)


def local_evidence(b, g, t, a, ids, opt):
    excess, views = canopy.channels(b)
    good = (
        (a["label_id"] == 1)
        & (a["evidence_type"] == 1)
        & (views[:, 1] >= opt["min_building_views"])
    )
    observed = np.flatnonzero(good)
    ref = b.v[b.f[observed]].mean(1)
    tri = b.v[b.f[ids]].astype(float)
    pt = tri.mean(1)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    unit = normal / area[:, None]
    y, x, _ = terrain_grid.locations(pt[:, :2], g)
    roof = b.data["roof_patch"][ids] > 0
    d = (
        cKDTree(ref).query(pt, k=3, workers=2)[0][:, -1]
        if len(ref) >= 3
        else np.full(len(ids), np.inf)
    )
    near_wall = d <= opt["structure_m"]
    near_wood = (
        nd.distance_transform_edt(~a["crown"]) * g["step"] <= opt["tree_radius_m"]
        if a["crown"].any()
        else a["crown"]
    )
    # Calculate relief only in elevated cells, never from a jump to the street.
    top = t["top"]
    height = top - t["terrain"]
    high = (
        np.isfinite(top)
        & (height > opt["min_gap_m"])
        & (height <= opt["max_tree_height_m"])
    )
    high &= np.isin(a["label_id"][t["face"].clip(min=0)], [2, 3, 4, 5])
    win = 2 * int(np.ceil(opt["tree_radius_m"] / g["step"])) + 1
    top_max = nd.maximum_filter(np.where(high, top, -np.inf), win)
    top_min = nd.minimum_filter(np.where(high, top, np.inf), win)
    relief = top_max - top_min
    region = nd.convolve(
        high.astype(np.int32), np.ones((win, win), np.int32), mode="constant"
    )
    rough = (relief[y, x] >= opt["relief_m"]) & (
        region[y, x] >= opt["min_raised_pixels"]
    )
    context = dict(
        roof=roof,
        near_wall=near_wall,
        near_tree=near_wood[y, x],
        rough=rough,
        excess=excess[ids],
        height=pt[:, 2] - t["terrain"][y, x],
        nz=abs(unit[:, 2]),
        area=area / 2,
        wall_votes=views[ids, 1],
        wood_votes=views[ids, 3],
        valid=b.data["valid_view_count"][ids],
    )
    return pt, unit, context


def classify(c, green, opt):
    denom = np.maximum(c["valid"], 1)
    wall = (
        c["near_wall"]
        & ((c["nz"] <= opt["vertical_max_nz"]) | c["roof"])
        & (c["wall_votes"] >= opt["min_building_views"])
        & (c["wall_votes"] / denom >= opt["min_building_fraction"])
        & (c["wood_votes"] == 0)
        & ~green
    )
    seeds = (c["wood_votes"] >= opt["min_vegetation_views"]) & (
        c["wood_votes"] / denom >= opt["min_woody_fraction"]
    )
    tree = (
        green
        & ~c["roof"]
        & (c["height"] <= opt["max_tree_height_m"])
        & (c["wall_votes"] == 0)
        & (c["excess"] >= opt["green_min"])
        & (seeds | (c["rough"] & c["near_tree"]))
    )
    if (wall & tree).any():
        raise ValueError("contradictory corrections")
    # Where road/grass/soil is implausible, abstain unless independently corroborated.
    return np.select([wall, tree], [1, 3], default=0).astype(np.uint8)


def derive(a, t, ids, labels):
    if (
        ids.ndim != 1
        or ids.shape != labels.shape
        or not np.isin(labels, [0, 1, 3]).all()
        or (
            len(ids) > 0
            and (
                ids.min() < 0
                or ids.max() >= len(a["label_id"])
                or np.any(ids[1:] <= ids[:-1])
            )
        )
        or not np.isin(a["label_id"][ids], [2, 4, 5]).all()
        or np.any(a["evidence_type"][ids] == 0)
    ):
        raise ValueError("invalid or protected source")
    lab, ev, wood = [a[k].copy() for k in ["label_id", "evidence_type", "woody_faces"]]
    lab[ids] = labels
    ev[ids] = np.where(labels > 0, 2, 0)
    wood[ids] = labels == 3
    hit = t["face"]
    extra = wood & ~a["woody_faces"]
    top = a["crown"] | ((hit >= 0) & extra[hit.clip(min=0)])
    return dict(label_id=lab, evidence_type=ev, woody_faces=wood, crown=top)


def run(root, selection, options, out):
    from common import load_config

    cfg = load_config()["project"]
    pose_file = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    frame_table(selection, b.folder)
    g, t = terrain_grid.load_survey(root / "terrain", b)
    meta = load_json(root / "appearance/appearance.json")
    if meta["frame_table"] != digest(selection) or meta["poses"] != digest(pose_file):
        raise ValueError("changed training inputs")
    a = appearance.load(root / "appearance", root / "canopy2", root / "terrain", b)
    opt = load_json(options)
    ids = candidates(b, g, t, a, opt)
    print(len(ids), "terrain conflicts", flush=True)
    pt, unit, ctx = local_evidence(b, g, t, a, ids, opt)
    with selection.open() as fp:
        cams = list(cameras(csv.DictReader(fp), load_json(pose_file)["A"]))
    photos, frames = appearance.inspect(
        scene(b.v, b.f),
        pt,
        unit,
        cams,
        Path(cfg["photo_root"]),
        b.folder / "verified_seg",
        meta["options"],
    )
    labels = classify(ctx, photos["supported"], opt)
    arrays = derive(a, t, ids, labels)
    out.mkdir(parents=True, exist_ok=False)
    fname = out / "audit.npz"
    np.savez_compressed(fname, face=ids, proposal=labels, **ctx, **photos, **arrays)
    summary = dict(
        count=len(ids),
        before=np.bincount(a["label_id"][ids], minlength=8).tolist(),
        proposed=np.bincount(labels, minlength=4).tolist(),
        m2=np.bincount(labels, weights=ctx["area"], minlength=4).tolist(),
        supported=int(photos["supported"].sum()),
        crown_m2=float(arrays["crown"].sum() * g["step"] ** 2),
    )
    report = dict(
        version=1,
        code=digest(Path(__file__)),
        options=opt,
        sha256=digest(fname),
        frames=frames,
        summary=summary,
        binding=b.binding,
        appearance=digest(root / "appearance/appearance.json"),
        note="An independent semantic variant only. Do not copy the old confidence or instance ownership to revised faces.",
    )
    publish(out / "audit.json", report)
    print(summary)


def load(root, b, g, t, folder="elevated"):
    info = load_json(root / folder / "audit.json")
    meta = load_json(root / "appearance/appearance.json")
    src = root / folder / "audit.npz"
    if (
        info["binding"] != b.binding
        or info["sha256"] != digest(src)
        or info["appearance"] != digest(root / "appearance/appearance.json")
        or any(v % 5 == 0 for v in info["frames"])
    ):
        raise ValueError("elevation binding mismatch")
    a = appearance.load(root / "appearance", root / "canopy2", root / "terrain", b)
    opt = info["options"]
    with np.load(src) as z:
        ids = candidates(b, g, t, a, opt)
        if not np.array_equal(ids, z["face"]):
            raise ValueError("altered conflicts")
        green = appearance.supported(
            z["views"], z["positive"], z["sectors"], meta["options"]
        )
        proposal = classify(z, green, opt)
        fields = derive(a, t, ids, proposal)
        for k, v in dict(fields, supported=green, proposal=proposal).items():
            if not np.array_equal(v, z[k]):
                raise ValueError("altered proposal " + k)
    fields["changed_faces"] = ids
    return fields


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "selection", "options", "out"]:
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
