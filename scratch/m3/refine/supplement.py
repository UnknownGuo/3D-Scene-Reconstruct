"""Experimental, abstaining additions for top-visible unknown surfaces.

Demand a stable train-photo probe, same-class 3-D neighbours, height
compatibility and an independent image colour test. Do not assign
water, instance IDs or cars. These additions stay separate from RF.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.refine import appearance, visibility, terrain_grid, geometry
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.holdout import load_scene
from scratch.m4.vehicle.tracks import table_for


def strong(x, opts):
    idx = np.arange(len(x["face"]))
    winning = x["score"].argmax(1)
    take = (x["sightlines"] >= opts["min_sightlines"]) & (
        x["score"][idx, winning] >= opts["min_score"]
    )
    take &= x["positive"][idx, winning] >= opts["min_sectors"]
    return np.flatnonzero(take & (winning < 3)), winning


def neighbors(b, variants, points, opt):
    lab, ev = variants["product"]
    refs = np.flatnonzero(
        (lab == variants["raw"][0])
        & (ev == 1)
        & (b.data["class_view_count"] >= opt["min_class_views"])
    )
    if len(refs) < opt["neighbors"]:
        raise ValueError("no independent neighbour support")
    source = np.empty((len(refs), 3))
    for start in range(0, len(refs), 200000):
        part = slice(start, start + 200000)
        source[part] = b.v[b.f[refs[part]]].mean(1)
    d, idx = cKDTree(source).query(points, k=opt["neighbors"], workers=2)
    return lab[refs[idx]], d


def propose(group, neighbours, dist, height, nz, votes, app, opt):
    count = np.zeros((len(group), 8), int)
    for k in range(1, 8):
        radius = (
            opt["maximum_structure_distance"]
            if k == 1
            else opt["maximum_tree_distance"]
            if k == 3
            else opt["maximum_ground_distance"]
        )
        count[:, k] = ((neighbours == k) & (dist <= radius)).sum(1)
    has = app["views"] >= opt["appearance"]["min_views"]
    green = app["supported"]
    grey = has & (app["positive"] <= opt["non_green"] * app["views"])
    veto = (votes[:, 6] > 0) | (votes[:, 7] > 0) | (count[:, 6] > 0) | (count[:, 7] > 0)
    built = (
        (group == 0)
        & grey
        & (nz >= opt["roof_abs_nz"])
        & (height >= opt["roof_min_height_m"])
        & (count[:, 1] >= opt["wall_min"])
        & (count[:, 3] == 0)
        & (votes[:, 3] == 0)
    )
    crown = (
        (group == 2)
        & green
        & (height >= opt["tree_min_height_m"])
        & (height <= opt["tree_max_height_m"])
        & (count[:, 3] >= opt["tree_min"])
        & (count[:, 1] == 0)
        & (votes[:, 1] == 0)
    )
    level = (
        (group == 1)
        & (np.abs(height) <= opt["ground_delta_m"])
        & (nz >= opt["ground_abs_nz"])
    )
    level &= (
        (count[:, 1] == 0)
        & (count[:, 3] == 0)
        & (votes[:, 1] == 0)
        & (votes[:, 3] == 0)
    )
    lab = np.zeros(len(group), "u1")
    lab[built] = 1
    lab[crown] = 3
    for k in [2, 4, 5]:
        match = (count[:, k] >= opt["ground_min"]) & (count.sum(1) == count[:, k])
        lab[match & level & (green if k == 4 else grey)] = k
    lab[veto] = 0
    return lab, count


def run(root, table, options, out):
    from common import load_config

    b, variants = load_scene(root)
    g, t = terrain_grid.load_survey(root / "terrain", b)
    m = load_json(root / "visibility/visibility.json")
    key = root / "visibility/scores.npz"
    if (
        m["code"] != digest(Path(visibility.__file__))
        or m["binding"] != b.binding
        or m["output"] != digest(key)
        or m["product"] != digest(root / "product/manifest.json")
        or m["selection"] != digest(table)
    ):
        raise ValueError("changed evidence")
    opt = load_json(options)
    with np.load(key) as z:
        ids, winning = strong(z, opt)
        ix = z["face"][ids]
        group = winning[ids]
        prior = z["state"][ids]
        if (
            len(set(ix)) != len(ix)
            or np.any(variants["product"][0][ix] != 0)
            or (z["geometry_views"][ids] < 3).any()
        ):
            raise ValueError("not an unlabelled measured triangle")
    xyz = b.v[b.f[ix]].astype(float)
    points = xyz.mean(1)
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    area = np.linalg.norm(n, axis=1) / 2
    n /= 2 * area[:, None]
    y, x, within = terrain_grid.locations(points[:, :2], g)
    height = np.where(within, points[:, 2] - t["terrain"][y, x], np.nan)
    neighbors_lab, distance = neighbors(b, variants, points, opt)
    with np.load(root / "semantic/vote/A_04_mesh_attributes.npz") as z:
        votes = z["all_class_view_count"][ix]
    cams, pose, seg = table_for(root, table)
    if len(ix):
        rt = geometry.scene(b.v, b.f)
        app, seen = appearance.inspect(
            rt,
            points,
            n,
            list(cams.values()),
            Path(load_config()["project"]["photo_root"]),
            seg,
            opt["appearance"],
        )
    else:
        app = {k: np.empty(0, bool) for k in ("views", "positive", "supported")}
        seen = []
    lab, ncount = propose(
        group, neighbors_lab, distance, height, abs(n[:, 2]), votes, app, opt
    )
    changed = lab > 0
    face = t["face"]
    weight = np.bincount(face[face >= 0], minlength=len(b.f))[ix] * g["step"] ** 2
    result = dict(
        proposals=len(ix),
        assigned=int(changed.sum()),
        count=np.bincount(lab, minlength=8).tolist(),
        triangle_m2=np.bincount(lab, weights=area, minlength=8).tolist(),
        sky_m2=np.bincount(lab, weights=weight, minlength=8).tolist(),
        prior_m2=np.bincount(
            prior[changed], weights=weight[changed], minlength=9
        ).tolist(),
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        out / "candidates.npz",
        face=ix,
        label=lab,
        evidence=np.where(changed, 2, 0).astype("u1"),
        prior=prior,
        count=ncount,
        height=height,
        nz=abs(n[:, 2]),
        votes=votes,
        sky_m2=weight,
        **app,
    )
    publish(
        out / "supplement.json",
        dict(
            code=digest(Path(__file__)),
            visibility=digest(root / "visibility/visibility.json"),
            table=digest(table),
            output=digest(out / "candidates.npz"),
            product=m["product"],
            options=opt,
            pose=pose,
            train=seen,
            summary=result,
            note="Only inferred top-surface proposals for independent review. Index 0 includes all refused proposals; it is not accepted area.",
        ),
    )
    print(result)


def checked(root, b, lab):
    meta = load_json(root / "supplement/supplement.json")
    f = root / "supplement/candidates.npz"
    if (
        digest(Path(__file__)) != meta["code"]
        or digest(f) != meta["output"]
        or digest(root / "product/manifest.json") != meta["product"]
        or digest(root / "visibility/visibility.json") != meta["visibility"]
        or load_json(root / "visibility/visibility.json")["binding"] != b.binding
    ):
        raise ValueError("stale proposals")
    with np.load(f) as z:
        idx = z["face"]
        pred = z["label"]
        evidence = z["evidence"]
        if (
            len(idx) != len(set(idx))
            or (idx < 0).any()
            or (idx >= len(b.f)).any()
            or lab[idx].any()
            or not np.isin(pred, [0, 1, 2, 3, 4, 5]).all()
            or not np.array_equal(evidence, (pred > 0) * 2)
        ):
            raise ValueError("unsafe experiment")
        return idx[pred > 0], pred[pred > 0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["root", "table", "options", "out"]:
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
