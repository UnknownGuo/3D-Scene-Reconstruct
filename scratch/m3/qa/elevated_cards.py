"""Spot-check the elevated semantic variant on val only, including abstentions and missed views."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scratch.m3.photo_surface import cameras
from scratch.m3.qa.scene_bundle import read
from scratch.m3.qa.surface_audit import spot
from scratch.m3.qa.visible_cards import choose, panels, visible
from scratch.m3.refine import elevated, terrain_grid
from scratch.m3.refine.geometry import scene
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def strata(before, after, ids):
    changed = np.zeros(len(before), bool)
    changed[ids] = True
    if (
        not np.array_equal(changed, before != after)
        or not np.isin(after[changed], [0, 1, 3]).all()
        or not np.isin(before[changed], [2, 4, 5]).all()
    ):
        raise ValueError("altered outside scope")
    return {
        "structure": changed & (after == 1),
        "canopy": changed & (after == 3),
        "abstain_hard": changed & (after == 0) & (before == 2),
        "abstain_soft": changed & (after == 0) & (before != 2),
    }


def run(root, selection, spots, out, count, patch=False):
    from common import load_config

    cfg = load_config()["project"]
    poses = Path(cfg["stage1_sem"]) / "gate3/poses_local.json"
    table = selection.with_name("A_val.csv")
    expected = load_json(selection)["tables"]["A_val"]
    if expected["sha256"] != digest(table):
        raise ValueError("altered holdout")
    with table.open() as fp:
        cams = list(cameras(csv.DictReader(fp), load_json(poses)["A"], "val"))
    if len(cams) != expected["rows"]:
        raise ValueError("incomplete holdout")
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    g, t = terrain_grid.load_survey(root / "terrain", b)
    if patch:
        from scratch.m3.refine import patch_vote

        a = patch_vote.load(root, b, g, t)
    else:
        a = elevated.load(root, b, g, t)
    prior = elevated.appearance.load(
        root / "appearance", root / "canopy2", root / "terrain", b
    )
    before, after = prior["label_id"], a["label_id"]
    subsets = strata(before, after, a["changed_faces"])
    res = {"reference": spot(spots, b, prior), "trial": spot(spots, b, a)}
    print("fixed visual sample", [q["all"]["final"]["correct"] for q in res.values()])
    records = []
    boards = photos = {}
    if count > 0 and len(a["changed_faces"]):
        groups, ids = choose(b.v, b.f, subsets, count)
        tri = b.v[b.f[ids]].astype(float)
        x = tri.mean(1)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        views = visible(scene(b.v, b.f), x, n, cams)
        for i, (h, k, c) in enumerate(zip(ids, groups, views)):
            records.append(
                dict(
                    id=i + 1,
                    face=int(h),
                    group=k,
                    before=int(before[h]),
                    after=int(after[h]),
                    xyz=x[i].tolist(),
                    views=c,
                )
            )
    out.mkdir(parents=True, exist_ok=False)
    if records:
        photos, boards = panels(out, cams, Path(cfg["photo_root"]), records, side=120)
    info = dict(
        binding=b.binding,
        source=digest(root / ("patch/vote.json" if patch else "elevated/audit.json")),
        spot=digest(spots / "summary.json"),
        selection=digest(table),
        poses=digest(poses),
        score=res,
        boards=boards,
        images=photos,
        samples=records,
    )
    publish(out / "cards.json", info)
    print(
        "samples",
        len(records),
        "views",
        np.bincount([len(v["views"]) for v in records], minlength=3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "selection", "spots", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--count", type=int, default=25)
    p.add_argument("--patch", action="store_true")
    run(**vars(p.parse_args()))
