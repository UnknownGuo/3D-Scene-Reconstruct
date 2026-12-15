"""Export relative top-view support for the coarse building inspector.

Public tiles contain local grid runs only. A zero is transparent and the
other base-36 characters encode 1 plus a mask. Never rasterize new surfaces.
"""

import argparse
from pathlib import Path

import numpy as np

from scratch.m3.qa import tower_support as ts
from scratch.m3.rf.solve import publish, load_json
from scratch.m3.train_workspace import digest

LEVELS = ("level1_4", "level2_4")
RULES = (*LEVELS, "within_two", "depth_three", "same_face_three")
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def tile(pos, nx, tests):
    """Keep the local shape, with +Y upwards and +X to the right."""
    if (
        pos.ndim != 1
        or not len(pos)
        or pos.dtype.kind not in "iu"
        or nx <= 0
        or np.any(pos < 0)
        or np.unique(pos).size != len(pos)
        or tests.shape != (len(pos), len(RULES))
        or tests.dtype.kind != "b"
        or np.any(tests[:, 4] & ~tests[:, 3])
    ):
        raise ValueError("bad tile cells")
    y, x = np.divmod(pos.astype(np.int64), nx)
    x -= x.min()
    y = y.max() - y
    a = np.zeros((y.max() + 1, x.max() + 1), np.uint8)
    a[y, x] = 1 + tests.astype(np.uint8) @ np.array([1, 2, 4, 8, 16], np.uint8)
    return ["".join(ALPHABET[v] for v in row) for row in a]


def bind(root, coverage, folder, measured, nearest, owners, support):
    o, q = load_json(owners), load_json(support)
    cl = load_json(folder / "components.json")
    ns = load_json(nearest / "distances.json")
    if (
        o["cloud"] != cl
        or o["code"] != digest(Path(ts.links.__file__))
        or q["code"] != digest(Path(ts.__file__))
        or q["owners"] != digest(owners)
        or q["split"] != "train"
        or q["ray_receipt"]["mode"] != "train"
        or q["layer"] != LEVELS[1]
        or q["cell_m2"] != 0.25
        or q["original"] != o["inputs"]["product"]
        or q["original"] != digest(root / "product/manifest.json")
        or q["private"] != digest(measured / "rays_private.npz")
        or q["cloud"] != o["inputs"]["cloud"]
        or q["cloud"] != digest(folder / "components.json")
        or q["distances"] != digest(nearest / "distances.json")
        or ns["sha256"] != digest(nearest / "distances.npy")
        or cl["sha256"] != digest(folder / "components_private.npz")
        or [cl["layers"][k]["height_m"] for k in LEVELS] != [24, 48]
    ):
        raise ValueError("unbound source")
    meta, g, t, reg, lab, ev = ts.links.ck.zs.verify(root, coverage)
    cat = load_json(root / "bodies/catalog.json")
    if (
        cat["sha256"] != digest(root / "bodies/cores.npz")
        or meta["inputs"]["bodies/catalog.json"] != digest(root / "bodies/catalog.json")
        or len(cat["candidates"]) != len(o["rows"])
        or len(q["rows"]) != len(o["rows"])
        or g["step"] != 0.5
    ):
        raise ValueError("different ownership or sampling")
    with np.load(root / "bodies/cores.npz") as z:
        idx = z["candidate"]
    take = ((reg & 1) > 0) & (t["face"] >= 0) & (idx[t["face"]] > 0)
    pos = np.flatnonzero(take)
    who = idx[t["face"][take]]
    dist = np.load(nearest / "distances.npy")[take]
    with np.load(measured / "rays_private.npz") as z:
        cnt = z["counts"]
        entry = z["measurements"]
        if (
            not np.array_equal(pos, z["flat"])
            or not np.array_equal(who, z["owner"])
            or not (lab[take] == 1).all()
            or ts.group(dist, ev[take], cnt, entry) != q["total"]
        ):
            raise ValueError("different cells or rays")
    with np.load(folder / "components_private.npz") as z:
        clouds = [z[k][take] for k in LEVELS]
    return o, q, g, pos, who, dist, ev[take], cnt, entry, clouds, (reg[take] & 2) > 0


def run(root, coverage, folder, measured, nearest, owners, support, out):
    if out.exists():
        raise FileExistsError(out)
    o, q, g, pos, who, dist, ev, cnt, entry, clouds, core = bind(
        root, coverage, folder, measured, nearest, owners, support
    )
    tiles = []
    for i, row in enumerate(o["rows"], 1):
        keep = who == i
        saved = q["rows"][i - 1]
        if (
            row["core"] != i
            or saved["core"] != i
            or row["top_m2"]["EC"] != core[keep].sum() * 0.25
            or row["top_m2"]["E"] != keep.sum() * 0.25
        ):
            raise ValueError("incorrect group extent")
        masks = []
        for k, shape in zip(LEVELS, clouds, strict=True):
            a = o["layers"][k]["candidates"][i - 1]
            hit = shape[keep] == (a["cluster"] or -1)
            if a["core"] != i or hit.sum() * 0.25 != a["intersection_m2"]:
                raise ValueError("component tally mismatch")
            masks.append(hit)
        for label, sub in [
            ("all", np.ones(keep.sum(), bool)),
            ("overlap", hit),
            ("unmatched", ~hit),
        ]:
            if (
                ts.group(
                    dist[keep][sub], ev[keep][sub], cnt[keep][sub], entry[keep][sub]
                )
                != saved[label]
            ):
                raise ValueError("support tally mismatch")
        tests = np.stack(
            [*masks, dist[keep] <= 2, cnt[keep, 6] >= 3, entry[keep, 2] >= 3], axis=1
        )
        tiles.append(
            dict(
                id=f"C{i:02}",
                map=tile(pos[keep], g["nx"], tests),
                n=int(keep.sum()),
                hits=tests.sum(0).tolist(),
                matches=row["consistent"],
                core=int(core[keep].sum()),
            )
        )
    totals = np.sum([t["hits"] for t in tiles], axis=0).tolist()
    if sum(t["n"] for t in tiles) != len(pos) or totals[2:] != [
        q["total"][k] for k in RULES[2:]
    ]:
        raise ValueError("omitted cells")
    out.mkdir(parents=True)
    public = out / "atlas_towers.json"
    publish(public, dict(tiles=tiles, step_m=g["step"], rules=RULES))
    publish(
        out / "report.json",
        dict(
            code=digest(Path(__file__)),
            tiles_sha256=digest(public),
            product=q["original"],
            owners=digest(owners),
            support=digest(support),
            split=q["split"],
            rules=RULES,
            cells=len(pos),
            hits=totals,
            step_m=g["step"],
            groups=[{k: v for k, v in t.items() if k != "map"} for t in tiles],
            note="Local XY only. Transparent outside original candidate cells. Column overlap and distance to a retained point are separate from per-image range agreement. These train-only development checks do not assign instances or replace validation.",
        ),
    )
    print(len(tiles), len(pos), totals, digest(public))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "coverage",
        "folder",
        "measured",
        "nearest",
        "owners",
        "support",
        "out",
    ):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
