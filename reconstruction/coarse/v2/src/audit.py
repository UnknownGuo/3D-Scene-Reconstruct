"""Measure outputs in the original effective domain and retain missing/uncertain cases. No truth substitutions."""

import json
from collections import Counter, defaultdict

import numpy as np
import shapely as sh
from shapely.geometry import shape

from cars import outline
from common import Scene, base, cast, ensure, qtiles, read, save, tile_name
from geo import bird, join


def plans(s):
    g, d = base(s)
    fields = dict(np.load(s.work / "ground.npz"))
    t = {
        k: read(s.work / (k + ".json"))
        for k in ["buildings", "vehicles", "trees", "terrain", "levels"]
    }
    v = t["vehicles"]
    b = t["buildings"]
    r = t["trees"]
    effective = d["e"]
    valid = d["valid"]
    core = d["core"]
    outer = effective & ~core
    tile = s.config["tile_m"]
    masks = {k: bird(s, [k], g)[0] for k in t}
    objects = masks["buildings"] | masks["trees"] | masks["vehicles"] | masks["levels"]
    occ = objects | masks["terrain"]
    ensure(not (masks["buildings"] & ~valid).any(), "unsupported building")
    # Partition original cell centres, with object shape overshoot shown separately from cell inclusion.
    ids = np.concatenate([[a["id"] for a in rr] for rr in t.values()])
    ensure(len(np.unique(ids)) == len(ids), "duplicate IDs")
    r0, c0 = np.indices(g.shape)
    xy = g.xy(r0, c0)
    rc = np.floor(xy / tile).astype("i")
    bins = (rc[:, :, 0] - rc[:, :, 0].min()) * (np.ptp(rc[:, :, 1]) + 1) + (
        rc[:, :, 1] - rc[:, :, 1].min()
    )
    unique = np.unique(bins[effective])
    stats = defaultdict(dict)
    for name, m in [("combined", effective), ("core", core), ("outside", outer)]:
        state = stats[name]
        cell_area = g.s**2
        for label, mask in [
            ("domain", effective),
            ("source", valid),
            ("missing", ~valid),
            ("footprints", objects),
            ("floor", masks["terrain"]),
            ("retained", valid & occ),
            ("ground_inferred", fields["under"]),
            ("unknown", fields["cat"] == 0),
            ("supported_open", valid & ~occ),
            ("overhang", ~valid & objects),
            ("with_objects", occ),
        ]:
            state[label] = float((mask & m).sum() * cell_area)
        state["retained_rate"] = (
            state["retained"] / state["domain"] if state["domain"] else None
        )
        state["ground_only_missing"] = int((m & ~valid & masks["terrain"]).sum())
        state["tiles"] = len(np.unique(bins[m]))
        state["tiles_with_mesh"] = len(np.unique(bins[m & valid]))
        state["tiles_represented"] = len(np.unique(bins[m & occ & valid]))
        for k in ("buildings", "vehicles", "trees", "levels"):
            instances = [
                a
                for a in t[k]
                if name == "combined" or (name == "core") == a["in_core"]
            ]
            state[k] = len(instances)
            state[k + "_flags"] = sum(x["uncertain"] for x in instances)
            if k == "trees":
                state["stems"] = sum(x["stem_count"] for x in instances)
                state["roots_estimated"] = sum(
                    x["stem_count"] - x["grounded"] for x in instances
                )
            if k == "vehicles":
                state["direction"] = sum(x["direction_uncertain"] for x in instances)
                state["support_missing"] = sum(
                    x["contact_count"] < 4 for x in instances
                )
                state["support_off"] = sum(
                    x["contact_count"] == 4 and x["floor_gap"] > 0.15 for x in instances
                )
                state["contact_flags"] = sum(x["touch_uncertain"] for x in instances)
        ensure(
            state["source"] + state["missing"] == state["domain"]
            and state["retained"] + state["supported_open"] == state["source"],
            "inconsistent denominator",
        )
        ensure(state["ground_only_missing"] == 0, "filled empty space")
    tile_log = []
    for z in unique:
        region = (bins == z) & effective
        point = xy[region][0]
        name = tile_name(point, tile)
        tile_log.append(
            dict(
                id=name,
                n=int(region.sum()),
                source=int((region & valid).sum()),
                retained=int((region & valid & occ).sum()),
            )
        )
    save(s.work / "tiles.json", tile_log)
    ensure(sum(x["n"] for x in tile_log) == int(effective.sum()), "missed domain")
    # Independent broad contacts using transformed vehicle bodies. Collisions here are horizontal footprint warnings.
    polys = [shape(x["poly"]) for x in read(s.work / "footprints.json")] + [
        outline(x["xy"], x["yaw"], *x["size"][:2]) for x in v
    ]
    overlaps = []
    if len(polys):
        i, j = sh.STRtree(polys).query(polys, predicate="intersects")
        for a, c in zip(i, j):
            if a >= c:
                continue
            area = polys[a].intersection(polys[c]).area
            if area > 0.025:
                overlaps.append([int(a), int(c), float(area)])
    ctri = sum(x["nf"] for rr in t.values() for x in rr)
    geomblems = {}
    for k in t:
        v0, f0, _, _, _ = join(s, [k])
        u = v0[f0[:, 1]] - v0[f0[:, 0]]
        q = v0[f0[:, 2]] - v0[f0[:, 0]]
        geomblems[k] = int((np.linalg.norm(np.cross(u, q), axis=1) < 1e-9).sum())
    result = dict(
        regions=stats,
        classes={
            i: float((fields["cat"] == i).sum() * g.s**2) for i in (0, 2, 4, 5, 6)
        },
        overlaps=overlaps,
        tiles_missing=[z["id"] for z in tile_log if not z["retained"]],
        objects=len(ids),
        triangles=ctri,
        degenerate=geomblems,
        vehicle_types=dict(Counter(x.get("proxy_kind", x["kind"]) for x in v)),
        caps=sum(x["caps"] for x in b),
        groups=len(t["terrain"]),
        tiles=int(len(unique)),
        outside_domain_objects=float((objects & ~effective).sum() * g.s**2),
        floor_test=read(s.work / "floor_check.json"),
        density=qtiles([x["proxy"] for x in r]),
        high=qtiles([x["high"] for x in r]),
        thickness=qtiles([x["thickness"] for x in r]),
        vehicle_n=sum(x["count"] >= 2 for x in v),
        unanchored={
            k: sum(not bool(g.value(effective, a["xy"], False)) for a in t[k])
            for k in ("trees", "buildings", "vehicles", "levels")
        },
    )
    save(s.work / "summary.json", result)
    stat = np.zeros(g.shape, "u1")
    stat[effective] = 1
    stat[valid] = 2
    stat[valid & occ] = 3
    stat[valid & occ & (fields["cat"] == 0) & ~objects] = 4
    np.savez(s.work / "map.npz", codes=stat, object=objects, ground=masks["terrain"])
    print(json.dumps(result, ensure_ascii=False, default=cast, indent=None))


if __name__ == "__main__":
    plans(Scene())
