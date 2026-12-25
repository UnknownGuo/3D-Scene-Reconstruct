"""Re-measure the actual native meshes. No reference model or appraisal samples are inputs."""

from collections import defaultdict

import numpy as np
import shapely as sh
from contact import closed, collide, inspect, summarize
from joints import actual, joinstats, meshall
from scene import cars, clean, data, dump, housing, load, oldmesh, site, terrain, world
from surface import Surface


def run():
    s = site
    inv = data(s)[5]
    meta = load("readback.json")
    calls = load("readlayers.json")
    A = dict(np.load("readback.npz"))

    def pair(k):
        return world(A[k + "_v"], np.asarray(meta[k]["M"])), A[k + "_f"]

    def triangles(k):
        v, f = pair(k)
        return v[f]

    base = dict(np.load("delivered_ground.npz"))
    tri = np.empty_like(base["tri"])
    seen = np.zeros(len(tri), int)
    rise = np.empty_like(base["risers"])
    edges = np.zeros(len(rise), int)
    raw = terrain(s)
    groups0 = defaultdict(dict)
    water = oldmesh(s)["water"]
    wet = np.zeros(len(water), int)
    for k in calls[0]:
        d = meta[k]
        if d["role"] in ("ground", "visible_veg"):
            ix = A[k + "_surface_row"]
            np.add.at(seen, ix, 1)
            tri[ix] = triangles(k)
            assert np.array_equal(A[k + "_cell"], base["cell"][ix])
            assert np.array_equal(A[k + "_permitted"].astype(bool), base["allowed"][ix])
            code = {"observed": 1, "inferred": 2, "placeholder": 4}[d["source"]]
            assert np.all(base["source"][ix] == code)
            if code == 1:
                assert d["cls"] == "terrain"
                original = raw[base["cell"][ix]]
                assert np.all((tri[ix, None] == original).all((2, 3)).any(1))
        elif d["role"] == "riser":
            idx = A[k + "_riser_row"]
            np.add.at(edges, idx, 1)
            rise[idx] = triangles(k)
        elif d["role"] == "water":
            idx = A[k + "_water_row"]
            np.add.at(wet, idx, 1)
            assert np.array_equal(water[idx], triangles(k))
        else:
            groups0[d["parent_id"]][k] = pair(k)
    assert set(groups0) == {k for k, q in inv.items() if q["status"] != "candidate"}
    assert (seen == 1).all() and (edges == 1).all() and (wet == 1).all()
    assert np.array_equal(tri, base["tri"]) and np.array_equal(rise, base["risers"])
    assert set(calls[1]) == set(calls[3]) | set(calls[4])
    assert not set(calls[3]) & set(calls[4])
    assert set(calls[6]).isdisjoint(set(calls[0]) | set(calls[1]))
    assert set(calls[5]).isdisjoint(calls[1])
    for k in calls[1]:
        assert meta[k]["source"] in ("inferred", "observed")
        assert meta[k]["variant"] not in ("join", "display", "candidate")
    S = Surface(s, F={**base, "tri": tri, "risers": rise})
    rings = dict(np.load("buildings.npz"))
    bld = load("buildings.json")
    joints0 = {}
    crossing = {}
    surface = {}
    models = {k: meshall(g) for k, g in groups0.items()}
    for k in housing(s):
        G = groups0[k]
        m = actual(S, s, k, G)
        surface[k] = m
        if "ring_" + k in rings:
            r = joinstats(G, S, rings["ring_" + k])
            for key in ("matched", "perimeter", "incidences", "closed"):
                assert r[key] == bld[k]["seam"][key]
            joints0[k] = r
        if m["pairs"]:
            crossing[k] = m
    allcars = cars(s)
    vh = {}
    bodies = {}
    for k in allcars:
        M = np.array(meta[k]["M"])
        X, F = pair(k)
        t = inv[k]["template"]
        assert np.array_equal(F, closed()[t + "_f"])
        assert np.array_equal(A[k + "_part"], closed()[t + "_part"])
        vh[k] = inspect(S, s, k, M, V=X)
        bodies[k] = models[k]
    tree_pairs = {}
    building_pairs = {}
    cars0 = {}
    walls = {}
    # Broad phase over XY envelopes prevents a quadratic all-object scan.
    ids = sorted(models)
    shapes = sh.STRtree(
        [sh.box(*models[k][:, :, :2].min((0, 1)), *models[k][:, :, :2].max((0, 1))) for k in ids]
    )
    for j, k in enumerate(ids):
        for i in sorted(shapes.query(shapes.geometries[j])):
            if i >= j:
                continue
            h = ids[i]
            types = sorted([inv[k]["cls"], inv[h]["cls"]])
            if types == ["building", "tree"]:
                dest0 = tree_pairs
            elif types == ["building", "building"]:
                dest0 = building_pairs
            elif types == ["vehicle", "vehicle"]:
                dest0 = cars0
            elif types == ["building", "vehicle"]:
                dest0 = walls
            else:
                continue
            n = collide(models[k], models[h])
            if n:
                dest0[h + "/" + k] = n
    stats = summarize(dict(objects=vh, pairs=cars0, walls=walls))
    gaps = {
        k: max(q["all"]["minimum"] for q in v["wheels"])
        for k, v in vh.items()
        if all(q["all"] for q in v["wheels"])
    }
    stats.update(
        gap_count=len(gaps),
        unjudgeable=sorted(set(vh) - set(gaps)),
        over6=[k for k, t in gaps.items() if t > 0.06],
        max_gap=max(gaps.values(), default=None),
    )
    joints_summary = dict(
        houses=len(housing(s)),
        joined=len(joints0),
        full=sum(q["closed"] for q in joints0.values()),
        walls_ground=len(crossing),
        pairs=sum(r["pairs"] for r in crossing.values()),
        direct=sum(r["direct"] for r in crossing.values()),
        matched=sum(q["matched"] for q in joints0.values()),
        to_preview=sum(q["levels"][4] for q in joints0.values()),
        risers=sum(q["risers"] for q in surface.values()),
    )
    split = load("split_decisions.json")["steps"]
    totals = dict(
        primary=len(groups0),
        candidates=len(calls[6]),
        cells=len(np.unique(S.c)),
        water_faces=len(water),
        risers=len(S.wall),
        breaklines=sum(bool(x["accepted"]) for x in split),
        by_source=np.bincount(S.src, minlength=5),
        buildings=joints_summary,
        vehicles=stats,
        buildings_vs_buildings=building_pairs,
        crowns_vs_buildings=tree_pairs,
    )
    dump(
        "native_qa.json",
        dict(
            summary=totals,
            wheels=vh,
            max_gaps=gaps,
            exposed=crossing,
            surface=surface,
            joints=joints0,
        ),
    )
    print("QA", clean(totals))


if __name__ == "__main__":
    run()
