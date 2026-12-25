"""Continuous roof and wall assembly. Optional decorations and review imagery never enter this module."""

import traceback
from collections import defaultdict

import numpy as np
import shapely as sh
from contact import collide
from gable import plane_z
from joints import (
    actual,
    alter,
    bottom,
    checks,
    divided,
    intmesh,
    joinstats,
    newwall,
    roofnet,
    sheet,
    surface_patch,
    upper,
    upward_faces,
    volume,
    wallmesh,
)
from scene import asf, data, dump, housing, load, mesh, site
from street import assess_road, canopy_candidate, raw_ring, supports
from surface import Surface, area


def original(k):
    v, f = mesh(site, k)
    return asf(v), f


def source_foot(k):
    p = bottom(*original(k))
    if p is not None:
        return sh.orient_polygons(p)


def trim_conflicts(houses):
    # Resolve numerical/sliver overlaps only. Gross contradictions stay in the review ledger.
    result = {k: source_foot(k) for k in houses}
    notes = defaultdict(list)
    valid = [k for k, p in result.items() if p is not None]
    tree = sh.STRtree([result[k] for k in valid])
    for k in valid:
        P = result[k]
        for i in sorted(tree.query(P, predicate="intersects")):
            other = valid[i]
            if other >= k:
                continue
            H = result[other]
            a = P.intersection(H).area
            if a < 1e-10:
                continue
            if a < min(0.026, 0.001 * min(P.area, H.area)):
                Y = sh.orient_polygons(P.difference(H.buffer(0.00016, join_style="mitre")))
                if Y.geom_type == "Polygon" and not Y.interiors and P.area - Y.area <= a + 0.002:
                    notes[k].append(dict(neighbour=other, original=a, trim=P.area - Y.area))
                    P = Y
                    continue
            notes[k].append(dict(neighbour=other, original=a, review=True))
        result[k] = P
    return result, notes


def upper_model(P, k, r, base, v, f):
    if r["admitted"]:
        m = r["model"]
        if "kind" in m:
            U, J = volume(P, lambda x: base, lambda x: float(plane_z(x, m)), m)
            T = upward_faces(U[J].astype(float))
        else:
            T = roofnet(m)
    else:
        T = upward_faces(v[f])
    top = upper(T, P)
    return top, T


def assemble(s, S, k, fp, notes, p, rule, screen):
    v, f = original(k)
    base = v[:, 2].min()
    raw = {k + ".wall": (v, f)}
    record = dict(
        source="inferred",
        base=base,
        profile="upstream",
        trim=notes,
        street={"cells": []},
        status="retained",
    )
    initial = actual(S, s, k, raw)
    record["initial"] = initial
    if fp is None:
        record["reason"] = "compound base without single perimeter"
        return raw, raw, None, record
    raw_fp = source_foot(k)
    if canopy_candidate(k, data(s)[5][k], screen, rule):
        m = rule["model"][rule["chosen"]]
        V, F = volume(fp, lambda x: float(plane_z(x, m) - 0.06), lambda x: float(plane_z(x, m)), m)
        new = {k + ".canopy": (asf(V), F)}
        posts, n = supports(s, k, fp, m, base)
        for i, (x, y) in enumerate(posts):
            P = sh.box(x - 0.0425, y - 0.0425, x + 0.0425, y + 0.0425)
            # A flat inferred foot sits at the highest local triangle contact. Never punch a hole in observed paving.
            I = S.subset(P.bounds)
            patch = [x for i in I for x in intmesh(S.t[i], P)]
            if not patch:
                continue
            contact = max(x[:, 2].max() for x in patch)
            if abs(contact - base) > 0.85:
                continue
            U, J = volume(
                P, lambda t: float(contact + 0.00002), lambda t: float(plane_z(t, m) - 0.06015)
            )
            new[k + ".post%02d" % i] = (asf(U), J)
        record.update(
            status="open canopy hypothesis",
            profile="canopy",
            canopy=dict(
                evidence="registered depth rays at two wall heights; robust roof fit",
                open_m=screen["behind_m"],
                wall_m=screen["support_m"],
                n_side_points=n,
                post_centers=posts,
                unseen_sides="unknown",
                passage="unknown",
                roof=sh.to_geojson(fp),
            ),
        )
        return new, new, None, record
    body = k + ".wall"
    old_fn = lambda ring: newwall(v, f, raw_fp, ring)[:2]
    W, street = assess_road(s, k, fp, S, v[f])
    record.update(street=street)
    altered = W != fp
    newprofile = p["admitted"]
    changed = any("trim" in item for item in notes)
    fn = old_fn
    G = raw
    P = raw_fp
    if altered or newprofile or changed:
        try:
            top, T = upper_model(fp, k, p, base, v, f)
            A = sheet(*top)
            cover = upper(T, W) if altered else top
            fn = lambda ring: wallmesh(W, cover, ring)
            V, F = fn(raw_ring(W, base))
            G = {body: (V, F), k + ".roof": A}
            assert not collide(V[F], A[0][A[1]]), "roof contact"
            P = W
            if newprofile:
                record.update(profile=p["method"])
        except (AssertionError, ValueError, sh.errors.GEOSException):
            record["upper_retry"] = traceback.format_exc()[-480:]
            if altered and newprofile:
                top, T = upper_model(fp, k, p, base, v, f)
                A = sheet(*top)
                fn = lambda ring: wallmesh(fp, top, ring)
                G = {body: fn(raw_ring(fp, base)), k + ".roof": A}
                P = fp
                record.update(profile=p["method"])
            else:
                fn = old_fn
                G = raw
                P = raw_fp
            record["street"].update(action="keep: surface guard", after=street.get("before", []))
    record.update(wall=sh.to_geojson(P), roof=sh.to_geojson(fp if G is not raw else raw_fp))
    prior = actual(S, s, k, G)
    for preserve in [False, True]:
        try:
            cut, _, c = surface_patch(S, s, k, P, base, keep_all=preserve)
            Vr, Fr = divided(fn, cut["ring"], base)
            gg = {**G, body: (Vr, Fr)}
            for h, (u, j) in gg.items():
                if h != body:
                    assert not collide(u[j], Vr[Fr]), "joint reaches roof"
            a = actual(S, s, k, gg, cut)
            assert a["risers"] == 0 and not set(a["road"]) - set(initial["road"]), (
                "new interface conflict"
            )
            assert a["cells"] <= max(initial["cells"], prior["cells"]), "larger surface conflict"
            assert c["exposed_m"] > 1.0 or (a["cells"] < prior["cells"] and c["pairs"] > 20), (
                "no supported improvement"
            )
            record.update(status="joined", joint=c, preserve=preserve)
            return gg, G, cut, record
        except (AssertionError, ValueError, sh.errors.GEOSException):
            record.setdefault("retry", []).append(traceback.format_exc()[-450:])
    return G, G, None, record


def run():
    s = site
    H = sorted(housing(s))
    D = dict(np.load("seated.npz"))
    D["parent_face"] = np.arange(len(D["cell"]), dtype="i")
    freeze = D
    F = load("profiles.json")
    rules = load("roof_trials.json")
    screens = load("lowrise_screen.json")
    geom = {}
    clean_geom = {}
    log = {}
    rings = {}
    plans, notes = trim_conflicts(H)
    for k in H:
        S = Surface(s, F=D)
        G, E, cut, rec = assemble(s, S, k, plans[k], notes[k], F[k], rules[k], screens[k])
        if cut is not None:
            D = alter(D, cut["index"], cut["t"], cut["refs"], 3)
            rings[k] = cut["ring"]
        rec["parts"] = list(G)
        geom.update(G)
        clean_geom.update(E)
        log[k] = rec
        print(k, rec["profile"], rec["status"], rec["street"].get("action"), flush=True)
    S = Surface(s, F=D)
    for k, rec in log.items():
        G = {h: geom[h] for h in rec["parts"]}
        rec["after"] = actual(S, s, k, G)
        if k in rings:
            rec["seam"] = joinstats(G, S, rings[k])
        for v, f in G.values():
            checks(v, f)
    for name in ("source", "allowed", "cell", "original", "side", "method", "material"):
        assert np.array_equal(D[name], freeze[name][D["parent_face"]])
    d = np.bincount(
        freeze["source"], weights=area(freeze["tri"].astype(float)), minlength=5
    ) - np.bincount(S.src, weights=area(S.t), minlength=5)
    assert (
        max(abs(d[:4])) < 0.0003
        and abs(sum(q.get("joint", {}).get("hidden", [0] * 5)[4] for q in log.values()) - d[4])
        < 0.001
    ), d
    dump("buildings.json", log)
    np.savez_compressed(
        "buildings.npz",
        **{
            name + k + t: a
            for name, items in [("view_", geom), ("core_", clean_geom)]
            for k, (v, f) in items.items()
            for t, a in [("_v", asf(v)), ("_f", np.asarray(f, "i"))]
        },
        **{"ring_" + k: q for k, q in rings.items()},
    )
    np.savez_compressed("joined.npz", **D)
    print(
        "JOINTS",
        len(rings),
        "complete",
        sum(r.get("seam", {}).get("closed", False) for r in log.values()),
        "remaining",
        [(k, d["after"]["pairs"]) for k, d in log.items() if d["after"]["pairs"]],
        "area",
        d,
        flush=True,
    )


if __name__ == "__main__":
    run()
