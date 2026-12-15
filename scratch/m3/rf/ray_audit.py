"""Tie RF effects to actual baseline faces and a second independent seed schedule."""

import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np

from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine.geometry import scene
from scratch.m3.refine.terrain_grid import load_survey, locations
from scratch.m3.rf.sensitivity import read as read_trials, link_stats
from scratch.m3.rf.solve import load_json, publish, bound_files
from scratch.m3.train_workspace import digest


def repeated(links, runs):
    """Require all paired differences, plus disjoint *pooled* ranges."""
    out = []
    for i, link in enumerate(links):
        left = []
        right = []
        for data in runs:
            a, b = data
            left.extend(a[i])
            right.extend(b[i])
        out.append(link_stats(link, left, right))
    return out


def independent(plans):
    a, b = plans
    for key in (
        "links",
        "flights",
        "support",
        "scene",
        "code",
        "phase",
        "sionna",
        "keep",
    ):
        if a[key] != b[key]:
            raise ValueError("unmatched solver design: " + key)
    if (
        a["phase"] != "M3_development"
        or not set(a["seeds"]).isdisjoint(b["seeds"])
        or min(len(a["seeds"]), len(b["seeds"])) < 2
    ):
        raise ValueError("need distinct development replicates")
    for k in ["samples_per_src", "max_num_paths_per_src"]:
        if b["parameters"][k] < a["parameters"][k]:
            raise ValueError("confirmation reduced sampling")
    opts = [
        {
            k: v
            for k, v in p["parameters"].items()
            if k not in ("samples_per_src", "max_num_paths_per_src")
        }
        for p in plans
    ]
    if opts[0] != opts[1]:
        raise ValueError("physics changed across replicates")


def check_faces(q, source, owner, names):
    import trimesh

    if not q:
        return dict(n=0, max_m=None)
    ids = np.asarray([x["face"] for x in q])
    if (
        not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
        or ids.max() >= len(owner)
    ):
        raise ValueError("bad hit index")
    if any(names[owner[i]] != hit["layer"] for i, hit in zip(ids, q)):
        raise ValueError("changed hit ownership")
    pts = np.array([x["xyz_m"] for x in q], float)
    near = trimesh.triangles.closest_point(source.v[source.f[ids]].astype(float), pts)
    errors = np.linalg.norm(near - pts, axis=1)
    if not np.isfinite(errors).all() or np.max(errors) > 0.001:
        raise ValueError("path interaction is off its source face")
    return dict(n=len(q), max_m=float(errors.max()))


def extract_paths(data):
    return [
        hit
        for runs in data.values()
        for results in runs
        for row in results
        for path in row["paths"]
        for hit in path["hits"]
        if hit["face"] is not None
    ]


def crossings(source, links, owner, names, g, t):
    world = scene(source.v, source.f)
    tx, rx = [np.array([a[k] for a in links]) for k in ("tx", "rx")]
    delta = tx - rx
    length = np.linalg.norm(delta, axis=1)
    hits = {
        k: q.numpy()
        for k, q in world.list_intersections(
            np.c_[rx, delta].astype("f"), nthreads=2
        ).items()
    }
    out = [[] for _ in links]
    for d, j, idx in zip(hits["t_hit"], hits["primitive_ids"], hits["ray_ids"]):
        if not (0 < d < 1):
            continue
        p = rx[idx] + d * delta[idx]
        y, x, ok = locations(p[None, :2], g)
        z = t["terrain"][y, x][0]
        b = int(source.data["building_instance_id"][j])
        out[idx].append(
            dict(
                distance_m=float(d * length[idx]),
                xyz_m=p.tolist(),
                face=int(j),
                elevated_m=float(p[2] - z) if ok[0] and np.isfinite(z) else None,
                layer=names[owner[j]],
                building=b or None,
                review_evidence=int(source.data["evidence_type"][j]),
                valid_views=int(source.data["valid_view_count"][j]),
            )
        )
    for row in out:
        row.sort(key=lambda h: h["distance_m"])
    return out


def object_fractions(row, ids):
    """Top-K share touching each building. Count a path once per building."""
    out = Counter()
    for p in row["paths"]:
        objects = {int(ids[h["face"]]) for h in p["hits"] if h["face"] is not None}
        for key in objects - {0}:
            out[key] += p["gain"] / row["gain"]
    if any(x > 1 + 1e-6 for x in out.values()):
        raise ValueError("invalid path attribution")
    return out


def rank(links, records, data, ids):
    registry = defaultdict(
        lambda: dict(
            crossed=0,
            supported_crossed=0,
            supported_glass=0,
            majority_every_seed=0,
            majority_supported=0,
            keys=[],
        )
    )
    for i, (link, details) in enumerate(zip(links, records)):
        fractions = [
            object_fractions(row, ids) for trial in data for row in trial["baseline"][i]
        ]
        direct = {h["building"] for h in details["crossings"] if h["building"]}
        facades = {
            h["building"]
            for h in details["crossings"]
            if h["building"] and h["layer"] == "facade"
        }
        ids_here = direct.union(*[set(x) for x in fractions])
        full = link["support"] == 401
        for key in sorted(ids_here):
            obj = registry[key]
            share = [d[key] for d in fractions]
            dominant = min(share) > 0.5
            robust = key in facades and "glass" in details["robust"]
            obj["crossed"] += int(key in direct)
            obj["supported_crossed"] += int(full and key in direct)
            obj["supported_glass"] += int(full and robust)
            obj["majority_every_seed"] += int(dominant)
            obj["majority_supported"] += int(dominant and full)
            obj["keys"].append(
                dict(
                    band=link["band"],
                    second=link["second"],
                    complete=full,
                    glass_sensitive_crossing=robust,
                    share_min=min(share),
                    share_max=max(share),
                )
            )
    return sorted(
        (dict(building=k, **v) for k, v in registry.items()),
        key=lambda t: (
            -t["supported_glass"],
            -t["majority_supported"],
            -t["supported_crossed"],
            t["building"],
        ),
    )


def run(root, primary, confirm, out, variant="rf1"):
    if variant not in {"rf1", "rf2"}:
        raise ValueError("unrecognized RF variant")
    pairs = [read_trials(p) for p in [primary, confirm]]
    plans, data = zip(*pairs)
    independent(plans)
    rf = root / variant
    meta = load_json(rf / "scene.json")
    m = rf / "membership.npz"
    if (
        plans[0]["scene"] != digest(rf / "scene.json")
        or digest(m) != meta["membership_sha"]
        or any(p["files"] != bound_files(rf, meta, p["cases"]) for p in plans)
    ):
        raise ValueError("unbound scene")
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    if meta["binding"] != b.binding:
        raise ValueError("wrong surface")
    with np.load(m) as z:
        owner = z["owner"]
    names = meta["owner_names"]
    if owner.shape != (len(b.f),) or owner.min() < 0 or owner.max() >= len(names):
        raise ValueError("bad registry")
    g, t = load_survey(root / "terrain", b)
    checks = [check_faces(extract_paths(d), b, owner, names) for d in data]
    links = plans[0]["links"]
    direct = crossings(b, links, owner, names, g, t)
    common = sorted(set(data[0]) & set(data[1]) - {"baseline"})
    pooled = {
        case: repeated(links, [(d["baseline"], d[case]) for d in data])
        for case in common
    }
    details = []
    inconsistent = []
    for i, (link, row) in enumerate(zip(links, direct)):
        if any(v["los"] == bool(row) for d in data for v in d["baseline"][i]):
            inconsistent.append([link["band"], link["second"]])
        robust = {
            k: val[i]["pl_db"]["paired_median"]
            for k, val in pooled.items()
            if val[i]["robust_3db"]
        }
        details.append(dict(link, crossings=row, robust=robust))
    ranked = rank(links, details, data, b.data["building_instance_id"])
    summary = dict(
        links=len(links),
        complete=sum(z["support"] == 401 for z in links),
        mismatches=inconsistent,
        los=sum(not x for x in direct),
        complete_robust={
            k: sum(a["support"] == 401 and a["robust_3db"] for a in x)
            for k, x in pooled.items()
        },
    )
    result = dict(
        summary=summary,
        links=details,
        buildings=ranked,
        cases=pooled,
        check=checks,
        inputs=[digest(p / "complete.json") for p in [primary, confirm]],
        scene=plans[0]["scene"],
        note="Global interventions, not a leave-one-building-out test. Partial footprints retained. "
        "Top-K truncated power fractions are lower bounds. A path can touch several buildings.",
    )
    if out.exists() and load_json(out) != result:
        raise ValueError("would overwrite audit")
    publish(out, result)
    print(summary, checks)
    print([{k: v for k, v in b.items() if k != "keys"} for b in ranked[:3]])
    if inconsistent:
        raise ValueError("geometric LoS mismatch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "primary", "confirm", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--variant", choices=["rf1", "rf2"], default="rf1")
    run(**vars(ap.parse_args()))
