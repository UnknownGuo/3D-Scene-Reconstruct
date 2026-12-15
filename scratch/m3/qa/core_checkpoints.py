"""Report preselected roof probes and historical disagreements, strictly after export.

This module never restores a missing cell, fits an offset, relabels a face or
selects evaluation points using the candidate. Inputs are private field records.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from scratch.m3.qa import zone_summary as zs
from scratch.m3.refine.geometry import coords, grid_data
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest


def check_plan(d):
    groups = {}
    if any(
        not np.isfinite(d[k]) or d[k] <= 0 for k in ("near_radius_m", "legacy_radius_m")
    ):
        raise ValueError("bad search radius")
    if not d["legacy"] or not d["probes"]:
        raise ValueError("empty control list")
    keys = set()
    for i, pt in enumerate(d["probes"], 1):
        xyz = pt["xyz"]
        if (
            pt["index"] != i
            or np.shape(xyz) != (3,)
            or not np.isfinite(xyz).all()
            or tuple(xyz) in keys
            or not pt["key"]
            or not pt["role"]
            or groups.setdefault(pt["key"], pt["role"]) != pt["role"]
        ):
            raise ValueError("ambiguous checkpoint")
        keys.add(tuple(xyz))
        if len(set(pt["views"])) != len(pt["views"]) or len(pt["views"]) < 2:
            raise ValueError("insufficient photographs")
        for gi in pt["views"]:
            if (
                not isinstance(gi, int)
                or gi < 0
                or gi % 10 == 0
                or str(gi) not in d["views"]
                or d["views"][str(gi)]["split"] != ("val" if gi % 10 == 5 else "train")
            ):
                raise ValueError("missing, test or wrong photo split")
    if {str(gi) for q in d["probes"] for gi in q["views"]} != set(d["views"]):
        raise ValueError("extra photos")
    legacy = np.asarray(d["legacy"])
    if legacy.shape != (len(d["legacy"]), 3) or not np.isfinite(legacy).all():
        raise ValueError("bad historic centers")


def read_plan(plan, expected, coverage):
    if digest(plan) != expected:
        raise ValueError("changed selection")
    d = load_json(plan)
    check_plan(d)
    if d["source"]["coverage"] != digest(coverage / "coverage_masks.npz"):
        raise ValueError("control coverage changed")
    p = plan.parent
    for name, sha in {**d["images"], "controls.json": d["cards"]}.items():
        if Path(name).name != name or digest(p / name) != sha:
            raise ValueError("photo sheet changed")
    return d


def disk(grid, xy, r):
    x, y = xy
    if not np.isfinite([x, y, r, grid["step"]]).all() or grid["step"] <= 0 or r <= 0:
        raise ValueError("bad inspection disk")

    def axis(x0, x, n):
        return np.nonzero(np.abs((np.arange(n) + 0.5) * grid["step"] + x0 - x) <= r)[0]

    ix = axis(grid["x0"], x, grid["nx"])
    iy = axis(grid["y0"], y, grid["ny"])
    col, row = np.meshgrid(ix, iy)
    dx = grid["x0"] + (col + 0.5) * grid["step"] - x
    dy = grid["y0"] + (row + 0.5) * grid["step"] - y
    ok = np.hypot(dx, dy) <= r
    if not ok.any():
        raise ValueError("empty inspection disk")
    return row[ok], col[ok]


def anchors(grid, z, plan):
    if z.shape != (grid["ny"], grid["nx"]) or np.isinf(z).any():
        raise ValueError("bad top-down grid")
    rows = []
    for x, y, _ in plan["legacy"]:
        cells = disk(grid, (x, y), plan["legacy_radius_m"])
        v = z[cells]
        valid = v[np.isfinite(v)]
        rows.append(
            dict(
                cells=len(v),
                hit=len(valid),
                median_z_m=float(np.median(valid)) if len(valid) else None,
            )
        )
    return rows


def initial(manifest, coverage, plan):
    import building_instances as bi
    from scratch.m3.refine import geometry, terrain_grid

    grid, _ = grid_data(coverage)
    v, f, e, _ = bi.load_mesh_entry(manifest, "A")
    if e.get("file_sha256") and digest(Path(e["path"])) != e["file_sha256"]:
        raise ValueError("changed source mesh")
    scene = geometry.scene(v, f)
    report = dict(faces=len(f), source=e["digest"], steps=[])
    for g in (grid, terrain_grid.subgrid(grid, 4)):
        points = coords(g)
        z = np.full((g["ny"], g["nx"]), np.nan, "f")
        for q in plan["legacy"]:
            cells = disk(g, q[:2], plan["legacy_radius_m"])
            _, z[cells] = geometry.topdown(
                scene, points[cells], float(v[:, 2].max() + 50)
            )
        report["steps"].append(dict(step_m=g["step"], probes=anchors(g, z, plan)))
    return report


def membership(bodies, labels, candidates, instances):
    if (
        instances.shape != labels.shape
        or candidates.shape != labels.shape
        or any(
            a.dtype.kind not in "iu" or a.ndim != 1 or not a.size or a.min() < 0
            for a in (labels, instances, candidates)
        )
    ):
        raise ValueError("invalid instance array")
    refs = {r["core"]: r["building"] or 0 for r in bodies}
    if (
        len(refs) != len(bodies)
        or set(refs) != set(range(1, 1 + len(refs)))
        or sorted(v for v in refs.values() if v)
        != list(range(1, 1 + sum(v != 0 for v in refs.values())))
    ):
        raise ValueError("unbound core IDs")
    lookup = np.array([0] + [refs[i + 1] for i in range(len(refs))], int)
    if (
        candidates.max() > len(refs)
        or not np.all(np.bincount(candidates, minlength=len(lookup))[1:] > 0)
        or np.any((candidates > 0) & (labels != 1))
        or not np.array_equal(lookup[candidates], instances)
    ):
        raise ValueError("unaccounted building assignment")


def positive(v):
    k, n = np.unique(v[v > 0], return_counts=True)
    return {str(int(i)): int(x) for i, x in zip(k, n, strict=True)}


def support(cells, data, z):
    height = data["top"][cells]
    ok = np.isfinite(height)
    dz = height[ok] - np.broadcast_to(z, height.shape)[ok]
    labels = data["label"][cells]
    return dict(
        cells=len(height),
        hit=int(ok.sum()),
        labels=np.bincount(labels, minlength=9).tolist(),
        candidates=positive(data["candidate"][cells]),
        objects=positive(data["object"][cells]),
        median_delta_z_m=float(np.median(dz)) if len(dz) else None,
        median_abs_delta_z_m=float(np.median(np.abs(dz))) if len(dz) else None,
    )


def sample(plan, g, data):
    rows = []
    for p in plan["probes"]:
        x, y, z = p["xyz"]
        i, j = np.floor((np.array([x, y]) - [g["x0"], g["y0"]]) / g["step"]).astype(int)
        if not (0 <= j < g["ny"] and 0 <= i < g["nx"]):
            raise ValueError("checkpoint outside reporting grid")
        cell = (j, i)
        r = int(data["region"][cell])
        height = data["top"][cell]
        near = disk(g, (x, y), plan["near_radius_m"])
        rows.append(
            dict(
                key=p["key"],
                role=p["role"],
                index=p["index"],
                zone="EC" if r & 3 == 3 else "outside" if r & 1 else "out",
                val_photos=sum(i % 10 == 5 for i in p["views"]),
                class_id=int(data["label"][cell]),
                evidence=int(data["evidence"][cell]),
                candidate=int(data["candidate"][cell]),
                object=int(data["object"][cell]),
                delta_z_m=float(height - z) if np.isfinite(height) else None,
                nearby=support(near, data, z),
            )
        )
    return rows


def groups(rows):
    index = defaultdict(list)
    for v in rows:
        index[v["key"]].append(v)
    summary = {}
    reverse = defaultdict(list)
    for k, members in index.items():
        targets = [q for q in members if q["zone"] == "EC"]
        accepted = sorted({q["object"] for q in targets if q["object"]})
        context = sorted({q["object"] for q in members if q["object"]})
        if targets and members[0]["role"] == "residential":
            for oid in context:
                reverse[oid].append(k)
        summary[k] = dict(
            role=members[0]["role"],
            inside=len(targets),
            outside=len(members) - len(targets),
            center_building=sum(q["class_id"] == 1 for q in targets),
            center_missing=sum(q["class_id"] == 8 for q in targets),
            center_unknown=sum(q["class_id"] == 0 for q in targets),
            center_assigned=sum(q["object"] > 0 for q in targets),
            candidates=sorted({q["candidate"] for q in targets if q["candidate"]}),
            objects=accepted,
            objects_with_context=context,
            nearby=sorted({int(j) for q in targets for j in q["nearby"]["objects"]}),
        )
    return summary, {str(i): v for i, v in reverse.items() if len(v) > 1}


def old_areas(history, plan, g, data):
    if digest(history / "audit_grid.json") != plan["source"]["historic"]:
        raise ValueError("historical registration changed")
    meta = load_json(history / "audit_grid.json")
    path = history / "buildings.npz"
    if (
        meta["grid"] != g
        or meta["mask_sha"] != plan["source"]["coverage"]
        or digest(path) != meta["buildings"]["sha256"]
    ):
        raise ValueError("historical audit drift")
    with np.load(path) as arr:
        obj, z = arr["obj"], arr["z"]
    ec = (data["region"] & 3) == 3
    if (
        obj.shape != ec.shape
        or z.shape != obj.shape
        or (obj < 0).any()
        or not np.array_equal(obj > 0, np.isfinite(z))
    ):
        raise ValueError("invalid historical cells")
    overlaps = {}
    for oid in np.unique(obj[ec & (obj > 0)]):
        cell = np.nonzero((obj == oid) & ec)
        overlaps[str(int(oid))] = support(cell, data, z[cell])
    if sum(q["cells"] for q in overlaps.values()) != int((ec & (obj > 0)).sum()):
        raise ValueError("incomplete footprint accounting")
    return overlaps


def evaluate(root, coverage, plan, history):
    d, g, t, reg, lab, ev = zs.verify(root, coverage)
    cat = load_json(root / "bodies/catalog.json")
    if (
        d["inputs"]["bodies/catalog.json"] != digest(root / "bodies/catalog.json")
        or d["binding"] != cat["binding"]
        or d["coverage"] != cat["region"]
        or digest(root / "bodies/cores.npz") != cat["sha256"]
    ):
        raise ValueError("unbound inventory")
    with (
        np.load(root / "product/faces.npz") as attrs,
        np.load(root / "bodies/cores.npz") as c,
    ):
        labels = attrs["label_id"]
        inst = attrs["building_instance_id"]
        cand = c["candidate"]
    membership(cat["candidates"], labels, cand, inst)
    face = t["face"]
    data = dict(
        top=t["top"],
        label=lab,
        evidence=ev,
        region=reg,
        candidate=np.where(face < 0, 0, cand[face]),
        object=np.where(face < 0, 0, inst[face]),
    )
    rows = sample(plan, g, data)
    summary, shared = groups(rows)
    return dict(
        product=digest(root / "product/manifest.json"),
        step_m=g["step"],
        legacy=anchors(g, data["top"], plan),
        probes=rows,
        groups=summary,
        shared=shared,
        historical=old_areas(history, plan, g, data),
        note="ID zero = no assignment; class 8 = missing. Nearby and historic diagnostics never replace the exact cell. A compound is not a guaranteed single object. Incomplete, non-independent selection, not area accuracy or census.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "coverage", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--expected", required=True)
    sub = p.add_mutually_exclusive_group(required=True)
    sub.add_argument("--manifest", type=Path)
    sub.add_argument("--root", type=Path)
    p.add_argument("--history", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    ref = read_plan(a.plan, a.expected, a.coverage)
    if a.manifest:
        report = initial(a.manifest, a.coverage, ref)
    else:
        if not a.history:
            raise ValueError("missing historical cross-check")
        report = evaluate(a.root, a.coverage, ref, a.history)
    publish(a.output, dict(code=digest(Path(__file__)), plan=a.expected, report=report))
    print(a.output.name, digest(a.output), flush=True)
