"""Transfer solid topology, tree subparts and template instances in the scene metre frame."""

import re
from collections import Counter

import numpy as np

from coreio import require, sha

from ..welded.exchange import put
from .components import car_parts, closed, tree_parts, vehicle


def _native(row, solids, t, xyz):
    key = row["id"]
    require(key == row["mesh"], "solid mesh identity " + key)
    v, f = solids[key + "v"], solids[key + "f"]
    require(
        f.shape == xyz.shape[:2]
        and f.dtype.kind in "iu"
        and f.min() >= 0
        and f.max() < len(v)
        and v.ndim == 2
        and v.shape[1] == 3,
        "solid topology " + key,
    )
    world = (v.astype("f") + t[:3, 3]).astype("f")
    require(np.array_equal(world[f], xyz), "solid position " + key)
    return world, f


def _write(inputs, row, solids, render, inventory_sha):
    key, kind = row["id"], row["cls"]
    layer = 9 if row["status"] == "review" else {"building": 0, "vehicle": 1, "tree": 2}[kind]
    xyz = render.take(key, layer)
    t = np.eye(4)
    t[:3, 3] = np.float32([*row["center"], row["bottom"]])
    meta = {
        "source_key": key,
        "source_sha256": inventory_sha,
        "method": "Outdoor LoD1",
        "material_confidence": "class equivalent",
        "decision": row["status"],
        "support": len(set(row["frames"])),
    }
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    require((np.linalg.norm(normals, axis=1) > 0).all(), "degenerate readback " + key)

    def emit(oid, kind, v, f, material, groups, meta, prototype=None):
        require(closed(v, f), (oid, "invalid solid"))
        directory = inputs.base if kind == "building" else inputs.objects
        if oid != key:
            meta = dict(meta, parent=key, assembly=key)
        require(
            not (directory / inputs.site / (oid + ".npz")).exists(), "duplicate exchange ID " + oid
        )
        path = put(
            directory,
            inputs.site,
            oid,
            kind,
            v,
            f,
            material,
            "inferred",
            groups,
            meta,
            t,
            prototype,
        )
        return {
            "id": oid,
            "source_key": key,
            "kind": kind,
            "sha256": sha(path),
            "faces": len(f),
            "status": row["status"],
        }

    if kind == "vehicle":
        require(
            row["template"] == row["mesh"] and re.fullmatch("[0-9a-f]{64}", row["asset"]),
            "vehicle asset " + key,
        )
        v, f, t, parts, method = vehicle(row, xyz, render.instance(key), t)
        meta.update(template=row["template"], geometry_source=method, asset_sha256=row["asset"])
        for oid, local, tri, i, part in car_parts(key, v, f, t, parts):
            material = "rubber" if part == "wheel" else "metal"
            prototype = "vehicle_" + row["asset"] + "_P" + str(i)
            extra = dict(
                meta,
                part=part,
                material_basis=part + " " + material + " proxy",
                group_names={str(i + 1): part},
            )
            yield emit(oid, "vehicle", local, tri, material, i + 1, extra, prototype)
        return
    v, f = _native(row, solids, t, xyz)
    if kind == "tree":
        for oid, local, tri, label in tree_parts(row, v, f):
            extra = dict(meta, part=label, material_basis="trunk wood and crown foliage")
            yield emit(oid, label, local, tri, "wood" if label == "trunk" else "canopy", 0, extra)
        return
    groups = np.where(normals[:, 2] > 0, 1, np.where(normals[:, 2] < 0, 3, 2))
    meta.update(
        group_names={"1": "roof", "2": "wall", "3": "base"}, material_basis="coarse concrete proxy"
    )
    yield emit(key, "building", v, f, "concrete", groups, meta)


def write_solids(inputs, rows, coarse, solids, render):
    expected = {r["id"] + suffix for r in rows if r["cls"] != "vehicle" for suffix in ("v", "f")}
    require(expected == set(solids.files), "solids inventory")
    base, objects, candidates = [], [], []
    polygons = Counter()
    for row in rows:
        if row["status"] == "candidate":
            candidates.append(
                {
                    "id": row["id"],
                    "kind": row["cls"],
                    "reason": row.get("review", ""),
                    "support": len(set(row["frames"])),
                }
            )
            if row["cls"] != "vehicle":
                polygons[row["cls"]] += len(solids[row["id"] + "f"])
            continue
        for item in _write(inputs, row, solids, render, coarse["inventory"]):
            (base if row["cls"] == "building" else objects).append(item)
            polygons[row["cls"]] += item["faces"]
    return base, objects, candidates, polygons
