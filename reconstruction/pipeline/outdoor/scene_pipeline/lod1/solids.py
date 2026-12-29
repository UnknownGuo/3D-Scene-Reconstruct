"""Turn LoD1 envelopes into local meshes and bind witnesses to the inventory."""

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from coreio import load, log, require, save, sha
from .assembly import OBJECT_TABLES


def depth_index(scene):
    """Index columns by world cell, without allocating a frame-by-cell dense grid."""
    load(scene.root / "geometry/extent.json")  # Require the upstream extent receipt.
    cells = np.load(scene.work / "index.npy", mmap_mode="r")
    heights = np.load(scene.work / "height.npy", mmap_mode="r")
    offset = np.load(scene.work / "offset.npy")
    require(len(offset) == len(scene.names) + 1, "depth reference order")
    return csr_matrix((heights, cells, offset), shape=(len(scene.names), scene.size)).tocsc()


def bind_witnesses(scene, index, record, polygon, contains_xy):
    """Count near-object depth samples in each camera, using cell centres in metres."""
    x0, y0, x1, y1 = polygon.bounds
    rows, cols = scene.shape
    window = np.mgrid[
        max(0, int(2 * y0)) : min(rows, int(2 * y1) + 1),
        max(0, int(2 * x0)) : min(cols, int(2 * x1) + 1),
    ]
    i, j = window.reshape(2, -1)
    inside = contains_xy(polygon, j * 0.5 + 0.25, i * 0.5 + 0.25)
    support = index[:, i[inside] * cols + j[inside]]
    good = (support.data > record["bottom"] + 1) & (support.data < record["top"] + 2)
    count = np.bincount(support.indices[good], minlength=len(scene.names))
    refs = np.argsort(-count)[:12]
    record["frames"] = [scene.names[k] for k in refs if count[k] >= 3]
    record["support_per_view"] = [int(count[k]) for k in refs if count[k] >= 3]
    if len(record["frames"]) < 2:
        record.update(status="candidate", review="depth witnesses insufficient")
        return False
    return True


def vehicle_asset(record, library, choices):
    template = record["template"]
    asset = library / (template + ".npz")
    require(sha(asset) == choices[template]["sha256"], "wrong asset")
    record.update(mesh=template, asset=sha(asset))
    if len(set(record["frames"])) < 2:
        record.update(status="candidate", review=["single witness"])


def building_mesh(record, center, *, sh, ridge, mesh, trimesh):
    """Preserve base-relative heights and local XY coordinates for the Blender adapter."""
    polygon = sh.from_geojson(record["polygon"])
    profile = record.get("ridge")
    height = record["top"] - record["bottom"]
    if profile:
        body = ridge.prism(polygon, record["bottom"], profile)
    else:
        body = mesh.level_mesh(polygon, height)
    caps = []
    for outline, top in record["extras"]:
        cap = mesh.level_mesh(sh.from_geojson(outline), top - record["top"])
        cap.apply_translation([0, 0, height])
        caps.append(cap)
    if caps:
        body = trimesh.util.concatenate([body, *caps])
    require(
        body.volume > 0
        and body.is_watertight
        and body.is_winding_consistent
        and body.area_faces.min() > 1e-8,
        "bad building " + record["id"],
    )
    vertices = body.vertices.copy()
    vertices[:, :2] -= center
    return vertices, body.faces.copy(), polygon


def tree_mesh(record, center, *, sh, mesh):
    vertices, faces, record["vertex_groups"] = mesh.crown(record)
    phi = np.arange(12) * np.pi / 6
    radii = np.array(record["radii"])[:, None]
    polygon = sh.Polygon(center + np.stack([np.cos(phi), np.sin(phi)], 1) * radii)
    return vertices, faces, polygon


def _write(scene, out, records, meshes, weak, persist):
    require(len({row["id"] for row in records}) == len(records), "duplicate objects")
    for row in records:
        require(set(row["frames"]) <= set(scene.names), "foreign image reference")
    persist(out / "solids.npz", **meshes)
    save(out / "inventory.json", records)

    kinds = ("building", "vehicle", "tree")
    whole = Counter(row["cls"] for row in records)
    visible = Counter(row["cls"] for row in records if row["status"] != "candidate")
    counts = dict(
        whole={kind: whole[kind] for kind in kinds},
        visible={kind: visible[kind] for kind in kinds},
        weak=weak,
        mesh_sha=sha(out / "solids.npz"),
        inventory=sha(out / "inventory.json"),
        height=sha(out / "land.npz"),
    )
    if (out / "materials.npz").is_file():
        from ..water_state import materials_signature

        with np.load(out / "materials.npz", allow_pickle=False) as layers:
            counts["water_inputs"] = materials_signature(layers)
    save(out / "coarse.json", counts)
    log("visible", counts["visible"])


def build_solids(scene, out, *, library, persist, sh, ridge, mesh, trimesh):
    index = depth_index(scene)
    choices = load(library / "library.json")["choices"]
    records, weak, meshes = [], [], {}
    for table in OBJECT_TABLES:
        for record in load(out / (table + ".json")):
            key, kind = record["id"], record["cls"]
            center = np.array(record["center"])
            record["mesh"] = key
            if kind == "vehicle":
                vehicle_asset(record, library, choices)
            else:
                if kind == "building":
                    vertices, faces, polygon = building_mesh(
                        record, center, sh=sh, ridge=ridge, mesh=mesh, trimesh=trimesh
                    )
                else:
                    vertices, faces, polygon = tree_mesh(record, center, sh=sh, mesh=mesh)
                if not bind_witnesses(scene, index, record, polygon, sh.contains_xy):
                    weak.append(key)
                meshes[key + "v"] = np.float32(vertices)
                meshes[key + "f"] = np.int32(faces)
            records.append(record)
    _write(scene, out, records, meshes, weak, persist)
    return records
