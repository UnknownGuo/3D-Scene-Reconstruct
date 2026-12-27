"""One streaming pass creates the welded meshes, per-face labels and shared prototypes."""

from collections import Counter
from pathlib import Path
import numpy as np

from coreio import require, sha
from ..lod22.snapshot import Part, Snapshot
from .exchange import MAT, KINDS, EV, read
from .facets import edges, evidence_report, narrow, sections
from .rtmodel import FACETS, derive, digest, stats_of_area, storemesh


def _read_part(part: Part, site):
    path = part.path
    require(part.digest == sha(path), "builder snapshot mismatch: " + path.stem)
    data = read(path, coded=True)
    require(part.digest == sha(path), "changed while reading: " + path.stem)
    kind = data["kind"]
    require(
        data["oid"] == path.stem and site == data["site"] and kind in KINDS,
        "object metadata mismatch",
    )
    require(part.kind is None or kind == part.kind, "object kind mismatch")
    require((kind == "terrain") == (path.stem == "Terrain"), "terrain ID mismatch")
    v = data["v"].astype("<f4")
    v[v == 0] = 0.0  # canonicalize negative zero before the byte-level RT checks
    f = data["f"]
    require(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all(), "bad positions")
    require(
        f.ndim == 2
        and f.shape[1] == 3
        and len(f)
        and f.dtype.kind in "iu"
        and 0 <= f.min()
        and f.max() < len(v),
        "bad faces",
    )
    f = f.astype("<i4", copy=False)
    for field, codes in [("mat", MAT), ("evidence", EV)]:
        a = data[field]
        require(
            a.shape == (len(f),) and a.dtype.kind in "iu" and 0 <= a.min() and a.max() < len(codes),
            "invalid " + field,
        )
    require(data["groups"].shape == (len(f),), "invalid face groups")
    area = stats_of_area(v, f)
    require(area.min() > 0, (site, data["oid"], "zero area", int((area == 0).sum())))
    return data, v, f, area


def _instance(prototypes, library, item, data, vertices, faces, slab):
    """Share only topology- and label-identical instances satisfying the original residual check."""
    key = data["prototype"]
    transform = data["transform"]
    item["transform"] = transform.tolist()
    left, center = transform[:3, :3], transform[:3, 3]
    local = ((data["v"] - center) @ np.linalg.inv(left).T).astype("f4")
    meta = data["meta"]
    if "part_index" in meta and "template" in meta:
        name = meta["template"]
        require(Path(name).name == name, "invalid library name")
        with np.load(library / (name + ".npz"), allow_pickle=False) as template:
            idx = str(meta["part_index"])
            original = template["v" + idx].astype("f4")
            require(
                np.array_equal(template["f" + idx], faces) and original.shape == local.shape,
                "reference topology",
            )
            local = original
    first, topology, labels = prototypes.setdefault(key, (local, item["tri_sha256"], digest(slab)))
    require(
        first.shape == local.shape and topology == item["tri_sha256"] and labels == digest(slab),
        "shared prototype topology/material differs",
    )
    error = float(np.max(np.linalg.norm(first @ left.T + center - vertices, axis=1)))
    require(error < 0.0005, ("prototype", key, error))
    item["instance_residual_m"] = error


def _parts(terrain, primary, v, f, codes, surface):
    if not terrain:
        # A solid has one mesh, including ridges between unlike face labels.
        yield primary, v, f, slice(None)
        return
    for mid in np.unique(codes):
        indices = np.flatnonzero(codes == mid).astype("<i4")
        vv, ff, original = derive(v, f, indices)
        name = "Terrain_" + MAT[mid]
        surface[name + "_index"] = original
        surface[name + "_faces"] = indices
        yield mid, vv, ff, indices


def _write_shape(rt, labels, entity, data, mid, v, f, indices, area, roles):
    oid, kind, material = data["oid"], data["kind"], MAT[mid]
    name = oid + "_" + material if kind == "terrain" else oid
    filename = "meshes/" + name + ".ply"
    stats = storemesh(rt / filename, v, f)
    slab = np.empty(len(f), dtype=FACETS)
    for field, values in [
        ("group", data["groups"]),
        ("evidence", data["evidence"]),
        ("role", roles),
        ("material", data["mat"]),
    ]:
        slab[field] = values[indices]
    offset = labels.tell() // FACETS.itemsize
    slab.tofile(labels)
    entity["children"].append(name)
    item = dict(
        id=name,
        entity=oid,
        kind=kind,
        mesh=filename,
        material=material,
        radio_material="field_" + material,
        shape_id="mesh-" + name,
        evidence=evidence_report(area[indices], data["evidence"][indices]),
        bbox_m=[v.min(0), v.max(0)],
        surface_m2=float(area[indices].sum()),
        face_start=offset,
        face_labels_sha256=digest(slab),
        prototype=data["prototype"],
        assembly=entity["assembly"],
        edge_diffraction=False,
        **stats,
    )
    return item, slab


def write_meshes(snapshot: Snapshot, rt: Path, *, trace=None):
    objects, entities, counts = [], {}, Counter()
    prototypes, surface, bounds = {}, {}, []
    master = None
    library = snapshot.inputs.objects.parent / "library"
    with (rt / "faces.bin").open("xb") as labels:
        for part in snapshot.parts:
            data, v, f, area = _read_part(part, snapshot.inputs.site)
            oid, kind = data["oid"], data["kind"]
            if trace is not None:
                trace[oid] = dict(path=str(part.path), sha256=part.digest, meta=data["meta"])
            material, evidence, roles = data["mat"], data["evidence"], sections(data)
            primary = np.bincount(material, weights=area, minlength=len(MAT)).argmax()
            box = [v.min(0), v.max(0)]
            bounds.append(box)
            entity = dict(
                kind=kind,
                assembly=part.assembly,
                meta=narrow(data["meta"]),
                primary=MAT[primary],
                children=[],
                source_hash=part.digest,
                faces=len(f),
                vertices=len(v),
                bbox_m=box,
            )
            summary = evidence_report(area, evidence)
            entities[oid] = entity
            if kind == "terrain":
                filename = "topology/Terrain.ply"
                master = storemesh(rt / filename, v, f)
                master.update(id=oid, file=filename, evidence=summary, bbox_m=box)
                surface.update(
                    material=material, evidence=evidence, groups=data["groups"], role=roles
                )
            else:
                solid = edges(v.astype("f8"), f)
                require(
                    solid["open_edges"]
                    == solid["non_manifold_edges"]
                    == solid["repeated_direction"]
                    == 0
                    and solid["signed_volume_m3"] > 0,
                    (oid, "bad RT topology", solid),
                )
                entity["solid"] = solid
                counts[kind] += 1

            entity["evidence"] = summary
            for mid, vv, ff, ids in _parts(kind == "terrain", primary, v, f, material, surface):
                item, slab = _write_shape(rt, labels, entity, data, mid, vv, ff, ids, area, roles)
                if data["prototype"]:
                    _instance(prototypes, library, item, data, vv, ff, slab)
                objects.append(item)

    faces = sum(obj["faces"] for obj in objects)
    require(
        master is not None
        and len(objects) == len({obj["id"] for obj in objects})
        and faces * FACETS.itemsize == (rt / "faces.bin").stat().st_size,
        "totals",
    )
    np.savez(rt / "topology/surface.npz", **surface)
    np.savez(rt / "topology/prototypes.npz", **{k: x[0] for k, x in prototypes.items()})
    return dict(
        entities=entities,
        objects=objects,
        terrain=master,
        faces=faces,
        object_count=len(objects),
        entity_count=len(entities),
        solid_counts=dict(counts),
        bbox_m=[np.min(np.asarray(bounds)[:, 0], axis=0), np.max(np.asarray(bounds)[:, 1], axis=0)],
    )
