"""Build a single-layer RF scene and controlled, reversible variants.

Every base triangle gets exactly one owner and a source id. Geometry
experiments are allowed to change only their explicitly declared layers.
The original seven labels, measured positions and evidence remain immutable.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as xml
import numpy as np
from scipy.ndimage import distance_transform_edt

from scratch.m3.qa.scene_bundle import read
from scratch.m3.refine import appearance, terrain_grid
from scratch.m3.refine.bind_surface import invalid_faces
from scratch.m3.rf.ground_proxy import build
from scratch.m3.train_workspace import digest


LAYERS = {
    "building": "concrete",
    "facade": "concrete",
    "pavement": "ground",
    "woody": "wood",
    "crown": "wood",
    "low_vegetation": "ground",
    "soil": "dry",
    "water": "water",
    "vehicle": "metal",
    "unknown_low": "ground",
    "unknown_high": "concrete",
    "unknown_near_crown": "concrete",
}
AUX = {"coarse_crown": "wood", "inferred_ground": "ground"}
DEFAULTS = [
    "itu_concrete",
    "itu_medium_dry_ground",
    "itu_wood",
    "itu_medium_dry_ground",
    "itu_very_dry_ground",
    "itu_water",
    "itu_metal",
]


def partition(lab, horizontal, rel, wood, near, opts):
    if (
        lab.ndim != 1
        or np.any((lab < 0) | (lab > 7))
        or any(a.shape != lab.shape for a in (horizontal, rel, wood, near))
        or (wood & (lab != 3)).any()
        or not np.isfinite(horizontal).all()
    ):
        raise ValueError("invalid surface inputs")
    vertical = horizontal < opts["facade_max_abs_nz"]
    high = vertical | ~np.isfinite(rel) | (rel >= opts["unknown_high_m"])
    canopy = near & np.isfinite(rel) & (rel >= opts["crown_min_clear_m"])
    masks = {
        "building": (lab == 1) & ~vertical,
        "facade": (lab == 1) & vertical,
        "pavement": lab == 2,
        "woody": (lab == 3) & ~wood,
        "crown": wood,
        "low_vegetation": lab == 4,
        "soil": lab == 5,
        "water": lab == 6,
        "vehicle": lab == 7,
        "unknown_low": (lab == 0) & ~high & ~canopy,
        "unknown_high": (lab == 0) & high & ~canopy,
        "unknown_near_crown": (lab == 0) & canopy,
    }
    if not np.all(np.sum(list(masks.values()), axis=0, dtype=np.uint8) == 1):
        raise ValueError("overlap or missing triangle")
    return masks


def assignment(b, g, t, a, params):
    cloud = a["crown"]
    near = (
        distance_transform_edt(~cloud) * g["step"] <= params["canopy_neighborhood_m"]
        if cloud.any()
        else cloud
    )
    key = np.full(len(b.f), 255, np.uint8)
    for offset in range(0, len(b.f), 200000):
        sl = slice(offset, offset + 200000)
        tri = b.v[b.f[sl]].astype(float)
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        up = abs(cr[:, 2]) / np.linalg.norm(cr, axis=1)
        p = tri.mean(axis=1)
        y, x, inside = terrain_grid.locations(p[:, :2], g)
        ground = t["terrain"][y, x]
        reliable = inside & np.isfinite(ground)
        floor = np.where(reliable, ground, b.data["local_ground_z"][sl])
        vicinity = reliable & near[y, x] & (p[:, 2] <= t["top"][y, x] + g["step"])
        masks = partition(
            a["label_id"][sl],
            up,
            p[:, 2] - floor,
            a["woody_faces"][sl],
            vicinity,
            params,
        )
        for i, k in enumerate(LAYERS):
            key[sl][masks[k]] = i
    if (key >= len(LAYERS)).any():
        raise ValueError("incomplete cover")
    return key


def compact(v, f):
    used, indices = np.unique(f.reshape(-1), return_inverse=True)
    out = indices.reshape(-1, 3)
    if not np.array_equal(used[out], f):
        raise ValueError("triangle winding changed")
    return v[used], out


def simplified(v, f, opts):
    import open3d as o

    raw = o.geometry.TriangleMesh(
        o.utility.Vector3dVector(v.astype(float)),
        o.utility.Vector3iVector(f.astype(np.int32)),
    )
    target = max(1, int(len(f) * opts["crown_target_fraction"]))
    # Quadric error is not a distance guarantee. Also measure both directions below.
    result = raw.simplify_quadric_decimation(
        target_number_of_triangles=target,
        maximum_error=opts["crown_error_m"] ** 2,
        boundary_weight=2.0,
    )
    result.remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    vv, ff = (
        np.asarray(result.vertices, dtype="f"),
        np.asarray(result.triangles, dtype=np.int64),
    )
    bad = invalid_faces(vv, ff) | invalid_faces(vv.astype(float), ff)
    vv, ff = compact(vv, ff[~bad])
    if not len(ff) or len(ff) >= len(f):
        raise ValueError("simplification failed")
    from scratch.m3.refine.geometry import scene, stats

    qa = {}
    for k, u, i, w, j in [
        ("original_to_proxy", v, f, vv, ff),
        ("proxy_to_original", vv, ff, v, f),
    ]:
        q = u[i[:: max(1, len(i) // 50000)]].mean(axis=1)
        dst = scene(w, j).compute_distance(q.astype("f"), nthreads=3).numpy()
        qa[k] = stats(dst)
    return (
        vv,
        ff,
        dict(
            method="quadric",
            target=target,
            dropped_degenerate=int(bad.sum()),
            sampled_centroid_distance_m=qa,
        ),
    )


def publish(root, name, v, f, ids=None, meta=None):
    import mesh_io
    from building_instances import write_ply

    if not len(f) or invalid_faces(v, f).any():
        raise ValueError("empty or degenerate layer " + name)
    dst = root / "meshes" / (name + ".ply")
    write_ply(dst, v, f)
    check = mesh_io.load_mesh(dst)
    if not np.array_equal(v, check["vertices"]) or not np.array_equal(
        f, check["faces"]
    ):
        raise ValueError("RF mesh changed")
    rec = dict(
        file=str(dst.relative_to(root)),
        sha256=digest(dst),
        faces=len(f),
        vertices=len(v),
        nonmanifold=check["non_manifold_edges"],
        source="master" if ids is not None else "proxy",
        meta=meta or {},
    )
    if ids is not None:
        if len(ids) != len(f) or not np.all(np.diff(ids) > 0):
            raise ValueError("bad source association")
        mapping = dst.with_suffix(".npy")
        np.save(mapping, ids.astype("<i8"))
        rec.update(
            indices=str(mapping.relative_to(root)), indices_sha256=digest(mapping)
        )
    return rec


def variants(base, registry, change):
    if set(change) - {"drop", "replace", "material", "add"}:
        raise ValueError("unknown treatment")
    plan = {key: dict(layer=key, material=mat) for key, mat in base.items()}
    for k in change.get("drop", []):
        if k not in plan:
            raise ValueError("missing drop layer " + k)
        del plan[k]
    for old, new in change.get("replace", {}).items():
        if old not in plan or new not in registry:
            raise ValueError("missing replacement")
        plan[old]["layer"] = new
    for k in change.get("add", []):
        if k in plan or k not in registry or k not in AUX:
            raise ValueError("invalid extra layer " + k)
        plan[k] = dict(layer=k, material=AUX[k])
    for k, mat in change.get("material", {}).items():
        if k not in plan:
            raise ValueError("missing material layer")
        plan[k]["material"] = mat
    if not plan or len({v["layer"] for v in plan.values()}) != len(plan):
        raise ValueError("empty or duplicated layer")
    return plan


def write_xml(path, assets, mat, plan):
    top = xml.Element("scene", version="3.0.0")
    specs = {}
    for name, item in plan.items():
        p = assets[item["layer"]]["file"]
        if not p or Path(p).is_absolute() or ".." in Path(p).parts:
            raise ValueError("expected relative asset")
        shape = xml.SubElement(top, "shape", type="ply", id="sm_" + name)
        xml.SubElement(shape, "string", name="filename", value=p)
        material = item["material"]
        config = mat[material]
        if not np.isfinite(config["thickness_m"]) or config["thickness_m"] <= 0:
            raise ValueError("invalid slab thickness")
        kind = "itu-radio-material" if "itu" in config else "radio-material"
        bsdf = xml.SubElement(shape, "bsdf", type=kind, id="mat-slot_" + name)
        if "itu" in config:
            xml.SubElement(bsdf, "string", name="type", value=config["itu"])
        else:
            for field in ("relative_permittivity", "conductivity"):
                xml.SubElement(bsdf, "float", name=field, value=str(config[field]))
        xml.SubElement(
            bsdf, "float", name="thickness", value=str(config["thickness_m"])
        )
        specs["slot_" + name] = dict(config, key=material)
    xml.indent(top)
    xml.ElementTree(top).write(path, encoding="utf-8", xml_declaration=True)
    return dict(
        path=path.name,
        sha256=digest(path),
        objects=plan,
        materials=specs,
        faces=sum(assets[rec["layer"]]["faces"] for rec in plan.values()),
    )


def run(manifest, folder, terrain, crown, photos, spec, out, patch_root=None):
    opt = json.loads(spec.read_text())
    src = Path(__file__).resolve().parents[3] / "configs/scene_vocab_macro7.json"
    classes = json.loads(src.read_text())["classes"]
    if [c["default_em_material"] for c in classes] != DEFAULTS:
        raise ValueError("changed macro materials")
    b = read(manifest, folder)
    g, t = terrain_grid.load_survey(terrain, b)
    source = None
    if patch_root is None:
        a = appearance.load(photos, crown, terrain, b)
    else:
        from scratch.m3.refine import patch_vote

        for p, k in (
            (manifest, "bound/mesh_manifest.json"),
            (folder, "semantic"),
            (terrain, "terrain"),
            (photos, "appearance"),
            (crown, "canopy2"),
        ):
            if p.resolve() != (patch_root / k).resolve():
                raise ValueError("mixed scene roots")
        source = digest(patch_root / "patch/vote.json")
        a = patch_vote.load(patch_root, b, g, t)
    keys = assignment(b, g, t, a, opt)
    out.mkdir(parents=True, exist_ok=False)
    (out / "meshes").mkdir()
    registry = {}
    masks = {}
    for i, name in enumerate(LAYERS):
        ids = np.flatnonzero(keys == i)
        if not len(ids):
            continue
        v, f = compact(b.v, b.f[ids])
        evidence = np.bincount(a["evidence_type"][ids], minlength=3).tolist()
        registry[name] = publish(out, name, v, f, ids, dict(evidence=evidence))
        if name == "crown":
            vs, fs, stats = simplified(v, f, opt)
            registry["coarse_crown"] = publish(out, "coarse_crown", vs, fs, meta=stats)
        print(name, len(ids), flush=True)
    vg, fg, m, q = build(b, g, t, a["woody_faces"], opt["ground"])
    if len(fg):
        registry["inferred_ground"] = publish(out, "inferred_ground", vg, fg, meta=q)
        masks["understory_cells"] = m
    maskfile = out / "membership.npz"
    np.savez_compressed(maskfile, owner=keys, **masks)
    base = {name: material for name, material in LAYERS.items() if name in registry}
    runs = {}
    for key, change in opt["scenarios"].items():
        if not key.isidentifier():
            raise ValueError("bad case name")
        plan = variants(base, registry, change)
        runs[key] = write_xml(out / f"{key}.xml", registry, opt["materials"], plan)
    if (
        runs["baseline"]["faces"] != len(b.f)
        or opt["scenarios"]["baseline"]
        or any(it["layer"] != k for k, it in runs["baseline"]["objects"].items())
    ):
        raise ValueError("base scene lost faces or gained proxies")
    info = dict(
        schema="M3_RF_1",
        code=digest(Path(__file__)),
        spec=opt,
        config_sha=digest(spec),
        binding=b.binding,
        mesh_digest=b.entry["digest"],
        matrix=b.mat.tolist(),
        frame=b.entry["target_frame"],
        appearance=digest(photos / "appearance.json"),
        patch=source,
        registry=registry,
        scenarios=runs,
        owner_names=list(LAYERS),
        membership_sha=digest(maskfile),
        ground_trial=q,
    )
    (out / "scene.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("base", len(b.f), "layers", len(base), "variants", len(runs), q, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "folder", "terrain", "crown", "photos", "spec", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--patch-root", type=Path)
    run(**vars(parser.parse_args()))
