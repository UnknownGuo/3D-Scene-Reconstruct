"""Assemble a read-back-verified local metric semantic grid and matching single-layer RF scene."""

import argparse
import hashlib
from pathlib import Path
import numpy as np

from scratch.m3.qa.scene_bundle import read
from scratch.m3.qa.surface_audit import footprint, group, region_codes, surface, spot
from scratch.m3.refine import appearance, patch_vote, terrain_grid
from scratch.m3.refine.geometry import grid_data
from scratch.m3.rf import layers
from scratch.m3.rf.solve import bound_files, load_json, publish
from scratch.m3.train_workspace import digest


def provenance(data, prior, now):
    original = data["source_label_id"]
    lab, ev = now["label_id"], now["evidence_type"]
    reason = np.zeros(len(original), np.uint8)
    reason[data["roof_inferred"]] = 1
    reason[data["roof_abstained"]] = 2
    change = prior["label_id"] != data["label_id"]
    if (
        np.any(reason[change] != 0)
        or np.any(prior["label_id"][change] != 3)
        or np.any(prior["evidence_type"][change] != 2)
    ):
        raise ValueError("unexpected canopy edit")
    reason[change] = 3
    ids = now["changed_faces"]
    if (
        np.any(reason[ids])
        or not np.isin(original[ids], [2, 4, 5]).all()
        or not np.isin(lab[ids], [0, 1, 3]).all()
    ):
        raise ValueError("invalid conflict")
    reason[ids] = np.select([lab[ids] == 3, lab[ids] == 1], [4, 5], default=6)
    if (
        not np.array_equal(lab != original, reason != 0)
        or np.any((ev == 1) & (reason > 0))
        or np.any((ev == 0) != (lab == 0))
        or np.any((reason == 0) & (ev != data["source_evidence_type"]))
        or np.any((data["building_instance_id"] > 0) & (lab != 1))
        or np.any((data["vehicle_instance_id"] > 0) & (lab != 7))
    ):
        raise ValueError("untracked change or altered object")
    return reason


def check_layer_source(root, b, g, t, a):
    meta = load_json(root / "scene.json")
    p = root / "membership.npz"
    if (
        meta["binding"] != b.binding
        or meta["membership_sha"] != digest(p)
        or meta["owner_names"] != list(layers.LAYERS)
        or meta["matrix"] != b.mat.tolist()
    ):
        raise ValueError("unbound RF layers")
    with np.load(p) as z:
        key = z["owner"]
    if not np.array_equal(key, layers.assignment(b, g, t, a, meta["spec"])):
        raise ValueError("material layer mismatch")
    bound_files(root, meta, list(meta["scenarios"]))
    import mesh_io

    owners = meta["scenarios"]["baseline"]["objects"]
    total = 0
    for i, k in enumerate(meta["owner_names"]):
        ids = np.flatnonzero(key == i)
        if not len(ids):
            if k in owners:
                raise ValueError("unexpected empty layer")
            continue
        item = meta["registry"][k]
        if (
            owners[k]["layer"] != k
            or item["faces"] != len(ids)
            or not np.array_equal(np.load(root / item["indices"]), ids)
        ):
            raise ValueError("owner order drift")
        mesh = mesh_io.load_mesh(root / item["file"])
        for j in range(0, len(ids), 200000):
            sl = slice(j, j + 200000)
            if not np.array_equal(
                mesh["vertices"][mesh["faces"][sl]], b.v[b.f[ids[sl]]]
            ):
                raise ValueError("RT world changed triangle geometry")
        total += len(ids)
    if total != len(b.f) or meta["scenarios"]["baseline"]["faces"] != total:
        raise ValueError("incomplete RT baseline")
    return key, meta


def ply(path, b, colors):
    import mesh_io
    from roof_evidence import write_colors

    write_colors(path, b.v, b.f, colors)
    m = mesh_io.load_mesh(path)
    for orig, k in [(b.v, "vertices"), (b.f, "faces"), (colors, "face_colors")]:
        if not np.array_equal(orig, m[k]):
            raise ValueError("PLY round-trip failed: " + k)


def catalogs(root, binding, patch, coarse_only):
    """Always verify building evidence. Tree-instance work is optional, never implied."""
    body = load_json(root / "bodies/catalog.json")
    if body["binding"] != binding or body["sha256"] != digest(
        root / "bodies/cores.npz"
    ):
        raise ValueError("wrong structure catalog")
    if coarse_only:
        return body["summary"], None, ()
    units = load_json(root / "trees/catalog.json")
    if (
        units["columns"] != digest(root / "columns/columns.json")
        or load_json(root / "columns/columns.json")["patch"] != patch
        or any(
            digest(root / "trees" / name) != h for name, h in units["outputs"].items()
        )
    ):
        raise ValueError("wrong crown catalog")
    return (
        body["summary"],
        units["summary"],
        ("trees/catalog.json", "columns/columns.json"),
    )


def run(root, coverage, packages, spots, out, coarse_only=False):
    b = read(root / "bound/mesh_manifest.json", root / "semantic")
    pkg = load_json(packages)
    if pkg["binding"] != b.binding:
        raise ValueError("wrong object inventory")
    g, t = terrain_grid.load_survey(root / "terrain", b)
    if load_json(root / "terrain/survey.json")["coverage"] != digest(
        coverage / "coverage_masks.npz"
    ):
        raise ValueError("wrong coverage grid")
    prior = appearance.load(root / "appearance", root / "canopy2", root / "terrain", b)
    a = patch_vote.load(root, b, g, t)
    reason = provenance(b.data, prior, a)
    owner, rf = check_layer_source(root / "rf2", b, g, t, a)
    if rf["patch"] != digest(root / "patch/vote.json"):
        raise ValueError("wrong variant")
    bodies, trees, optional_inputs = catalogs(root, b.binding, rf["patch"], coarse_only)
    reg = region_codes(*grid_data(coverage), g)
    area, count, items = surface(b, g, reg, t, a, 3.0)
    sky = group(footprint(reg, t, a) * g["step"] ** 2)
    scores = spot(spots, b, a)
    out.mkdir(parents=True, exist_ok=False)
    lab = a["label_id"]
    ev = a["evidence_type"]
    e_colors = np.array([[150, 150, 150], [60, 180, 60], [240, 200, 60]], np.uint8)
    ply(out / "macro7.ply", b, b.table.palette()[lab])
    ply(out / "evidence.ply", b, e_colors[ev])
    values = dict(
        label_id=lab,
        evidence_type=ev,
        method=reason,
        raw_label_id=b.data["source_label_id"],
        raw_evidence_type=b.data["source_evidence_type"],
        building_instance_id=b.data["building_instance_id"],
        vehicle_candidate_id=b.data["vehicle_instance_id"],
        rf_layer=owner,
        source_face_count=np.array([len(lab)]),
        source_f_sha1=np.array([hashlib.sha1(b.f.astype("<i4").tobytes()).hexdigest()]),
        source_digest=np.array([b.entry["digest"]]),
        classes=np.array(b.table.classes),
        matrix=b.mat,
        vocab_sha256=np.array([b.table.digest]),
    )
    np.savez_compressed(out / "faces.npz", **values)
    with np.load(out / "faces.npz", allow_pickle=False) as zz:
        if any(not np.array_equal(v, zz[k]) for k, v in values.items()):
            raise ValueError("round trip failure")
    links = {
        k: digest(root / k)
        for k in (
            "rf2/scene.json",
            *optional_inputs,
            "bodies/catalog.json",
            "patch/vote.json",
            "bound/mesh_manifest.json",
            "semantic/instances/A_building_index.csv",
        )
    }
    record = dict(
        version=1,
        code=digest(Path(__file__)),
        binding=b.binding,
        outputs={f.name: digest(f) for f in sorted(out.iterdir())},
        inputs=links,
        coverage=digest(coverage / "coverage_masks.npz"),
        packages=digest(packages),
        spot=digest(spots / "summary.json"),
        frame=b.entry["target_frame"],
        unit="m",
        up="z",
        source_to_local=b.mat.tolist(),
        method=[
            "unchanged",
            "roof",
            "roof_abstention",
            "tree_appearance",
            "tree_context",
            "building_context",
            "elevated_abstention",
        ],
        method_faces=np.bincount(reason, minlength=7).tolist(),
        classes=["unknown", *b.table.classes],
        palette=b.table.palette().tolist(),
        evidence=["unknown", "observed", "inferred"],
        evidence_palette=e_colors.tolist(),
        rf_layers=rf["owner_names"],
        vertices=len(b.v),
        faces=len(b.f),
        sky_m2=sky,
        counts=count,
        surface_m2=area,
        objects=items,
        scope="macro7_only" if coarse_only else "macro7_with_crown_inventory",
        trees=trees,
        bodies=bodies,
        validation=scores,
        notes=[
            "Both PLYs are already in the local frame. Do not apply the source transform again.",
            "One row per bound face, same vertex order. Original votes and weights live in the source audit only.",
            "RF baseline is rf2/baseline.xml. Unknowns retain semantic zero and scenario-dependent conservative material.",
            "Instance assignments are unchanged. A positive vehicle candidate ID does not certify type or position.",
            "XY footprint includes missing top cells. Surface area is reported separately by triangle centroid.",
        ],
    )
    publish(out / "manifest.json", record)
    print(len(b.f), record["method_faces"])
    for k in ["C", "E", "outside"]:
        print(k, {i: j for i, j in sky[k].items() if not i.startswith("class")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "coverage", "packages", "spots", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument(
        "--coarse-only",
        action="store_true",
        help="Build seven-class surfaces without individual crown analysis.",
    )
    run(**vars(ap.parse_args()))
