"""Read one internally consistent M3 scene; independently verify every object package."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from scratch.m3.train_workspace import digest


@dataclass
class Bundle:
    v: np.ndarray
    f: np.ndarray
    mat: np.ndarray
    entry: dict
    data: dict
    binding: dict
    table: object
    folder: Path


def validate(a, n):
    for key, v in a.items():
        if v.shape != (n,) or (
            np.issubdtype(v.dtype, np.floating)
            and (np.isinf(v).any() or (key != "local_ground_z" and np.isnan(v).any()))
        ):
            raise ValueError("malformed column " + key)
    lab, ev = a["label_id"], a["evidence_type"]
    if (
        lab.min() < 0
        or lab.max() > 7
        or ev.min() < 0
        or ev.max() > 2
        or not (ev > 0).any()
        or not np.array_equal(lab == 0, ev == 0)
    ):
        raise ValueError("invalid labels or evidence")
    for name, label in [("building", 1), ("vehicle", 7)]:
        ids = a[name + "_instance_id"]
        values = np.unique(ids)
        if (
            not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any()
            or values[-1] >= len(values)
            or not np.array_equal(values, np.arange(len(values)))
            or not np.all(lab[ids > 0] == label)
        ):
            raise ValueError("instance membership drift")
    if (
        np.any(a["class_view_count"] > a["valid_view_count"])
        or np.any(a["valid_view_count"] > a["visible_view_count"])
        or (a["confidence"] < 0).any()
        or (a["confidence"] > 1.00001).any()
    ):
        raise ValueError("inconsistent observations")
    edited = a["roof_inferred"] | a["roof_abstained"]
    if (
        (a["roof_inferred"] & a["roof_abstained"]).any()
        or (a["roof_inferred"] & ((ev != 2) | (lab != 1))).any()
        or (a["roof_abstained"] & ((lab != 0) | (ev != 0))).any()
        or (
            (~edited)
            & ((a["source_label_id"] != lab) | (a["source_evidence_type"] != ev))
        ).any()
    ):
        raise ValueError("unaccounted roof edit")


def read(manifest, folder):
    import building_instances as bi
    from common import ClassTable, load_vocab

    manifest, folder = Path(manifest), Path(folder)
    table = ClassTable(
        load_vocab(
            Path(__file__).resolve().parents[3] / "configs/scene_vocab_macro7.json"
        )
    )
    v, f, entry, mat = bi.load_mesh_entry(manifest, "A")
    paths = {
        "manifest": manifest,
        "mesh": Path(entry["path"]),
        "vote": folder / "vote/A_04_mesh_attributes.npz",
        "review": folder / "review/A_04_mesh_attributes.npz",
        "instances": folder / "instances/A_05_instances.npz",
        "catalog": folder / "instances/A_building_index.csv",
        "review_report": folder / "review/roof_review.json",
        "frame_index": folder / "verified_seg/index.json",
    }
    if "source_mapping" in entry:
        paths["mapping"] = Path(entry["source_mapping"])
    binding = {k: digest(p) for k, p in paths.items()}
    if entry.get("file_sha256", binding["mesh"]) != binding["mesh"] or (
        "mapping" in binding
        and binding["mapping"] != entry["provenance"]["mapping_sha256"]
    ):
        raise ValueError("source mesh bytes changed")
    report = json.loads(paths["review_report"].read_text())["inputs"]
    if (
        report["manifest_sha256"] != binding["manifest"]
        or report["raw_sha256"] != binding["vote"]
        or report["mesh_digest"] != entry["digest"]
        or report["vocab_sha256"] != table.digest
        or not np.array_equal(report["matrix"], mat)
    ):
        raise ValueError("invalid review binding")
    data = {}
    with (
        bi.load_attributes(paths["review"], f) as review,
        bi.load_attributes(paths["instances"], f) as inst,
    ):
        if (
            review["raw_vote_sha256"].tolist() != [binding["vote"]]
            or not np.array_equal(review["mesh_to_local"], mat)
            or review["classes"].tolist() != table.classes
        ):
            raise ValueError("wrong attributes")
        for arrays in (review, inst):
            if (
                arrays["mesh_digest"].tolist() != [entry["digest"]]
                or arrays["vocab_sha256"].tolist() != [table.digest]
                or arrays["vocab_version"].tolist() != [table.version]
            ):
                raise ValueError("manifest or vocabulary drift")
        for key in (
            "label_id",
            "evidence_type",
            "confidence",
            "visible_view_count",
            "valid_view_count",
            "class_view_count",
            "source_label_id",
            "source_evidence_type",
            "roof_patch",
            "roof_inferred",
            "roof_abstained",
            "local_ground_z",
        ):
            data[key] = review[key]
        for key in ("building_instance_id", "vehicle_instance_id"):
            data[key] = inst[key]
    with np.load(paths["vote"]) as raw:
        for key in ("label_id", "evidence_type"):
            if not np.array_equal(data["source_" + key], raw[key]):
                raise ValueError("source labels changed")
    validate(data, len(f))
    return Bundle(v, f, mat, entry, data, binding, table, folder)


def frame_table(table, folder):
    index = json.loads((folder / "verified_seg/index.json").read_text())
    with table.open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    result = {int(row["global_index"]): row["relative_path"] for row in rows}
    if (
        not rows
        or digest(table) != index["table_sha256"]
        or len(rows) != len(result)
        or len(rows) != index["frames"]
        or any(i % 5 == 0 for i in result)
        or any(
            row["split"] != "train"
            or row["region"] != "A"
            or row["relative_path"] != row["flight"] + "/" + row["filename"]
            for row in rows
        )
    ):
        raise ValueError("unbound source views")
    return result


def groups(ids):
    use = np.flatnonzero(ids > 0)
    if not len(use):
        return
    order = use[np.argsort(ids[use], kind="stable")]
    for arr in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        yield int(ids[arr[0]]), arr


def check_package(root, v, f, kind, key, ids, frames):
    import cv2
    import mesh_io

    meta = json.loads((root / "stats.json").read_text())
    if (
        meta["kind"] != kind
        or meta["instance_id"] != key
        or meta["status"] != "accepted"
        or meta["n_faces"] != len(ids)
    ):
        raise ValueError("unrelated object")
    with (root / "source_faces.csv").open() as handle:
        if handle.readline().strip() != "source_face_index":
            raise ValueError("invalid face table")
        original = np.fromiter((int(line) for line in handle), dtype=np.int64)
    if not np.array_equal(ids, original):
        raise ValueError("source face identity changed")
    raw = mesh_io.load_mesh(root / "mesh.ply")
    used, remap = np.unique(f[ids].reshape(-1), return_inverse=True)
    if not np.array_equal(raw["faces"], remap.reshape(-1, 3)) or not np.array_equal(
        raw["vertices"], v[used]
    ):
        raise ValueError("object mesh geometry mismatch")
    if meta.get("best_view") is not None:
        if (
            frames.get(meta["best_view_gi"]) != meta["best_view"]
            or meta["mask_type"] != "visible_mesh"
            or not 0 < meta["sampled_visible_fraction"] <= 1
        ):
            raise ValueError("unbound view or visibility")
        mask = cv2.imread(str(root / "mask.png"), cv2.IMREAD_GRAYSCALE)
        view = cv2.imread(str(root / "best_view.jpg"), cv2.IMREAD_REDUCED_COLOR_4)
        if (
            mask is None
            or view is None
            or not np.isin(mask, [0, 255]).all()
            or np.count_nonzero(mask) != meta["mask_px"]
            or meta["mask_px"] <= 0
            or not np.array_equal(view.shape[:2], (np.array(mask.shape) + 3) // 4)
        ):
            raise ValueError("view mask mismatch")
    elif (
        meta["mask_type"] != "no_supported_view"
        or meta["mask_px"] != 0
        or (root / "mask.png").exists()
        or (root / "best_view.jpg").exists()
    ):
        raise ValueError("unexpected empty view")
    return meta


def inspect(bundle, frames):
    folder = bundle.folder / "instances"
    with (folder / "A_building_index.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    accepted = {
        (row["kind"], int(row["instance_id"])): row
        for row in rows
        if row["status"] == "accepted"
    }
    if len(accepted) != sum(row["status"] == "accepted" for row in rows):
        raise ValueError("duplicate instance id")
    audit = {}
    names = set()
    for kind in ("building", "vehicle"):
        ids = bundle.data[kind + "_instance_id"]
        evidence = bundle.data["evidence_type"]
        records = []
        for key, take in groups(ids):
            directory = folder / "instances" / f"A_{kind[0]}{key}"
            names.add(directory.name)
            if (kind, key) not in accepted:
                raise ValueError("missing object in catalog")
            old = accepted.pop((kind, key))
            meta = check_package(directory, bundle.v, bundle.f, kind, key, take, frames)
            if any(
                str(meta[k]) != old[k]
                for k in (
                    "kind",
                    "instance_id",
                    "n_faces",
                    "status",
                    "mask_px",
                    "mask_type",
                )
            ):
                raise ValueError("index mismatch")
            counts = np.bincount(evidence[take], minlength=3)
            if kind == "building" and (
                counts[1] != meta["observed_faces"]
                or counts[2] != meta["inferred_faces"]
            ):
                raise ValueError("evidence mismatch")
            files = {
                p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file()
            }
            package = hashlib.sha256(
                json.dumps(files, sort_keys=True).encode()
            ).hexdigest()
            records.append(
                dict(
                    id=key,
                    n=len(take),
                    observed=int(counts[1]),
                    inferred=int(counts[2]),
                    area_m2=meta["area_m2"],
                    view=meta.get("best_view_gi"),
                    sha256=package,
                )
            )
        audit[kind] = dict(
            accepted=len(records),
            rejected=sum(
                row["kind"] == kind and row["status"].startswith("reject:")
                for row in rows
            ),
            no_view=sum(row["view"] is None for row in records),
            no_observation=sum(row["observed"] == 0 for row in records),
            two_or_fewer=sum(row["n"] <= 2 for row in records),
            packages=records,
        )
    if accepted or names != {
        p.name for p in (folder / "instances").iterdir() if p.is_dir()
    }:
        raise ValueError("unindexed packages")
    return audit


def run(manifest, folder, table, out):
    bundle = read(manifest, folder)
    frames = frame_table(table, folder)
    checks = inspect(bundle, frames)
    for k, v in checks.items():
        print(k, {name: value for name, value in v.items() if name != "packages"})
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x") as fp:
        json.dump(
            dict(
                binding=bundle.binding,
                frames=digest(table),
                code=digest(Path(__file__)),
                faces=len(bundle.f),
                mesh_digest=bundle.entry["digest"],
                objects=checks,
            ),
            fp,
            indent=2,
            allow_nan=False,
        )
        fp.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "folder", "table", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
