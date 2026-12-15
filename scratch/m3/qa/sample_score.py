"""Compare visual reference cards to ray hits without dropping misses and unknowns."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scratch.m3.qa.landmark_check import load_tracks
from scratch.m3.qa.scene_bundle import read
from scratch.m3.train_workspace import digest


def observations(archive, annotations, tracks, table):
    ref = json.loads(annotations.read_text())
    if ref["samples_sha256"] != digest(archive):
        raise ValueError("unrelated visual sample")
    index = json.loads(archive.read_text())
    labels = "".join(ref["plates"])
    rows = index["rows"]
    if (
        len(rows) != len(labels)
        or len({r["track"] for r in rows}) != len(rows)
        or any(digest(archive.parent / p) != h for p, h in index["plates"].items())
    ):
        raise ValueError("changed visual sample")
    data, meta = load_tracks(tracks)
    if (
        meta["meta"]["split"] != "val"
        or digest(tracks / "landmarks.json") != index["landmarks"]
    ):
        raise ValueError("wrong split or tracks")
    output = []
    for i, (code, r) in enumerate(zip(labels, rows), 1):
        truth = ref["codes"][code]
        if (
            r["id"] != i
            or len(set(q["gi"] for q in r["pair"])) != 2
            or len(r["pair"]) != 2
            or ((truth is None) != (code == "?"))
        ):
            raise ValueError("inconsistent judgment")
        for cam in r["pair"]:
            match = np.flatnonzero(
                (data["track"] == r["track"]) & (data["gi"] == cam["gi"])
            )
            if len(match) != 1 or not np.array_equal(cam["uv"], data["uv"][match[0]]):
                raise ValueError("unexpected camera")
            output.append(
                dict(
                    id=i,
                    region=r["region"],
                    track=r["track"],
                    code=code,
                    gi=cam["gi"],
                    ray=int(match[0]),
                    truth=table.cid[truth] if truth else -1,
                )
            )
    return output


def summarize(rows, key):
    item = [r for r in rows if r["truth"] > 0]
    t = np.array([r["truth"] for r in item], dtype=int)
    guess = np.array([r[key] for r in item], dtype=int)
    n = len(t)
    if not n:
        return dict(n=0)
    if (guess < -1).any() or (guess > 7).any():
        raise ValueError("invalid class")
    corr = guess == t
    matrix = np.zeros((7, 9), int)
    np.add.at(matrix, (t - 1, guess + 1), 1)
    return dict(
        n=n,
        distinct_points=len(set(r["id"] for r in item)),
        correct=int(corr.sum()),
        wrong=int(((guess > 0) & ~corr).sum()),
        missed=int((guess < 0).sum()),
        unknown=int((guess == 0).sum()),
        correct_within_1m=sum(
            bool(ok and abs(r["signed_m"]) <= 1) for ok, r in zip(corr, item)
        ),
        confusion=matrix.tolist(),
    )


def run(tracks, archive, judgments, directory, candidate, manifest, folder, out):
    scene = read(manifest, folder)
    checked = json.loads((directory / "check.json").read_text())
    info = checked["candidates"][candidate]
    path = directory / f"{candidate}.npz"
    if (
        checked["meta"]["split"] != "val"
        or checked["meta"]["landmarks"] != digest(tracks / "landmarks.json")
        or digest(path) != info["sha256"]
        or digest(manifest) != info["manifest_hash"]
        or info["mesh_hash"] != scene.entry["digest"]
    ):
        raise ValueError("prediction source mismatch")
    rows = observations(archive, judgments, tracks, scene.table)
    with np.load(path) as data:
        faces, depth = data["first_face"], data["signed_hit_m"]
    for row in rows:
        j = row["ray"]
        idx = int(faces[j])
        if idx < -1 or idx >= len(scene.f) or (idx >= 0) != np.isfinite(depth[j]):
            raise ValueError("invalid first intersection")
        row.update(face=idx, signed_m=float(depth[j]) if idx >= 0 else None)
        for name, key in [
            ("raw", "source_label_id"),
            ("review", "label_id"),
            ("evidence", "evidence_type"),
            ("building_id", "building_instance_id"),
            ("vehicle_id", "vehicle_instance_id"),
        ]:
            row[name] = int(scene.data[key][idx]) if idx >= 0 else -1
    out.mkdir(exist_ok=False, parents=True)
    csvpath = out / "spot_checks.csv"
    with csvpath.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    masks = dict(all=rows)
    for field in ["region", "code"]:
        for key in sorted(set(r[field] for r in rows) - {"?"}):
            masks[key] = [r for r in rows if r[field] == key]
    res = {
        k: {step: summarize(group, step) for step in ["raw", "review"]}
        for k, group in masks.items()
    }

    def compact(entry):
        return {k: v for k, v in entry.items() if k != "confusion"}

    for key in ["all", "L1", "L2", "R", "W", "V"]:
        if key in res:
            print(
                key,
                "raw",
                compact(res[key]["raw"]),
                "review",
                compact(res[key]["review"]),
                flush=True,
            )
    summary = dict(
        code=digest(Path(__file__)),
        predictions=info["sha256"],
        judgments=digest(judgments),
        csv=digest(csvpath),
        binding=scene.binding,
        unresolved=sum(r["truth"] < 0 for r in rows) // 2,
        rows="macro7 class 1..7",
        columns=["ray miss", "unknown", *scene.table.classes],
        note="Two rays per point. These paired spot checks are not independent labels or IoU.",
        scores=res,
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "tracks",
        "archive",
        "judgments",
        "directory",
        "candidate",
        "manifest",
        "folder",
        "out",
    ):
        parser.add_argument(k, type=str if k == "candidate" else Path)
    run(**vars(parser.parse_args()))
