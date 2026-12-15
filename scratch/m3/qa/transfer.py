"""Swap already fitted image probes across two nonoverlapping training lists.

No training, no recalibration. Anchor results compare to automatically derived
reference classes, not ground truth. A second check uses existing blinded
validation readings of first-hit faces. Shared SfM and one city limit scope.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scratch.m3.refine import patch_probe, patch_vote, terrain_grid
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m4.holdout import load_scene


def read(root, selection, cache):
    info = load_json(root / "probe/probe.json")
    datafile = root / "probe/probe.npz"
    cams, key, opts, receipts = patch_probe.setup(root, selection, cache)
    if (
        info["code"] != digest(Path(patch_probe.__file__))
        or info["cache"] != key
        or info["sha256"] != digest(datafile)
        or info["selection"] != digest(selection)
        or info["terrain"] != digest(root / "terrain/survey.json")
        or set(info["features"]) != {str(cam[0]) for cam in cams}
    ):
        raise ValueError("stale probe")
    with np.load(datafile) as z:
        data = dict(z)
    chunks = []
    fi = []
    for cam in cams:
        gi = cam[0]
        if digest(cache / f"{gi}.json") != info["features"][str(gi)]:
            raise ValueError("changed features")
        arr = patch_probe.cache_record(cam, cache, key, opts, receipts)
        ix = np.flatnonzero(data["gi"] == gi)
        fi.extend(ix)
        chunks.append(arr.reshape(-1, arr.shape[-1])[data["token"][ix]])
    x = np.concatenate(chunks)
    if (
        fi != list(range(len(x)))
        or len(x) != len(data["gi"])
        or hashlib.sha256(x.tobytes()).hexdigest() != info["samples_sha"]
    ):
        raise ValueError("descriptor sample binding changed")
    return dict(
        root=root, info=info, cams=cams, setup=(key, opts, receipts), data=data, x=x
    )


def independent(a, b):
    source = {cam[0] for cam in a["cams"]}
    target = {cam[0] for cam in b["cams"]}
    if (
        not source
        or not target
        or source & target
        or any(i % 5 == 0 for i in source | target)
        or {cam[1] for cam in a["cams"]} & {cam[1] for cam in b["cams"]}
        or a["info"]["options"] != b["info"]["options"]
    ):
        raise ValueError(
            "overlapping images, held-out images or noncomparable parameters"
        )


def agreement(ref, pred, mask):
    if not (ref.shape == pred.shape == mask.shape) or mask.dtype != bool:
        raise ValueError("wrong evaluation mask")
    m = np.zeros((4, 4), int)
    if not (np.isin(ref, [1, 2, 3, 4]).all() and np.isin(pred, [1, 2, 3, 4]).all()):
        raise ValueError("unknown probe class")
    np.add.at(m, (ref[mask] - 1, pred[mask] - 1), 1)
    return dict(
        n=int(m.sum()),
        agreement=float(m.trace() / m.sum()) if mask.any() else None,
        counts=m.tolist(),
        per_class=[float(v[i] / v.sum()) if v.sum() else None for i, v in enumerate(m)],
    )


def blind(spots, b, local, other):
    audit = load_json(spots / "summary.json")
    path = spots / "spot_checks.csv"
    if audit["csv"] != digest(path) or audit["binding"] != b.binding:
        raise ValueError("changed validation sample")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(v["face"]) for v in rows], int)
    ref = np.array([int(v["truth"]) for v in rows])
    if (
        any(int(v["gi"]) % 10 != 5 for v in rows)
        or (ids >= len(b.f)).any()
        or (ids < -1).any()
    ):
        raise ValueError("invalid validation sample")
    keep = (ref > 0) & (ids >= 0)
    record = dict(
        rays=len(rows),
        unread=int((ref < 1).sum()),
        missing=int(((ref > 0) & (ids < 0)).sum()),
    )
    for k, lab in [("local", local), ("transfer", other)]:
        x = lab[ids[keep]]
        record[k] = dict(
            correct=int((x == ref[keep]).sum()),
            abstain=int((x == 0).sum()),
            wrong=int(((x > 0) & (x != ref[keep])).sum()),
        )
    return record


def evaluate(a, b, cache, spots, out):
    independent(a, b)
    root = b["root"]
    bundle, stages = load_scene(root)
    if b["info"]["binding"] != bundle.binding:
        raise ValueError("foreign fitted model")
    g, t = terrain_grid.load_survey(root / "terrain", bundle)
    product = patch_vote.load(root, bundle, g, t)
    if not np.array_equal(product["label_id"], stages["product"][0]):
        raise ValueError("release drift")
    ids = product["changed_faces"]
    model = a["data"]
    target = b["data"]
    params = load_json(root / "patch/vote.json")["options"]
    if params != load_json(a["root"] / "patch/vote.json")["options"]:
        raise ValueError("different decision thresholds")
    pred = (b["x"].astype("f") @ model["weights"].T + model["bias"]).argmax(1) + 1
    radius = b["info"]["options"]["salt_cell_m"]
    tree = cKDTree(model["points"][:, :2])
    distance = tree.query(target["points"][:, :2])[0]
    far = distance >= radius
    all_scores = agreement(target["cls"], pred, np.ones(len(pred), bool))
    remote = agreement(target["cls"], pred, far)
    print(
        "anchors",
        len(pred),
        round(all_scores["agreement"], 4),
        "remote",
        remote["n"],
        remote["agreement"],
        flush=True,
    )
    stats = patch_vote.measure(
        bundle, ids, b["cams"], cache, *b["setup"], b["info"], model, params
    )
    with np.load(root / "elevated/audit.npz") as z:
        if not np.array_equal(z["face"], ids):
            raise ValueError("elevated cohort changed")
        vote = patch_vote.decide(stats, z, params)
        area = z["area"]
    local = product["label_id"]
    other = local.copy()
    other[ids] = vote
    xy = bundle.v[bundle.f[ids]].mean(1)[:, :2]
    keep = tree.query(xy)[0] >= radius
    face_metrics = {}
    for name, k in [("all", np.ones(len(ids), bool)), ("remote", keep)]:
        m = np.zeros((4, 4))
        np.add.at(m, (local[ids[k]], vote[k]), area[k])
        face_metrics[name] = dict(
            faces=int(k.sum()),
            local_by_transfer=m.tolist(),
            area_m2=float(m.sum()),
            changed_m2=float(area[k & (vote != local[ids])].sum()),
        )
    cross = blind(spots, bundle, local, other)
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(
        out / "swap.npz",
        gi=target["gi"],
        anchor=target["cls"],
        label=pred,
        far=far,
        face=ids,
        vote=vote,
        remote=keep,
    )
    report = dict(
        source=digest(a["root"] / "probe/probe.json"),
        target=digest(root / "probe/probe.json"),
        source_photos=len(a["cams"]),
        target_photos=len(b["cams"]),
        swap=digest(out / "swap.npz"),
        code=digest(Path(__file__)),
        sampler=digest(Path(patch_vote.__file__)),
        validation=digest(spots / "summary.json"),
        guard_m=radius,
        all_anchors=all_scores,
        remote_anchors=remote,
        conflicts=face_metrics,
        blind=cross,
        note="One scene, shared SfM. Anchors are pseudo-labels. Swaps replace only the frozen image probe; terrain and anchors are still obtained from each site.",
    )
    publish(out / "transfer.json", report)
    print(face_metrics["remote"]["changed_m2"], cross, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in [
        "first",
        "table1",
        "spots1",
        "second",
        "table2",
        "spots2",
        "cache",
        "out",
    ]:
        p.add_argument(k, type=Path)
    q = p.parse_args()
    left = read(q.first, q.table1, q.cache)
    right = read(q.second, q.table2, q.cache)
    evaluate(left, right, q.cache, q.spots2, q.out / "first_to_second")
    evaluate(right, left, q.cache, q.spots1, q.out / "second_to_first")
