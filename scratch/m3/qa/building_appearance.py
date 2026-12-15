"""Training-only appearance evidence on every existing macro building face.

Apply the unchanged patch probe, including its direction-normalized confidence
conditions, outside its original elevated-ground domain. This is a disagreement
study. No retraining, inferred objects, label edits or additional mesh faces.
The held-out images and building IDs are not consulted during measurement.
"""

from pathlib import Path
import argparse
import numpy as np

from scratch.m3.refine import patch_probe, patch_vote
from scratch.m3.rf.solve import load_json, publish
from scratch.m3.train_workspace import digest
from scratch.m3.qa import zone_summary as zs


def feature_vote(stats, opt):
    scores = stats["score"]
    n = len(scores)
    if (
        scores.shape != (n, 4)
        or stats["positive"].shape != scores.shape
        or stats["sightlines"].shape != (n,)
        or stats["sectors"].shape != (n,)
        or not np.all(np.isfinite(scores))
        or np.any((scores < 0) | (scores > 1.00001))
        or np.any(stats["positive"] > stats["sectors"][:, None])
        or np.any(stats["sectors"] > stats["sightlines"])
        or not np.allclose(scores.sum(1), stats["sectors"] > 0, atol=1.0e-4)
        or opt["min_score"] <= 0.5
    ):
        raise ValueError("inconsistent directional evidence")
    certain = (
        (stats["sightlines"][:, None] >= opt["min_sightlines"])
        & (stats["positive"] >= opt["min_sector_count"])
        & (scores >= opt["min_score"])
    )
    if np.any(certain.sum(1) > 1):
        raise ValueError("ambiguous vote")
    return np.where(certain.any(1), 1 + np.argmax(certain, axis=1), 0).astype("u1")


def binding(root, selection, cache, options, coverage):
    opts = load_json(options)
    product, _, _, _, _, _ = zs.verify(root, coverage)
    p = root / "probe"
    probe = load_json(p / "probe.json")
    prev = load_json(root / "patch/vote.json")
    b = patch_vote.read(root / "bound/mesh_manifest.json", root / "semantic")
    cams, key, cfg, receipts = patch_probe.setup(root, selection, cache)
    if (
        probe["binding"] != b.binding
        or product["binding"] != b.binding
        or probe["cache"] != key
        or probe["selection"] != digest(selection)
        or probe["sha256"] != digest(p / "probe.npz")
        or probe["terrain"] != digest(root / "terrain/survey.json")
        or probe["code"] != digest(Path(patch_probe.__file__))
        or prev["options"] != opts
        or prev["code"] != digest(Path(patch_vote.__file__))
        or prev["binding"] != b.binding
        or prev["probe"] != digest(p / "probe.json")
    ):
        raise ValueError("foreign classifier, scene or decision thresholds")
    return b, cams, key, cfg, receipts, probe, opts


def run(root, selection, cache, options, coverage, out):
    if out.exists():
        raise FileExistsError(out)
    code = digest(Path(__file__))
    measure = digest(Path(patch_vote.__file__))
    b, cams, key, cfg, receipts, probe, opt = binding(
        root, selection, cache, options, coverage
    )
    with np.load(root / "product/faces.npz", allow_pickle=False) as a:
        faces = np.flatnonzero(a["label_id"] == 1)
    if not len(faces):
        raise ValueError("no source surfaces")
    print("attached", len(faces), "faces", len(cams), "train views", flush=True)
    with np.load(root / "probe/probe.npz", allow_pickle=False) as fit:
        stats = patch_vote.measure(
            b, faces, cams, cache, key, cfg, receipts, probe, fit, opt
        )
    votes = feature_vote(stats, opt)
    if code != digest(Path(__file__)) or measure != digest(Path(patch_vote.__file__)):
        raise ValueError("code changed during measurement")
    out.mkdir(parents=True)
    buf = out / "votes.npz"
    np.savez_compressed(buf, faces=faces, classes=votes, **stats)
    with np.load(buf, allow_pickle=False) as z:
        if (
            not np.array_equal(z["faces"], faces)
            or not np.array_equal(z["classes"], votes)
            or any(not np.array_equal(z[k], v) for k, v in stats.items())
        ):
            raise ValueError("corrupt face evidence")
    doc = dict(
        code=code,
        measure=measure,
        product=digest(root / "product/manifest.json"),
        selection=digest(selection),
        fit=digest(root / "probe/probe.json"),
        cache=key,
        options=opt,
        sha256=digest(buf),
        faces=len(faces),
        sightlines=int(stats["sightlines"].sum()),
        train_views=len(cams),
        classes=["insufficient", *probe["options"]["classes"]],
        counts=np.bincount(votes, minlength=5).tolist(),
        note="The four classifier outputs are auxiliary evidence only. Same training images and anchor labels, no fitting on the evaluation views or on this diagnostic.",
    )
    publish(out / "summary.json", doc)
    print(doc["counts"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "selection", "cache", "options", "coverage", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
