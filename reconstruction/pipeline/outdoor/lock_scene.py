"""Hash outputs before withheld public pictures can enter the evaluator, never the modeller."""

import sys
import time

from coreio import X, exclusive, fingerprint, load, log, path_for, require, save, sha
from scene_pipeline.revisions import package_hashes


def digest_release(root):
    from scene_pipeline.calibration import verify_metric
    from scene_pipeline.sparse import verify_sparse

    base = [
        "source.json",
        "alignment.json",
        "models.json",
        "dense_plan.json",
        "depth.json",
        "undistorted.json",
        "fusion.json",
        "semantic.json",
        "matches.db",
        "geometry/extent.json",
        "assembly/Scene.blend",
        "assembly/inventory.json",
        "assembly/land.npz",
        "assembly/solids.npz",
        "assembly/render.npz",
        "assembly/qa.json",
        "assembly/Scene.ui.json",
        "agent/result.json",
    ]
    alignment = load(root / "alignment.json")
    metric = verify_metric(root / "metric", alignment.get("hashes"))
    _, sparse = verify_sparse(root, load(root / "source.json")["digest"])
    require(alignment.get("model_sha") == sparse["sparse/manifest.json"], "changed sparse alignment")
    agent = load(root / "agent/result.json")
    require(agent["status"] in ("accepted", "abstain", "unchanged"), "incomplete agent")
    base.extend(
        str(f.relative_to(root))
        for f in sorted((root / "agent").rglob("*"))
        if f.is_file() and f.suffix in (".blend", ".npz", ".json", ".jsonl", ".png", ".jpg")
    )
    if (root / "context/Context.blend").exists():
        proof = load(root / "context/placement.json")
        require(
            proof["placement"]
            and proof["source"] == sha(root / "agent/Building.blend")
            and proof["sha"] == sha(root / "context/Context.blend"),
            "incorrect placed asset",
        )
        base.extend(["context/Context.blend", "context/Context.ui.json", "context/placement.json"])
    stamps = {f: sha(root / f) for f in sorted(set(base))}
    stamps.update(sparse)
    stamps.update({"metric/" + name: digest for name, digest in metric.items()})
    code = {f.name: sha(f) for pat in ["*.py", "*.sh", "*.c"] for f in sorted(X.glob(pat))}
    code.update(package_hashes(X, sha))
    src = load(root / "source.json")
    require(
        sha(root / "assembly/Scene.blend") == load(root / "assembly/qa.json")["sha"]
        and not load(root / "assembly/qa.json")["errors"],
        "bad release",
    )
    require(
        not any(
            p for p in (root / "assembly").glob("*.ui.json") if set(load(p)) != {"0", "1", "2"}
        ),
        "workspace failed",
    )
    require(fingerprint(src["files"]) == src["digest"], "changed source")
    return dict(release=stamps, source=src["digest"], code=code, utc_epoch=time.time())


def lock(root):
    path = root / "freeze.json"
    if path.exists():
        return verify(root)
    require(not (root / "evaluation").exists(), "evaluation already started")
    lock = digest_release(root)
    save(path, lock)
    log("fixed output", root, fingerprint(lock["release"]))
    return lock


def verify(root):
    m = load(root / "freeze.json")
    require(m["release"] == digest_release(root)["release"], "frozen output changed")
    return m


def mutable(root):
    require(
        not (root / "freeze.json").exists() and not (root / "evaluation").exists(),
        "frozen run: fork a development copy rather than changing outputs",
    )


if __name__ == "__main__":
    root = path_for(*sys.argv[1:])
    with exclusive(root, "freeze"):
        lock(root)
