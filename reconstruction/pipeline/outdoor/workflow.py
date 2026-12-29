"""One public outdoor task from arbitrary original photographs; reuse only identically signed stage receipts."""

import argparse
import re
from pathlib import Path

from coreio import (
    GP,
    P,
    V,
    X,
    env,
    exclusive,
    fingerprint,
    load,
    log,
    path_for,
    require,
    safe_run,
    save,
    sha,
    stamp,
)
from lock_scene import mutable, verify
from scene_pipeline.plan import PHASES, survey_plan
from scene_pipeline.receipts import CHAIN, record_step
from scene_pipeline.revisions import package_hashes


def inspection_dependency():
    """Only code used to index original images, including the receipt checks."""
    names = (
        "runtime.sh", "reconstruct.sh", "workflow.py", "coreio.py", "lock_scene.py",
        "ingest.py", "preflight.py", "scene_pipeline/__init__.py", "scene_pipeline/plan.py",
        "scene_pipeline/contracts.py", "scene_pipeline/revisions.py", "scene_pipeline/receipts.py",
    )
    parts = [X / name for name in names] + [P / "src/dji_meta.py"]
    return {str(f.relative_to(P)): sha(f) for f in parts}


def stage_spec(fields, previous, goal, *, key, inspect, production):
    """Only an unchanged inspection can advance. Never downgrade a production job."""
    inspecting = previous.get("scope") == "inspect" if previous is not None else goal == "inspect"
    if inspecting:
        narrow = {**fields, "scope": "inspect", key: inspect()}
        require(
            previous is None or previous == narrow,
            "inspection inputs or code changed. Choose a new batch.",
        )
        if goal == "inspect":
            return narrow
    full = {**fields, key: production()}
    require(
        inspecting or previous is None or previous == full,
        "code or input changed. Choose another --batch.",
    )
    return full


def dependency():
    parts = [
        X / n
        for n in (
            "runtime.sh",
            "coreio.py",
            "ingest.py",
            "sfm.py",
            "semantic.py",
            "dense.py",
            "cameragroups.py",
            "preflight.py",
            "observation.py",
            "votes.py",
            "builders.py",
            "frame_scene.py",
            "export_scene.py",
            "check_scene.py",
            "view.py",
            "zbuffer.c",
            "architect.py",
            "vision_session.py",
            "vision_worker.py",
            "roof_tools.py",
            "wall_tools.py",
            "panels.py",
            "bake.py",
            "evidence_tools.py",
            "export_detail.py",
            "detail_view.py",
            "workflow.py",
            "detail.sh",
            "export.sh",
            "display_detail.sh",
            "start.sh",
            "reconstruct.sh",
        )
    ]
    parts += sorted(p for k in ["v5", "v5p", "rc5"] for p in (P / "src" / k).glob("*.py"))
    parts += [
        P / "src/dji_meta.py",
        P / "src/rc5/camera_clip.h",
        P / "src/rc5/raster.c",
        P / "src/t07_semantics.py",
        P / "configs/scene_vocab_macro7.json",
        P / "configs/v5p/study.json",
        P / "assets/vehicles/library.json",
        P / "releases/v5-01/viewport.blend",
    ]
    hashes = {str(f.relative_to(P)): sha(f) for f in parts}
    hashes.update(
        {str(X.relative_to(P) / name): value for name, value in package_hashes(X, sha).items()}
    )
    return hashes


def stage_outputs(root, name, targets):
    if name == "sparse":
        from scene_pipeline.sparse import verify_sparse
        try:
            _, files = verify_sparse(root, load(root / "source.json")["digest"])
            return [item for name in targets for item in (files if name == "sparse" else (name,))]
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"changed sparse results: {exc}") from exc
    if name == "edit" and load(root / "agent/result.json")["status"] != "abstain":
        return [*targets, "agent/Building.blend", "agent/decision.json", "agent/asset-check.json"]
    return targets


def pipeline(root, key, batch, images, goal, subject):
    if (root / "freeze.json").exists():
        verify(root)
        source = load(root / "source.json")
        require(Path(source["root"]) == images, "different frozen source")
        if goal == "audit":
            if not (root / "evaluation/result.json").exists():
                safe_run(
                    [V, "-u", X / "audit_photo.py", key, batch], root / "evaluation.log", env(), X
                )
            if not (root / "evaluation/overlays.json").exists():
                safe_run(
                    [V, "-u", X / "inspect_holdout.py", key, batch], root / "checks.log", env(), X
                )
        log("immutable release", root)
        return
    mutable(root)
    job = root / "workflow.json"
    fields = dict(key=key, batch=batch, folder=str(images))
    record = None
    if job.exists():
        record = load(job)
        require(
            isinstance(record, dict) and isinstance(record.get("spec"), dict),
            "invalid workflow record",
        )
        if "index_spec" in record:
            require(
                "scope" not in record["spec"]
                and record["index_spec"] == dict(fields, scope="inspect", inputs=inspection_dependency()),
                "inspection inputs or code changed. Choose a new batch.",
            )
    previous = record["spec"] if record is not None else None
    spec = stage_spec(
        fields, previous, goal,
        key="inputs", inspect=inspection_dependency, production=dependency,
    )
    if record is None:
        require(
            not (root / "source.json").exists(), "unmanaged working directory. Use a fresh --batch."
        )
        record = dict(spec=spec, started=stamp())
        save(job, record)
    elif previous != spec:
        # Keep the original index receipt intact. Store the full revision before
        # the first downstream command and include it in the next signature.
        record.update(index_spec=previous, spec=spec)
    stages = survey_plan(
        source=X,
        python=V,
        segmentation_python=GP,
        key=key,
        batch=batch,
        images=images,
        subject=subject,
        through=goal,
    )
    prior = fingerprint(record.get("index_spec", spec))
    for stage in stages:
        command = list(stage.command)
        signature = fingerprint(dict(upstream=prior, command=command))
        receipt, reused = record_step(
            root,
            stage.name,
            CHAIN,
            signature,
            lambda: stage_outputs(root, stage.name, stage.outputs),
            lambda logfile: safe_run(command, logfile, env(), X),
            "changed " + stage.name + " results",
            command=True,
        )
        if reused:
            if stage.name == "index":
                from ingest import verified

                manifest, _ = verified(root)
                actual = {
                    str(p.relative_to(images))
                    for p in images.rglob("*")
                    if p.suffix.lower() in (".jpg", ".jpeg")
                }
                require(
                    {f["rel_path"] for f in manifest["files"]} == actual, "folder contents changed"
                )
            elif stage.name == "dense":
                # The stage receipt signs the ledgers. Also check the bytes they reference.
                from dense import verify_completed as verify_dense
                verify_dense(root)
            elif stage.name == "semantics":
                from semantic import verify_completed as verify_semantics
                verify_semantics(root)
            log("reused", stage.name)
        if stage.name == "index" and "index_spec" in record:
            if previous != spec:
                save(job, record)
            prior = fingerprint(dict(index=receipt, production=spec))
        else:
            prior = fingerprint(receipt)
    log("reached", goal, root)


def main():
    ap = argparse.ArgumentParser(
        description="Calibrated multi-view outdoor building agent. Linux local use."
    )
    ap.add_argument("--id", required=True, help="arbitrary new task key")
    ap.add_argument("--images", type=Path, required=True, help="original JPEG folder")
    ap.add_argument("--batch", default="exp01")
    ap.add_argument("--through", choices=PHASES, default="refined")
    ap.add_argument("--building", help="optional inventory ID, otherwise automatic")
    a = ap.parse_args()
    root = path_for(a.id, a.batch)
    require(
        not a.building or re.fullmatch(r"[a-zA-Z0-9_-]{1,45}", a.building), "invalid building ID"
    )
    with exclusive(root, "workflow"):
        pipeline(root, a.id, a.batch, a.images.resolve(), a.through, a.building)


if __name__ == "__main__":
    main()
