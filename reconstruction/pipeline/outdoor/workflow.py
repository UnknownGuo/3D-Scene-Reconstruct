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
        P / "src/t07_semantics.py",
        P / "configs/scene_vocab_macro7.json",
        P / "assets/vehicles/library.json",
        P / "releases/v5-01/viewport.blend",
    ]
    hashes = {str(f.relative_to(P)): sha(f) for f in parts}
    hashes.update(
        {str(X.relative_to(P) / name): value for name, value in package_hashes(X, sha).items()}
    )
    return hashes


def stage_outputs(root, name, targets):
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
    spec = dict(key=key, batch=batch, folder=str(images), inputs=dependency())
    if job.exists():
        require(load(job)["spec"] == spec, "code or input changed. Choose another --batch.")
    else:
        require(
            not (root / "source.json").exists(), "unmanaged working directory. Use a fresh --batch."
        )
        save(job, dict(spec=spec, started=stamp()))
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
    prior = fingerprint(spec)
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
            log("reused", stage.name)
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
