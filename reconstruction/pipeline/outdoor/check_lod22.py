"""Exercise the real CLI from a synthetic structure checkpoint, then both native readers.

This test supplies the upstream registration, model depth, fused points, synthetic solids
and parent receipts. It does not perform aerial registration, segmentation or dense stereo.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from coreio import X, fingerprint, load, require, save, sha
from runner import revision
from scene_pipeline.clearance import from_render
from scene_pipeline.welded.compiler import SOURCE
from scene_pipeline.welded.release import check_pair
from test_exchange_bridge import _seal
from test_job_fixtures import depth_job
from scene_pipeline.calibration import OBSERVATION_INPUTS, dense_sources
from test_lod22_flow import survey


def checkpoint(job, raw, case, blender):
    """Construct all inputs under disposable roots. Never read existing jobs."""
    site = job.name
    raw.mkdir()
    root = survey(job / case, site=site, observed=case != "retain", buildings=case != "empty")
    grade = job / (case + "_floor")
    pilot = job / (case + "_pilot")
    flight = load(root / "source.json")
    for row in flight["files"]:
        name = row["name"]
        shutil.copyfile(root / "mvs/images" / name, raw / name)
        row.update(rel_path=name, sha256=sha(raw / name))
    digest = fingerprint(flight["files"])
    flight.update(root=str(raw), digest=digest)
    save(root / "source.json", flight)
    grade.mkdir()
    pilot.mkdir()
    (grade / "assembly").mkdir()
    shutil.copyfile(root / "assembly/Scene.blend", grade / "assembly/Scene.blend")
    for name, attrs in [
        ("structure.json", dict(source=digest, parent=grade.name)),
        ("alignment.json", dict(source=digest)),
        ("dense_plan.json", dict(source=digest)),
    ]:
        save(root / name, dict(load(root / name), **attrs))
    plan = root / "dense_plan.json"
    save(plan, dict(load(plan), alignment=sha(root / "alignment.json")))
    # The synthetic image root and alignment now have their final identities.
    # Exercise the actual two-hop layout, including the physical pilot workspace.
    for name in OBSERVATION_INPUTS:
        (root / name).rename(pilot / name)
        (grade / name).symlink_to(pilot / name)
        (root / name).symlink_to(grade / name)
    for name in ("semantic.json", "masks"):
        require((root / name).samefile(pilot / name) and (grade / name).samefile(pilot / name),
                "synthetic handoff lost semantic provenance")
    save(grade / "variant.json", dict(source=digest, parent=str(pilot)))
    depth = pilot / "depth.json"
    save(depth, dict(load(depth), execution=depth_job(pilot)))
    fusion = pilot / "fusion.json"
    save(fusion, dict(load(fusion), params=sha(plan), inputs=dense_sources(root)))
    subprocess.run(
        [
            blender,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "4",
            "--python",
            X / "check_coarse_blender.py",
            "--",
            root,
        ],
        check=True,
    )
    with np.load(root / "assembly/render.npz") as data:
        count = len(data["id"])
        layers = data["layer"][np.unique(data["index"], return_index=True)[1]]
    save(
        root / "assembly/Scene.ui.json",
        {
            "0": dict(visible=count),
            "1": dict(visible=int(np.count_nonzero(~np.isin(layers, [7, 8, 9])))),
            "2": dict(visible=count + 1),
        },
    )
    Image.new("RGB", (48, 48)).save(root / "assembly/scene.png")
    _seal(root)
    save(
        root / "instance.json",
        dict(
            site=site,
            batch=case,
            images=str(raw),
            pilot=pilot.name,
            floor=grade.name,
            revision=revision(),
        ),
    )


def check(job, directory, args, case):
    raw, work, dest = [directory / p for p in ("images", "private", "delivery")]
    checkpoint(job, raw, case, args.blender)
    subprocess.run(
        [
            "bash",
            X / "run_outdoor.sh",
            "--id",
            job.name,
            "--images",
            raw,
            "--batch",
            case,
            "--through",
            "lod22",
            "--lod22-work",
            work,
            "--dest",
            dest,
            "--rt-python",
            args.rt_python,
        ],
        check=True,
        env=dict(os.environ, RECON_BLENDER=args.blender),
    )
    output = dest / job.name
    manifest = check_pair(output)
    summary = load(work / "complete.json")
    tires = output / "tire_clearance.json"
    require(summary["tire_clearance_sha"] == sha(tires), "unbound tire report")
    gate = summary["a5_vehicle_contact"]
    require(summary["paired_export"] == "PASS" and gate == manifest["a5_vehicle_contact"]
            and gate["status"] == "PASS" and gate["expected"] == 8,
            "synthetic vehicle contact has not passed")
    assembly = job / case / "assembly"
    original = from_render(assembly / "render.npz", load(assembly / "inventory.json"))
    require(
        original == load(tires)["result"] and original["status"] == "CLEAR"
        and original["fully_covered"] == 8, "synthetic wheel count or clearance changed",
    )
    require(summary["run_meta_sha"] == sha(work / "run_meta.json"), "wrong run configuration")
    book = work / "lod22" / job.name / "decisions.json"
    require(
        summary["decision_sha"] == sha(book) == manifest["building_decision_sha256"],
        "wrong decisions",
    )
    require(
        manifest["stage"] == 2
        and manifest["building_updates"] == (["B001"] if case == "promote" else []),
        "wrong selection",
    )
    require(
        summary["n_source"] == int(case != "empty") and summary["n_swap"] == int(case == "promote"),
        "wrong denominator",
    )
    require(summary["model_sha"] == sha(output / "model.blend"), "unbound delivery")
    require(
        not (output / "decisions.json").exists() and not (output / "reviews").exists(),
        "private trace inside delivery",
    )
    smoke = directory / "smoke.json"
    subprocess.run([args.rt_python, "-I", SOURCE / "smoke.py", output / "rt", smoke], check=True)
    require(load(smoke)["passed"], "welded load")
    if args.paths:
        subprocess.run(
            [args.rt_python, "-I", X / "check_lod22_paths.py", output / "rt", case], check=True
        )
    print(
        case,
        "objects",
        manifest["object_count"],
        "faces",
        manifest["faces"],
        "approved",
        summary["n_swap"],
        "of",
        summary["n_source"],
        "max vertex error (m)",
        load(output / "blend_check.json")["max_vertex_m"],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rt-python", required=True)
    parser.add_argument(
        "--paths", action="store_true", help="also check synthetic LoS and corner diffraction"
    )
    parser.add_argument("--blender", default=os.environ.get("RECON_BLENDER", "blender"))
    args = parser.parse_args()
    (X / "jobs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=X / "jobs", prefix="check_") as job:
        for case in ("promote", "retain", "empty"):
            with tempfile.TemporaryDirectory() as temp:
                check(Path(job), Path(temp), args, case)


if __name__ == "__main__":
    main()
