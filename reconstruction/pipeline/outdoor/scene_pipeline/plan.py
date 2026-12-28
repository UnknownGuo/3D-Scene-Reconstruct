"""Ordered survey command plan. No dependencies on reconstruction or GPU runtimes."""

from dataclasses import dataclass
from pathlib import Path

from .contracts import MAP_INPUTS

PHASES = ("inspect", "sparse", "geometry", "coarse", "refined", "audit")


@dataclass(frozen=True)
class Stage:
    phase: str
    name: str
    command: tuple[str | Path, ...]
    outputs: tuple[str, ...]


def survey_plan(*, source, python, segmentation_python, key, batch, images, subject, through):
    """Build immutable commands without touching inputs or creating the job directory."""
    run = (key, batch)

    def py(script, *args):
        return (python, source / script, *run, *args)

    stages = (
        Stage("inspect", "index", py("preflight.py", images), ("source.json",)),
        Stage("sparse", "intrinsics", py("preflight.py", images, "--features"), ("source.json",)),
        Stage(
            "sparse",
            "sparse",
            py("sfm.py", images),
            ("features.json", "matches.json", "matches.db", "models.json"),
        ),
        Stage(
            "geometry",
            "dense",
            py("dense.py"),
            ("alignment.json", "dense_plan.json", "depth.json", "fusion.json", "mvs/fused.ply"),
        ),
        Stage(
            "coarse",
            "semantics",
            (segmentation_python, source / "semantic.py", *run),
            ("semantic.json", "masks/binding.json"),
        ),
        Stage(
            "coarse",
            "grid",
            py("observation.py"),
            ("geometry/extent.json", "geometry/cloud.npz", "geometry/survey.json"),
        ),
        Stage("coarse", "vote", py("votes.py"), tuple("map/" + name for name in MAP_INPUTS)),
        Stage(
            "coarse",
            "objects",
            py("builders.py"),
            (
                "assembly/inventory.json",
                "assembly/solids.npz",
                "assembly/land.npz",
                "assembly/coarse.json",
            ),
        ),
        Stage(
            "coarse",
            "blender",
            ("bash", source / "export.sh", *run),
            (
                "assembly/Scene.blend",
                "assembly/qa.json",
                "assembly/Scene.ui.json",
                "assembly/render.npz",
            ),
        ),
        Stage("coarse", "render", py("view.py"), ("assembly/scene.png", "assembly/overhead.png")),
        Stage(
            "refined",
            "edit",
            py("architect.py", *([subject] if subject else [])),
            ("agent/result.json",),
        ),
        Stage("audit", "freeze", py("lock_scene.py"), ("freeze.json",)),
        Stage("audit", "localize", py("audit_photo.py"), ("evaluation/result.json",)),
        Stage("audit", "verify", py("inspect_holdout.py"), ("evaluation/overlays.json",)),
    )
    limit = PHASES.index(through)
    return tuple(stage for stage in stages if PHASES.index(stage.phase) <= limit)
