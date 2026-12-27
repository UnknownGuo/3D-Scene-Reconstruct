"""Manage immutable parent inputs and the two structure-pass output layouts."""

import shutil

from coreio import load, require, sha
from scene_pipeline.contracts import MAP_INPUTS

SHARED_INPUTS = (
    "source.json",
    "alignment.json",
    "matches.db",
    "dense_plan.json",
    "depth.json",
    "fusion.json",
    "undistorted.json",
    "semantic.json",
    "models.json",
    "matches.json",
    "features.json",
    "mvs",
    "photos",
    "sparse",
    "metric",
    "masks",
    "geometry",
    "map",
)
COPIED_INPUTS = (*MAP_INPUTS, "vehicle_audit.json")


def input_links(root, dest):
    """Check the parent's Blender receipt before sharing observation inputs."""
    require(root != dest and root.parent == dest.parent, "distinct local stage")
    qa = load(root / "assembly/qa.json")
    require(
        not qa["errors"] and qa["sha"] == sha(root / "assembly/Scene.blend"), "unverified parent"
    )
    for name in SHARED_INPUTS:
        target, source = dest / name, root / name
        require(source.exists(), "source " + name)
        if not target.is_symlink():
            require(not target.exists(), "reserved output")
            target.symlink_to(source)
        require(target.resolve() == source.resolve(), "input changed")


def share_outputs(root, dest):
    """The no-change path references the parent, including its diagnostics."""
    for name in ("assembly", "diagnostics"):
        require(not (dest / name).exists() and (root / name).is_dir(), "original outputs")
        (dest / name).symlink_to(root / name)


def start_assembly(parent, work):
    """The changed path gets independent copies of the inherited evidence."""
    work.mkdir()
    for name in COPIED_INPUTS:
        shutil.copyfile(parent / name, work / name)
