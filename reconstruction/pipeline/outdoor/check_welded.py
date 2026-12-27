"""Opt-in end-to-end check with synthetic inputs, local Blender and Sionna RT 2.2."""

import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

from coreio import load, require, sha
from scene_pipeline.welded.compiler import SOURCE
from scene_pipeline.welded.release import Tools, publish
from test_welded_release import fixture


def check(root, tools):
    site = fixture(root / "builders")
    empty = fixture(root / "empty", buildings=False)
    outputs = {}
    for case, inputs in (("lod1", replace(site, lod22=None)), ("lod22", site), ("empty", empty)):
        folder = publish(inputs, root / case, tools)
        report = folder / "smoke.json"
        subprocess.run(
            [tools.rt_python, "-I", SOURCE / "smoke.py", folder / "rt", report], check=True
        )
        smoke = load(report)
        require(smoke["passed"] and smoke["welded"], "welded smoke failed")
        manifest = load(folder / "rt/manifest.json")
        expected = ["First"] if case == "lod22" else []
        require(manifest["building_updates"] == expected, "incorrect promotion")
        expected_count = 0 if case == "empty" else 2
        require(manifest["solid_counts"].get("building", 0) == expected_count, "roster changed")
        outputs[case] = folder
        print(
            case,
            "objects",
            manifest["object_count"],
            "faces",
            manifest["faces"],
            "max vertex error (m)",
            load(folder / "blend_check.json")["max_vertex_m"],
        )
    for obj in ("First", "Second", "Oak", "Elm"):
        filename = Path("rt/meshes") / (obj + ".ply")
        identical = sha(outputs["lod1"] / filename) == sha(outputs["lod22"] / filename)
        require(identical == (obj != "First"), "unexpected mesh change: " + obj)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rt-python", required=True)
    parser.add_argument("--blender", default="blender")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as workspace:
        check(Path(workspace), Tools(args.blender, args.rt_python))


if __name__ == "__main__":
    main()
