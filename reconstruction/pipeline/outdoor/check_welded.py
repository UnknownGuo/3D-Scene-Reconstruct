"""Opt-in end-to-end check with synthetic inputs, local Blender and Sionna RT 2.2."""

import argparse
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile

from coreio import load, require, save, sha
from scene_pipeline.welded.compiler import SOURCE
from scene_pipeline.welded.release import Tools, publish
from test_welded_release import fixture


def check_terrain_only(root, tools):
    """Check that no removable family is required, then inject evidence-only drift."""
    src = fixture(root / "only_ground", buildings=False, trees=False, extent=200.)
    folder = publish(src, root / "terrain", tools)
    report = folder / "smoke.json"
    subprocess.run([tools.rt_python, "-I", SOURCE / "smoke.py", folder / "rt", report], check=True)
    result = load(report)
    require(result["passed"] and result["family_removal"] == "N/A"
            and not result["removed"] and result["objects"] == result["remaining"],
            "terrain-only scope changed")
    altered = root / "altered"
    altered.mkdir()
    (altered / "rt").symlink_to(folder / "rt", target_is_directory=True)
    blender = [tools.blender, "-b", "--factory-startup", "-t", "2", "--disable-autoexec"]
    # A tiny change in scale displaces the extremes of this 200 m fixture by about 4 mm.
    inject = ("import bpy,sys; bpy.data.objects['EV_Terrain'].scale.x = 1.00004; "
              "bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1], copy=True)")
    model = altered / "model.blend"
    subprocess.run([*blender, folder / "model.blend", "--python-exit-code", "4",
                    "--python-expr", inject, "--", model], check=True)
    bad = subprocess.run([*blender, model, "--python-exit-code", "4",
                          "--python", SOURCE / "reopen.py", "--", altered],
                         capture_output=True, text=True)
    require(bad.returncode == 4 and "vertex displacement" in (bad.stdout + bad.stderr)
            and not (altered / "blend_check.json").exists(), "evidence-only scale drift accepted")


def check(root, tools):
    site = fixture(root / "builders")
    empty = fixture(root / "empty", buildings=False)
    buildings = fixture(root / "without_trees", trees=False)
    outputs = {}
    for case, inputs in (("lod1", replace(site, lod22=None)), ("lod22", site),
                         ("empty", empty), ("buildings", buildings)):
        folder = publish(inputs, root / case, tools)
        report = folder / "smoke.json"
        subprocess.run(
            [tools.rt_python, "-I", SOURCE / "smoke.py", folder / "rt", report], check=True
        )
        smoke = load(report)
        require(smoke["passed"] and smoke["welded"], "welded smoke failed")
        manifest = load(folder / "rt/manifest.json")
        require(smoke["family_removal"] == "PASS" and smoke["removed"]
                and smoke["remaining"] == smoke["objects"] - len(smoke["removed"]),
                "no physical removal")
        if case == "buildings":
            require(smoke["removed"] == ["First"] and smoke["remaining"] == smoke["objects"] - 1,
                    "building ablation")
        expected = ["First"] if case in ("lod22", "buildings") else []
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
    check_terrain_only(root, tools)
    damaged = root / "empty_family"
    shutil.copytree(outputs["empty"] / "rt", damaged)
    invalid = load(damaged / "manifest.json")
    invalid["entities"]["Elm"]["children"] = []
    save(damaged / "manifest.json", invalid)
    report = damaged / "smoke.json"
    bad = subprocess.run([tools.rt_python, "-I", SOURCE / "smoke.py", damaged, report],
                         capture_output=True, text=True)
    require(bad.returncode != 0 and "inconsistent components" in bad.stderr and not report.exists(),
            "empty family incorrectly accepted")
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
