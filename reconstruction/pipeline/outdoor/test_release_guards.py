"""Reject contradictory delivery evidence before accepting an external reader's report."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import check_lod22
import check_welded
from coreio import load, save
from scene_pipeline.welded.exchange import put, read


class ReleaseGuards(unittest.TestCase):
    def test_exchange_identifiers_before_any_file(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        args = ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], "soil_dry", "observed")
        for labels in (("survey", "9Roof", "building"), ("survey", "B" * 49, "building"),
                       ("bad site", "Roof", "building"), ("survey", "Roof", "unknown")):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError) as error:
                    put(root, *labels, *args)
                self.assertEqual(error.exception.args, (labels,))
                self.assertEqual(list(root.iterdir()), [])
        name = "B" * 48
        target = put(root, "survey_2", name, "building", *args)
        self.assertEqual(read(target)["oid"], name)

    def exercise(self, fault=None, *, terrain_only=False):
        # Stub only publication and subprocess results. check() constructs its
        # real exchange fixture and reads the serialized manifests and meshes.
        tools = check_welded.Tools("blender", "rt")

        def publish(inputs, folder, tools):
            case = folder.name
            rt = folder / "rt"
            promoted = case in ("lod22", "buildings")
            count = 0 if case == "empty" else 2
            save(rt / "manifest.json", dict(
                entities={"Elm": {"children": ["stem", "crown"]}},
                solid_counts={"building": count + int(fault == "roster")},
                building_updates=["First"] if promoted and fault != "promotion" else [],
                object_count=6, faces=24,
            ))
            save(folder / "blend_check.json", {"max_vertex_m": 0})
            (rt / "meshes").mkdir()
            for obj in ("First", "Second", "Oak", "Elm"):
                changed = promoted and ((obj == "First" and fault != "stale_first") or
                                        (obj == "Oak" and fault == "mesh"))
                (rt / "meshes" / (obj + ".ply")).write_bytes(b"new" if changed else b"base")
            return folder

        def execute(cmd, **kwargs):
            if cmd[0] == tools.blender:
                if "--python-expr" in cmd:
                    Path(cmd[-1]).touch()
                    return CompletedProcess(cmd, 0)
                if fault == "stale_scale_report":
                    save(cmd[-1] / "blend_check.json", {})
                code = {"scale_status": 0, "other_status": 1}.get(fault, 4)
                error = "different error" if fault == "scale_reason" else "vertex displacement"
                return CompletedProcess(cmd, code, "", error)
            rt, report = cmd[-2:]
            if rt.name == "empty_family":
                self.assertEqual(load(rt / "manifest.json")["entities"]["Elm"]["children"], [])
                if fault == "stale_family_report":
                    save(report, {})
                code = 0 if fault == "empty_status" else 1
                error = "other failure" if fault == "empty_reason" else "inconsistent components"
                return CompletedProcess(cmd, code, "", error)
            case = rt.parent.name
            if case == "terrain":
                row = dict(passed=True, family_removal="N/A", objects=1, remaining=1, removed=[])
                row.update({"terrain_status": dict(passed=False),
                            "terrain_family": dict(family_removal="PASS"),
                            "terrain_removed": dict(removed=["Tree"]),
                            "terrain_remaining": dict(remaining=0)}.get(fault, {}))
            else:
                removed = "First" if case == "buildings" and fault != "building" else "Elm"
                row = dict(passed=True, welded=True, family_removal="PASS",
                           objects=6, remaining=5, removed=[removed])
                row.update({"welded_status": dict(passed=False), "welded_flag": dict(welded=False),
                            "family_status": dict(family_removal="N/A"),
                            "no_removal": dict(remaining=6, removed=[]),
                            "remaining": dict(remaining=4)}.get(fault, {}))
            save(report, row)
            return CompletedProcess(cmd, 0)

        with (TemporaryDirectory() as work, redirect_stdout(StringIO()),
              patch.object(check_welded, "publish", side_effect=publish),
              patch.object(check_welded.subprocess, "run", side_effect=execute)):
            check = check_welded.check_terrain_only if terrain_only else check_welded.check
            check(Path(work), tools)

    def test_well_formed_reader_reports(self):
        self.exercise()

    def test_terrain_scope_and_scale_rejections(self):
        for reason, faults in (
            ("terrain-only scope changed", ("terrain_status", "terrain_family", "terrain_removed",
                                            "terrain_remaining")),
            ("evidence-only scale drift accepted", ("scale_status", "other_status",
                                                   "scale_reason", "stale_scale_report")),
        ):
            for fault in faults:
                with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                    self.exercise(fault, terrain_only=True)

    def test_welded_removal_and_roster_rejections(self):
        for fault, reason in (
            ("welded_status", "welded smoke failed"), ("welded_flag", "welded smoke failed"),
            ("family_status", "no physical removal"), ("no_removal", "no physical removal"),
            ("remaining", "no physical removal"), ("building", "building ablation"),
            ("promotion", "incorrect promotion"), ("roster", "roster changed"),
            ("mesh", "unexpected mesh change: Oak"),
        ):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                self.exercise(fault)

    def test_updated_mesh_must_really_change(self):
        with self.assertRaisesRegex(ValueError, "unexpected mesh change: First"):
            self.exercise("stale_first")

    def test_empty_family_requires_specific_failure(self):
        for fault in ("empty_status", "empty_reason", "stale_family_report"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "empty family incorrectly"):
                self.exercise(fault)

    def test_semantic_links_both_hops_before_blender(self):
        link = Path.symlink_to
        for name in ("semantic.json", "masks"):
            for wrong_hop in ("floor", "final"):
                with self.subTest(name=name, hop=wrong_hop), TemporaryDirectory() as work:
                    job = Path(work) / "synthetic"
                    pilot, floor, final = job / "retain_pilot", job / "retain_floor", job / "retain"
                    other = job / "copy"

                    def swap(path, target, *args, **kwargs):
                        if path.name == name:
                            if path.parent == (floor if wrong_hop == "floor" else final):
                                original = pilot / name
                                (shutil.copytree if original.is_dir() else shutil.copyfile)(original, other)
                                target = other
                            elif path.parent == final:
                                # Keep the final link correct when testing only the floor.
                                target = pilot / name
                        return link(path, target, *args, **kwargs)

                    with (patch.object(Path, "symlink_to", swap),
                          patch.object(check_lod22.subprocess, "run",
                                       side_effect=AssertionError("unexpected launch")) as launch):
                        with self.assertRaisesRegex(ValueError, "synthetic handoff lost semantic provenance"):
                            check_lod22.checkpoint(job, Path(work) / "raw", "retain", "blender")
                        launch.assert_not_called()
                    self.assertEqual((floor / name).samefile(pilot / name), wrong_hop != "floor")
                    self.assertEqual((final / name).samefile(pilot / name), wrong_hop != "final")
