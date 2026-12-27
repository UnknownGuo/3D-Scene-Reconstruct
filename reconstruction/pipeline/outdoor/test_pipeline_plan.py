"""Public CLI and receipt contracts independent of scene data."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from coreio import sha
from scene_pipeline.contracts import MAP_INPUTS
from scene_pipeline.plan import PHASES, survey_plan
from scene_pipeline.receipts import CHAIN, TIMELINE, record_step
from scene_pipeline.revisions import package_hashes


class SurveyPlanTests(unittest.TestCase):
    def plan(self, through, subject=None):
        return survey_plan(
            source=Path("code"),
            python="py",
            segmentation_python="seg",
            key="demo",
            batch="batch",
            images=Path("raw survey"),
            subject=subject,
            through=through,
        )

    def test_every_cli_stop_is_the_expected_prefix(self):
        stages = self.plan("audit")
        self.assertEqual(
            [s.name for s in stages],
            "index intrinsics sparse dense semantics grid vote objects blender render edit freeze localize verify".split(),
        )
        for phase, count in zip(PHASES, (1, 3, 4, 10, 11, 14), strict=True):
            with self.subTest(phase=phase):
                self.assertEqual(self.plan(phase), stages[:count])
        self.assertEqual(stages[0].command[-1], Path("raw survey"))
        self.assertEqual(stages[1].command[-1], "--features")
        self.assertEqual(stages[4].command[0], "seg")
        self.assertEqual(stages[8].command[0], "bash")
        self.assertEqual(
            self.plan("refined", "building")[-1].command, (*stages[10].command, "building")
        )
        self.assertEqual(set(stages[6].outputs), {"map/" + f for f in MAP_INPUTS})
        self.assertEqual(len(stages[6].outputs), 7)

    def test_receipt_formats_keep_their_keys_and_check_artifacts(self):
        for layout, keys in [
            (CHAIN, {"inputs", "outputs", "step"}),
            (TIMELINE, {"call", "sha", "execution"}),
        ]:
            with self.subTest(layout=layout.folder), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                target = root / "artifact"
                execute = Mock(side_effect=lambda path: {"size": target.write_bytes(b"ok")})
                args = (
                    root,
                    "stage",
                    layout,
                    "signature",
                    lambda: [target.name],
                    execute,
                    "mismatch",
                )
                receipt, reused = record_step(*args)
                self.assertFalse(reused)
                self.assertEqual(set(receipt), keys)
                self.assertEqual(record_step(*args), (receipt, True))
                target.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    record_step(*args)
                execute.assert_called_once()

    def test_revision_binds_nested_sources_but_not_bytecode(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            directory = root / "scene_pipeline"
            directory.mkdir()
            (directory / "__init__.py").touch()
            module = directory / "lod1" / "surface.py"
            module.parent.mkdir()
            module.write_text("A = 1")
            before = package_hashes(root, sha)
            self.assertIn("scene_pipeline/lod1/surface.py", before)
            module.with_suffix(".pyc").touch()
            self.assertEqual(package_hashes(root, sha), before)
            module.write_text("A = 2")
            self.assertNotEqual(package_hashes(root, sha), before)
