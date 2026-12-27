"""The new whole-scene stop must drive the existing survey path and bypass subject review."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import integrated
import runner
from scene_pipeline.lod22 import pipeline


class EntryTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.temp = Path(workspace.name)
        self.raw = self.temp / "images"
        self.raw.mkdir()
        self.jobs = self.temp / "jobs"
        self.args = [
            "--id",
            "synthetic",
            "--images",
            str(self.raw),
            "--batch",
            "batch",
            "--through",
            "lod22",
            "--lod22-work",
            str(self.temp / "private"),
            "--dest",
            str(self.temp / "out"),
            "--rt-python",
            sys.executable,
        ]

    def test_request_rejects_overlaps_and_single_subject(self):
        a = integrated.parser(whole_scene=True).parse_args(self.args)
        for options in [
            {"building": "first"},
            {"dest": self.raw},
            {"dest": self.jobs / "release"},
            {"dest": self.temp},
            {"lod22_work": a.dest / "private"},
            {"lod22_work": self.raw / "report"},
            {"rt_python": None},
            {"title": " "},
        ]:
            with (
                self.subTest(options=options),
                patch.multiple(a, **options),
                self.assertRaises(ValueError),
            ):
                pipeline.request(a, self.raw, self.jobs)
        self.assertFalse(a.lod22_work.exists())
        self.assertFalse(a.dest.exists())

    def test_existing_output_rejected_before_running(self):
        a = integrated.parser(whole_scene=True).parse_args(self.args)
        (a.dest / a.id).mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "new delivery"):
            pipeline.request(a, self.raw, self.jobs)

    def test_cold_dispatch(self):
        root = self.jobs / "synthetic/batch"
        stages = []

        def step(path, tag, cmd, targets):
            self.assertEqual(path, root)
            stages.append(tag)

        with (
            patch.object(sys, "argv", ["runner", *self.args]),
            patch.object(
                runner,
                "setup",
                return_value=(
                    root,
                    "pilot",
                    root.parent / "pilot",
                    self.raw,
                    root.parent / "floor",
                ),
            ),
            patch.object(runner, "revision", return_value={}),
            patch.object(runner.subprocess, "run") as launch,
            patch.object(runner.product, "step", side_effect=step),
            patch.object(runner, "verify_round") as verify,
            patch.object(
                runner.integrated, "finish", side_effect=AssertionError("subject reviewer")
            ),
            patch.object(pipeline, "BL", sys.executable),
            patch.object(pipeline, "finish") as finish,
        ):
            runner.main()
        launch.assert_called_once()
        cmd = launch.call_args.args[0]
        self.assertTrue(launch.call_args.kwargs["check"])
        self.assertEqual(cmd[cmd.index("--images") + 1], self.raw)
        self.assertEqual(cmd[cmd.index("--through") + 1], "coarse")
        self.assertEqual(stages, ["structure", "browse"])
        verify.assert_called_once_with(root)
        finish.assert_called_once()
        self.assertEqual(finish.call_args.args[0], root)
        self.assertEqual(finish.call_args.args[1].work, self.temp / "private")
