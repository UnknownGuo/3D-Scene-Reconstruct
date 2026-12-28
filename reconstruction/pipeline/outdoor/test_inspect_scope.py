"""Check an isolated inspection install, then promote its receipts in the same batch."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ingest
import integrated
import product
import runner
import test_surveys
from test_job_fixtures import matched_db
import workflow
from coreio import P, X, load, save, sha


class InspectionScope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)
        self.survey = test_surveys.SurveyTests()
        self.survey.setUp()
        self.addCleanup(self.survey.tearDown)
        for i in range(8):
            self.survey.jpg(i)
        self.raw = self.survey.source

    def test_inspect_with_only_index_and_height_check_installed(self):
        # No assets, releases, camera grouping, geometry code or vision deployment.
        deploy = self.temp / "outdoor"
        paths = (
            "runtime.sh run_outdoor.sh runner.py outdoor.sh integrated.py reference_audit.py "
            "survey.sh product.py reconstruct.sh workflow.py coreio.py lock_scene.py "
            "preflight.py ingest.py scene_pipeline/__init__.py scene_pipeline/contracts.py "
            "scene_pipeline/plan.py scene_pipeline/receipts.py scene_pipeline/revisions.py "
            "scene_pipeline/rounds.py"
        ).split()
        for name in paths:
            target = deploy / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(X / name, target)
        (self.temp / "src").mkdir()
        shutil.copyfile(P / "src/dji_meta.py", self.temp / "src/dji_meta.py")

        def invoke(goal):
            return subprocess.run(
                ["bash", deploy / "run_outdoor.sh", "--id", "sample", "--batch", "job",
                 "--images", self.raw, "--through", goal],
                cwd=self.temp, env=dict(os.environ, RECON_PYTHON=sys.executable),
                capture_output=True, text=True, timeout=90,
            )

        run = invoke("inspect")
        self.assertEqual(run.returncode, 0, run.stderr)
        pilot = deploy / "jobs/sample/job_pilot"
        instance = deploy / "jobs/sample/job/instance.json"
        self.assertEqual(load(pilot / "source.json")["counts"], {"model": 8})
        self.assertTrue((pilot / "diagnostics/origin.json").is_file())
        before = (sha(instance), sha(pilot / "receipts/index.json"))
        pin = deploy / "models/Qwen3-VL-4B-Instruct/PINNED.json"
        save(pin, {"changed": True})
        run = invoke("inspect")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("reused index", run.stdout)
        self.assertEqual(before, (sha(instance), sha(pilot / "receipts/index.json")))
        # Stub files only for the extra hashes in a full deployment. No private
        # model, vehicle, viewer or release bytes are read or copied.
        pin.unlink()

        def placeholder(path):
            target = self.temp / path.relative_to(P)
            if not target.exists() and target != pin:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            return "synthetic"

        with (
            patch.object(workflow, "sha", placeholder),
            patch.object(product, "sha", placeholder),
            patch.object(integrated, "sha", placeholder),
            patch.object(runner, "sha", placeholder),
        ):
            runner.revision()
        run = invoke("refined")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("PINNED.json", run.stderr)
        self.assertEqual(sha(instance), before[0])
        with (deploy / "ingest.py").open("a") as f:
            f.write("\n# changed indexer\n")
        self.assertNotEqual(invoke("inspect").returncode, 0)

    def test_runner_upgrades_once_and_pins_full_revision(self):
        root = self.temp / "job"
        args = ["runner", "--id", "sample", "--batch", "job", "--images", str(self.raw)]

        def invoke(goal):
            with patch.object(sys, "argv", [*args, "--through", goal]):
                runner.main()

        with (
            patch.object(runner, "setup", return_value=(
                root, "pilot", self.temp / "pilot", self.raw, self.temp / "floor")),
            patch.object(runner, "revision", return_value={"production": "one"}) as revision,
            patch.object(runner.subprocess, "run") as launch,
        ):
            invoke("inspect")
            revision.assert_not_called()
            instance = root / "instance.json"
            before = sha(instance)
            save(root / "freeze.json", {})
            with self.assertRaises(ValueError):
                invoke("sparse")
            self.assertEqual(sha(instance), before)
            (root / "freeze.json").unlink()
            invoke("sparse")
            self.assertEqual(load(instance)["revision"], {"production": "one"})
            invoke("inspect")
            self.assertEqual(load(instance)["revision"], {"production": "one"})
            revision.return_value = {"production": "two"}
            with self.assertRaises(ValueError):
                invoke("sparse")
            self.assertEqual(launch.call_count, 3)

    def test_pilot_reuses_index_and_binds_later_receipts_to_full_revision(self):
        root = self.temp / "pilot"
        root.mkdir()

        def invoke(goal):
            workflow.pipeline(root, "sample", "pilot", self.raw, goal, None)

        def execute(cmd, *args):
            if Path(cmd[1]).name == "sfm.py":
                matched_db(root)
                for name in ("features.json", "models.json"):
                    save(root / name, {"synthetic": name})
            elif "--features" not in cmd:
                ingest.stage("sample", self.raw, root)
            return {"exit": 0}

        with (
            patch.object(workflow, "dependency", return_value={"production": "one"}) as full,
            patch.object(workflow, "safe_run", side_effect=execute) as launch,
        ):
            invoke("inspect")
            full.assert_not_called()
            index = root / "receipts/index.json"
            before = sha(index)
            job_path = root / "workflow.json"
            inspected = sha(job_path)
            source = root / "source.json"
            original = source.read_bytes()
            save(source, {"changed": True})
            with self.assertRaisesRegex(ValueError, "changed index results"):
                invoke("sparse")
            self.assertEqual(sha(job_path), inspected)
            source.write_bytes(original)
            invoke("sparse")
            self.assertEqual(sha(index), before)
            self.assertEqual(launch.call_count, 3)
            invoke("sparse")
            self.assertEqual(launch.call_count, 3)
            full.return_value = {"production": "two"}
            with self.assertRaises(ValueError):
                invoke("sparse")
            # A changed production spec cannot authorize prior downstream receipts.
            job = load(root / "workflow.json")
            job["spec"]["inputs"] = full.return_value
            save(root / "workflow.json", job)
            with self.assertRaisesRegex(ValueError, "changed intrinsics results"):
                invoke("sparse")
            self.assertEqual(launch.call_count, 3)

    def test_malformed_workflow_cannot_be_promoted(self):
        root = self.temp / "pilot"
        root.mkdir()
        save(root / "workflow.json", {"spec": None})
        with patch.object(workflow, "safe_run") as execute:
            with self.assertRaises(ValueError):
                workflow.pipeline(root, "sample", "pilot", self.raw, "inspect", None)
            execute.assert_not_called()
