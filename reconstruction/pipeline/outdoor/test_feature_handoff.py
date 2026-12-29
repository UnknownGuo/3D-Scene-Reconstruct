"""Managed sparse retries must preserve the physical calibration groups."""
import unittest
from pathlib import Path
from unittest.mock import patch

import cameragroups
import sfm
import workflow
from coreio import load, save, sha
from test_sfm_recovery import SparseFixture


class ManagedFeatures(SparseFixture, unittest.TestCase):
    def indexed(self, name, mixed=True):
        root = self.work / name
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        src = load(self.seed / "source.json")
        if mixed:
            for i, row in enumerate(src["files"]):
                row["camera"] = i % 2
            src["digest"] = sfm.fingerprint(src["files"])
        return root, src

    def test_resume_after_preflight_loss_preserves_model_and_outer_receipt(self):
        # Use the real chain, index checks, SQLite database, solver and both receipts.
        # Substitute the process boundary to interrupt precisely before the first match.
        for case in ("lost", "intact", "single"):
            mixed = case != "single"
            root, src = self.indexed(case, mixed)
            steps = []

            def execute(cmd, *args):
                if Path(cmd[1]).name == "sfm.py":
                    steps.append("sparse")
                    if steps.count("sparse") == 1:
                        raise InterruptedError("after intrinsics")
                    sfm.extract(root, src)
                elif "--features" in cmd:
                    steps.append("intrinsics")
                    cameragroups.prepare(root, src)
                else:
                    steps.append("index")
                    save(root / "source.json", src)
                return {"exit": 0}

            def run():
                workflow.pipeline(root, "test", case, self.images, "sparse", None)

            with self.subTest(case=case), patch.object(workflow, "dependency", return_value={}), \
                    patch.object(workflow, "safe_run", side_effect=execute):
                with self.assertRaisesRegex(InterruptedError, "after intrinsics"):
                    run()
                receipt = root / "features.json"
                self.assertEqual(receipt.exists(), mixed)
                self.assertFalse((root / "matches.json").exists())
                preflight = root / "receipts/intrinsics.json"
                signed = sha(preflight)
                if mixed:
                    prior_db, prior_receipt = sha(root / "matches.db"), sha(receipt)
                if case == "lost":
                    receipt.unlink()
                run()
                after = self.snapshot(root)
                run()
                self.assertEqual(self.snapshot(root), after)
                self.assertEqual(steps, ["index", "intrinsics", "sparse", "sparse"])
                self.assertEqual(sha(preflight), signed)
                record = load(receipt)
                self.assertEqual(record["camera"], "grouped" if mixed else str(sfm.pc.CameraMode.SINGLE))
                if case == "intact":
                    self.assertEqual(sha(receipt), prior_receipt)
                archived = [sha(p) for p in root.glob(".unsigned-features-*/matches.db")]
                self.assertEqual(archived, [prior_db] if case == "lost" else [])
                model = sfm.extract(root, src)
                self.assertEqual(model.num_reg_images(), self.count)
                self.assertEqual(model.num_cameras(), 2 if mixed else 1)
                cameras, frames, digest = cameragroups.feature_tables(root / "matches.db")
                self.assertEqual(record["feature_data"], digest)
                self.assertEqual(record["frames"], frames)
                self.assertEqual({im.name: im.camera_id for im in model.images.values()},
                                 {name: data[0] for name, data in cameras.items()})
                if mixed:
                    for row in src["files"]:
                        self.assertEqual(cameras[row["name"]][0], record["group_to_camera"][str(row["camera"])])
                outputs = load(root / "receipts/sparse.json")["outputs"]
                self.assertEqual(outputs["features.json"], sha(receipt))
                self.assertEqual(outputs["matches.db"], sha(root / "matches.db"))

    def test_managed_retry_cannot_adopt_standalone_per_image_features(self):
        root, src = self.indexed("standalone")
        save(root / "source.json", src)
        with patch.object(sfm.pc, "match_exhaustive", side_effect=InterruptedError("matching")) as match:
            for _ in range(2):
                with self.assertRaisesRegex(InterruptedError, "matching"):
                    sfm.extract(root, src)
            self.assertEqual(match.call_count, 2)
        self.assertEqual(load(root / "features.json")["camera"], str(sfm.pc.CameraMode.PER_IMAGE))
        self.assertEqual(len({v[0] for v in cameragroups.feature_tables(root / "matches.db")[0].values()}),
                         self.count)
        for marker in ("workflow.json", "receipts/intrinsics.json"):
            path = root / marker
            path.parent.mkdir(exist_ok=True)
            save(path, {"source": src["digest"]})
            before = self.snapshot(root)
            with self.subTest(marker=marker), patch.object(sfm.pc, "extract_features") as writer, \
                    patch.object(sfm.pc, "match_exhaustive", side_effect=AssertionError("wrong group")) as match:
                with self.assertRaisesRegex(ValueError, "managed intrinsics"):
                    sfm.extract(root, src)
                writer.assert_not_called()
                match.assert_not_called()
                self.assertEqual(before, self.snapshot(root))
            path.unlink()
