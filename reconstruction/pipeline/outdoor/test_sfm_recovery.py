"""Interrupt the native sparse job between publications. No external images."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sfm
import workflow
from coreio import fingerprint, load, save, sha
from test_gap_solver import survey


class SparseRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        sample = cls.folder / "survey"
        sample.mkdir()
        survey(sample)
        cls.seed = cls.folder / "complete"
        cls.seed.mkdir()
        cls.images = sample / "photos"
        (cls.seed / "photos").symlink_to(cls.images)
        cls.src = load(sample / "source.json")
        for row in cls.src["files"]:
            row["rel_path"] = row["name"]
        cls.src.update(digest=fingerprint(cls.src["files"]), root=str(cls.images),
                       origin={"source": "synthetic"})
        save(cls.seed / "source.json", cls.src)
        cls.count = len(cls.src["files"])
        cls.model = sfm.extract(cls.seed, cls.src)
        stages = workflow.survey_plan(source=Path("."), python="python", segmentation_python="python",
            key="synthetic", batch="resume", images=cls.images, subject=None, through="sparse")
        cls.outputs = next(stage.outputs for stage in stages if stage.name == "sparse")

    def setUp(self):
        self.assertEqual(self.model.num_reg_images(), self.count)
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.folder)))
        self.root = self.clone("initial")
        self.outer = self.root / "receipts/sparse.json"

    def clone(self, name):
        return shutil.copytree(self.seed, self.work / name, symlinks=True)

    def stage(self, root):
        def run(logfile):
            self.assertEqual(sfm.extract(root, self.src).num_reg_images(), self.count)
            return {"exit": 0}

        return workflow.record_step(root, "sparse", workflow.CHAIN, self.src["digest"],
            lambda: workflow.stage_outputs(root, "sparse", self.outputs), run,
            "changed sparse results", command=True)[1]

    def snapshot(self, root):
        return {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}

    def test_complete_inner_job_can_publish_then_reuse_without_native_writes(self):
        root = self.root
        before = self.snapshot(root)
        with patch.object(sfm.pc, "extract_features") as features, \
                patch.object(sfm.pc, "match_exhaustive") as matches, \
                patch.object(sfm.pc, "incremental_mapping") as mapper:
            self.assertFalse(self.stage(root))
            self.assertTrue(self.stage(root))
            self.assertEqual(sfm.extract(root, self.src).num_reg_images(), self.count)
            features.assert_not_called()
            matches.assert_not_called()
            mapper.assert_not_called()
        after = self.snapshot(root)
        self.assertEqual(after.pop("receipts/sparse.json"), sha(self.outer))
        self.assertEqual(after, before)

    def test_missing_features_never_reopen_a_signed_database_for_writing(self):
        for state in ("matched", "mapped", "published"):
            root = self.clone(state)
            if state == "matched":
                (root / "models.json").unlink()
                shutil.rmtree(root / "sparse")
            elif state == "published":
                self.assertFalse(self.stage(root))
            (root / "features.json").unlink()
            before = self.snapshot(root)
            damaged = root
            for route in ("direct", "stage"):
                root = shutil.copytree(damaged, self.work / (state + route), symlinks=True)
                for attempt in range(2):
                    with self.subTest(state=state, route=route, attempt=attempt), \
                            patch.object(sfm.pc, "extract_features", wraps=sfm.pc.extract_features) as write:
                        try:
                            with self.assertRaises(ValueError):
                                self.stage(root) if route == "stage" else sfm.extract(root, self.src)
                        finally:
                            self.assertEqual(sha(root / "matches.db"), before["matches.db"])
                            self.assertEqual(self.snapshot(root), before)
                            write.assert_not_called()

    def test_interrupted_unsigned_feature_extraction_can_resume(self):
        root = self.work / "interrupted"
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        save(root / "source.json", self.src)
        native = sfm.pc.extract_features

        def interrupted(*args, **kwargs):
            native(*args, **kwargs)
            raise InterruptedError("before feature receipt")

        with patch.object(sfm.pc, "extract_features", side_effect=interrupted):
            with self.assertRaisesRegex(InterruptedError, "feature receipt"):
                self.stage(root)
        self.assertTrue((root / "matches.db").is_file())
        for rel in ("features.json", "matches.json", "models.json", "receipts/sparse.json"):
            self.assertFalse((root / rel).exists())
        self.assertFalse(self.stage(root))
        self.assertTrue(self.stage(root))
        self.assertEqual(sha(root / "matches.db"), load(root / "matches.json")["database"])


    def test_unreadable_receipts_and_lost_predecessors_do_not_enable_extraction(self):
        for state in ("link", "empty", "directory", "model_only", "outer_only"):
            root = self.clone(state)
            feature = root / "features.json"
            if state == "outer_only":
                self.assertFalse(self.stage(root))
                (root / "models.json").unlink()
                shutil.rmtree(root / "sparse")
            feature.unlink()
            if state == "link":
                feature.symlink_to(self.seed / "features.json")
            elif state == "directory":
                feature.mkdir()
            elif state == "empty":
                save(feature, [])
            else:
                (root / "matches.json").unlink()
            before = self.snapshot(root)
            with self.subTest(state=state), patch.object(sfm.pc, "extract_features") as write:
                with self.assertRaises(ValueError):
                    sfm.extract(root, self.src)
                write.assert_not_called()
                self.assertEqual(self.snapshot(root), before)

    def test_mixed_intrinsics_preflight_cannot_rewrite_matches(self):
        import runpy
        main = runpy.run_path(str(sfm.X / "preflight.py"))["main"]

        root = self.work / "mixed"
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        self.src = load(self.seed / "source.json")
        for i, row in enumerate(self.src["files"]):
            row["camera"] = i % 2
        self.src["digest"] = fingerprint(self.src["files"])
        save(root / "source.json", self.src)

        def preflight_groups(batch):
            args = ["preflight.py", "test", "resume", str(self.images), "--features"]
            with patch.dict(main.__globals__, path_for=lambda *_: batch), patch("sys.argv", args):
                main()

        preflight_groups(root)
        self.assertEqual(len(load(root / "features.json")["group_to_camera"]), 2)
        self.assertEqual(sfm.extract(root, self.src).num_reg_images(), self.count)
        preflight_groups(root)
        for publish in (False, True):
            batch = shutil.copytree(root, self.work / str(publish), symlinks=True)
            if publish:
                self.assertFalse(self.stage(batch))
            (batch / "features.json").unlink()
            before = self.snapshot(batch)
            with self.subTest(outer=publish):
                try:
                    with self.assertRaises(ValueError):
                        preflight_groups(batch)
                finally:
                    self.assertEqual(sha(batch / "matches.db"), before["matches.db"])
                    self.assertEqual(self.snapshot(batch), before)

    def test_feature_writer_does_not_follow_another_batch_database(self):
        for alias in ("hard", "symbolic", "broken", "directory"):
            root = self.work / alias
            root.mkdir()
            db = root / "matches.db"
            target = self.root / "matches.db"
            if alias == "hard":
                db.hardlink_to(target)
            elif alias == "directory":
                db.mkdir()
            else:
                db.symlink_to(target if alias == "symbolic" else root / "missing")
            with self.subTest(alias=alias), patch.object(sfm.pc, "extract_features") as write:
                with self.assertRaises(ValueError):
                    sfm.extract(root, self.src)
                write.assert_not_called()

    def test_matching_cannot_write_through_feature_batch_aliases(self):
        import cameragroups

        for kind in ("match", "grouped"):
            for link in ("hard", "symbolic"):
                owner = self.clone(kind + link)
                root = self.work / ("other-" + kind + link)
                root.mkdir()
                (root / "photos").symlink_to(self.images)
                db = root / "matches.db"
                target = owner / "matches.db"
                if link == "hard":
                    db.hardlink_to(target)
                else:
                    db.symlink_to(target)
                if kind == "match":
                    shutil.copyfile(owner / "features.json", root / "features.json")
                before = self.snapshot(owner)
                with self.subTest(route=kind, link=link), \
                        patch.object(sfm.pc, "match_exhaustive", wraps=sfm.pc.match_exhaustive) as match, \
                        patch.object(sfm.pc, "extract_features", wraps=sfm.pc.extract_features) as extract:
                    try:
                        with self.assertRaises(ValueError):
                            if kind == "match":
                                sfm.extract(root, self.src)
                            else:
                                cameragroups.grouped(db, root / "photos", self.src["files"])
                    finally:
                        self.assertEqual(self.snapshot(owner), before)
                        match.assert_not_called()
                        extract.assert_not_called()
