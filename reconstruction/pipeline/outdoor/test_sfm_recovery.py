"""Interrupt the native sparse job between publications. No external images."""
import contextlib
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sfm
import workflow
from coreio import fingerprint, load, save, sha
from test_gap_solver import survey


class SparseFixture:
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


class SparseRecovery(SparseFixture, unittest.TestCase):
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

    def change_pair(self, root):
        with contextlib.closing(sqlite3.connect(root / "matches.db")) as db, db:
            row = db.execute("SELECT pair_id FROM two_view_geometries "
                             "WHERE rows>=15 ORDER BY rows DESC LIMIT 1").fetchone()
            db.execute("UPDATE two_view_geometries SET rows=0,data=X'' WHERE pair_id=?", row)
            count, = db.execute("SELECT count(*) FROM two_view_geometries WHERE rows>=15").fetchone()
        self.assertEqual(count + 1, load(root / "matches.json")["verified15"])
        return count

    def test_missing_match_receipt_cannot_reissue_old_model(self):
        for state in ("intact_db", "changed_db", "outer_only", "orphan_files", "empty_model_dir"):
            root = self.clone(state)
            if state == "changed_db":
                self.change_pair(root)
                with self.assertRaisesRegex(ValueError, "match database changed"):
                    self.stage(root)
            if state == "outer_only":
                self.assertFalse(self.stage(root))
                (root / "models.json").unlink()
                shutil.rmtree(root / "sparse")
            if state == "orphan_files":
                (root / "models.json").unlink()
            if state == "empty_model_dir":
                shutil.rmtree(root / "sparse")
            (root / "matches.json").unlink()
            before = self.snapshot(root)
            with self.subTest(state=state), \
                    patch.object(sfm.pc, "match_exhaustive", wraps=sfm.pc.match_exhaustive) as match, \
                    patch.object(sfm.pc, "incremental_mapping") as mapper:
                for run in (self.stage, lambda p: sfm.extract(p, self.src), self.stage):
                    with self.assertRaises(ValueError):
                        run(root)
                    self.assertEqual(self.snapshot(root), before)
                match.assert_not_called()
                mapper.assert_not_called()

    def test_valid_but_different_matching_does_not_authorize_old_model(self):
        for field in ("database", "match_receipt", "features"):
            root = self.clone(field)
            if field == "features":
                save(root / "features.json", dict(load(root / "features.json"), sec=0))
            else:
                receipt = load(root / "matches.json")
                if field == "database":
                    receipt.update(verified15=self.change_pair(root), database=sha(root / "matches.db"))
                else:
                    receipt.update(sec=0)
                save(root / "matches.json", receipt)
                sfm.verify_matches(root, self.src["digest"], receipt)
            before = self.snapshot(root)
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    sfm.extract(root, self.src)
                with self.assertRaises(ValueError):
                    self.stage(root)
                self.assertEqual(self.snapshot(root), before)

    def test_genuine_interruption_after_native_matching_and_during_mapping(self):
        root = self.work / "resume"
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        save(root / "source.json", self.src)
        match = sfm.pc.match_exhaustive

        def lost_receipt(*args, **kwargs):
            match(*args, **kwargs)
            raise InterruptedError("after native matching")

        with patch.object(sfm.pc, "match_exhaustive", side_effect=lost_receipt):
            with self.assertRaisesRegex(InterruptedError, "native matching"):
                self.stage(root)
        self.assertTrue((root / "features.json").is_file())
        self.assertFalse((root / "matches.json").exists())
        with patch.object(sfm.pc, "incremental_mapping", side_effect=InterruptedError("mapper")):
            with self.assertRaisesRegex(InterruptedError, "mapper"):
                self.stage(root)
        self.assertFalse((root / "models.json").exists())
        self.assertFalse((root / "receipts/sparse.json").exists())
        identities = {name: sha(root / name) for name in ("features.json", "matches.json", "matches.db")}
        with patch.object(sfm.pc, "match_exhaustive") as rematch:
            self.assertFalse(self.stage(root))
            self.assertTrue(self.stage(root))
            rematch.assert_not_called()
        self.assertEqual(identities, {name: sha(root / name) for name in identities})

    def test_dangling_publication_and_orphan_model_block_native_writers(self):
        for state in ("dangling", "aligned", "nonempty", "sparse_link", "no_db"):
            root = self.clone(state)
            (root / "models.json").unlink()
            (root / "matches.json").unlink()
            if state != "nonempty":
                shutil.rmtree(root / "sparse")
            if state == "dangling":
                (root / "features.json").unlink()
                (root / "receipts").mkdir()
                (root / "receipts/sparse.json").symlink_to("missing")
            elif state == "aligned":
                save(root / "alignment.json", {"model_sha": sha(self.seed / "models.json")})
            elif state == "sparse_link":
                (root / "sparse").symlink_to(self.work / "missing")
            elif state == "no_db":
                (root / "matches.db").unlink()
            before = self.snapshot(root)
            with self.subTest(state=state), patch.object(sfm.pc, "match_exhaustive") as match, \
                    patch.object(sfm.pc, "extract_features") as features, \
                    patch.object(sfm.pc, "incremental_mapping") as mapper:
                with self.assertRaises(ValueError):
                    sfm.extract(root, self.src)
                features.assert_not_called()
                match.assert_not_called()
                mapper.assert_not_called()
                self.assertEqual(self.snapshot(root), before)

    def test_published_without_inner_model_never_invokes_mapper(self):
        self.assertFalse(self.stage(self.root))
        (self.root / "models.json").unlink()
        before = self.snapshot(self.root)
        with patch.object(sfm.pc, "incremental_mapping") as mapper, self.assertRaises(ValueError):
            sfm.extract(self.root, self.src)
        mapper.assert_not_called()
        self.assertEqual(self.snapshot(self.root), before)

    def test_feature_receipt_drift_during_matching_prevents_match_publication(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        for name in ("matches.json", "models.json"):
            (root / name).unlink()

        def drift(*args, **kwargs):
            save(root / "features.json", dict(load(root / "features.json"), sec=-1))

        with patch.object(sfm.pc, "match_exhaustive", side_effect=drift), \
                patch.object(sfm.pc, "incremental_mapping") as mapper:
            with self.assertRaisesRegex(ValueError, "feature"):
                sfm.extract(root, self.src)
            mapper.assert_not_called()
        self.assertFalse((root / "matches.json").exists())
        self.assertFalse((root / "models.json").exists())

    def test_writer_rejects_a_linked_batch_directory(self):
        owner = self.work / "owner"
        owner.mkdir()
        alias = self.work / "alias"
        alias.symlink_to(owner)
        with patch.object(sfm.pc, "extract_features") as extract:
            with self.assertRaisesRegex(ValueError, "unsafe writable"):
                sfm.extract(alias, self.src)
            extract.assert_not_called()
        self.assertEqual(list(owner.iterdir()), [])

    def test_empty_sparse_folder_allows_an_unsigned_matching_retry(self):
        root = self.root
        for name in ("matches.json", "models.json"):
            (root / name).unlink()
        shutil.rmtree(root / "sparse")
        (root / "sparse").mkdir()
        with patch.object(sfm.pc, "incremental_mapping", side_effect=InterruptedError("mapping")):
            with self.assertRaisesRegex(InterruptedError, "mapping"):
                sfm.extract(root, self.src)
        self.assertEqual(load(root / "matches.json")["database"], sha(root / "matches.db"))
        self.assertFalse((root / "models.json").exists())

    def test_same_value_float_written_by_real_mapper_cannot_publish_inner_model(self):
        root = self.root
        shutil.rmtree(root / "sparse")
        (root / "models.json").unlink()
        before = sha(root / "matches.db")
        native = sfm.pc.incremental_mapping

        def drift(*args, **kwargs):
            models = native(*args, **kwargs)
            self.assertEqual(max(m.num_reg_images() for m in models.values()), self.count)
            path = root / "matches.json"
            record = load(path)
            save(path, dict(record, tested=float(record["tested"])))
            return models

        with patch.object(sfm.pc, "incremental_mapping", side_effect=drift):
            with self.assertRaisesRegex(ValueError, "match"):
                self.stage(root)
        self.assertFalse((root / "models.json").exists())
        self.assertFalse(self.outer.exists())
        self.assertEqual(sha(root / "matches.db"), before)
        with self.assertRaises(ValueError):
            sfm.extract(root, self.src)

    def fresh_source(self, name, mixed):
        root = self.work / name
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        self.src = load(self.seed / "source.json")
        if mixed:
            for i, row in enumerate(self.src["files"]):
                row["camera"] = i % 2
            self.src["digest"] = fingerprint(self.src["files"])
        save(root / "source.json", self.src)
        return root

    def camera_ids(self, root):
        with contextlib.closing(sqlite3.connect((root / "matches.db").as_uri()
                                                + "?mode=ro&immutable=1", uri=True)) as c:
            return dict(c.execute("SELECT name,camera_id FROM images JOIN keypoints USING(image_id)"))

    def partial_features(self, root, prepare):
        native = sfm.pc.extract_features
        selected = [r["name"] for r in self.src["files"] if not r["camera"]][:3]

        def partial(db, photos, **kwargs):
            # Stop after a strict subset of real feature rows, not after a complete batch.
            native(db, photos, **dict(kwargs, image_names=selected))
            raise InterruptedError("during first camera")

        with patch.object(sfm.pc, "extract_features", side_effect=partial):
            with self.assertRaisesRegex(InterruptedError, "during first camera"):
                prepare(root, self.src)
        self.assertEqual(set(self.camera_ids(root)), set(selected))
        for rel in ("features.json", "matches.json", "models.json", "receipts/sparse.json"):
            self.assertFalse((root / rel).exists())
        return sha(root / "matches.db")

    def test_mid_camera_restart_has_one_camera_per_physical_group(self):
        import cameragroups

        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                root = self.fresh_source("mid-" + str(mixed), mixed)
                prepare = cameragroups.prepare if mixed else sfm.extract
                before = self.partial_features(root, prepare)
                if mixed:
                    prepare(root, self.src)
                self.assertFalse(self.stage(root))
                self.assertTrue(self.stage(root))
                groups = self.camera_ids(root)
                model = sfm.extract(root, self.src)
                record = load(root / "features.json")
                self.assertEqual(len(groups), self.count)
                self.assertEqual(set(groups), set(record["frames"]))
                self.assertEqual(model.num_reg_images(), self.count)
                self.assertEqual(model.num_cameras(), 2 if mixed else 1)
                self.assertEqual(len(set(groups.values())), model.num_cameras())
                self.assertEqual(record["camera"], "grouped" if mixed else str(sfm.pc.CameraMode.SINGLE))
                by_name = {im.name: im.camera_id for im in model.images.values()}
                self.assertEqual(by_name, groups)
                if mixed:
                    for row in self.src["files"]:
                        self.assertEqual(groups[row["name"]], record["group_to_camera"][str(row["camera"])])
                self.assertEqual([sha(f) for f in root.glob(".unsigned-features-*/matches.db")], [before])
                self.assertEqual(sha(root / "matches.db"), load(root / "matches.json")["database"])

    def test_partial_retry_preserves_previous_files_and_survives_another_interruption(self):
        root = self.fresh_source("repeat-partial", False)
        first = self.partial_features(root, sfm.extract)
        # A partial native write can leave a WAL/SHM or a rollback journal.
        # No part of this untrusted family may be used by a new writer.
        for suffix in ("-wal", "-shm", "-journal"):
            (root / ("matches.db" + suffix)).write_bytes(suffix.encode())
        native = sfm.pc.extract_features

        def again(db, photos, **kwargs):
            self.assertFalse(list(root.glob("matches.db*")))
            native(db, photos, **dict(kwargs, image_names=[self.src["files"][0]["name"]]))
            raise InterruptedError("partial retry")

        with patch.object(sfm.pc, "extract_features", side_effect=again), \
                self.assertRaisesRegex(InterruptedError, "partial retry"):
            self.stage(root)
        prior, = root.glob(".unsigned-features-*")
        self.assertEqual(sha(prior / "matches.db"), first)
        for suffix in ("-wal", "-shm", "-journal"):
            self.assertEqual((prior / ("matches.db" + suffix)).read_bytes(), suffix.encode())
        self.assertFalse((root / "features.json").exists())
        self.assertFalse(self.stage(root))
        self.assertTrue(self.stage(root))
        self.assertEqual(len(set(self.camera_ids(root).values())), 1)
        self.assertEqual(len(list(root.glob(".unsigned-features-*"))), 2)

    def test_divided_camera_and_incomplete_extraction_never_publish_features(self):
        native = sfm.pc.extract_features
        names = [t["name"] for t in self.src["files"]]

        def damaged(db, photos, **kwargs):
            if case == "dimensions":
                native(db, photos, **kwargs)
                return
            native(db, photos, **dict(kwargs, image_names=names[:3]))
            if case == "split":
                native(db, photos, **dict(kwargs, image_names=names[3:]))

        for case in ("split", "incomplete", "dimensions"):
            root = self.fresh_source(case, False)
            if case == "dimensions":
                self.src["files"][0]["w"] += 1
                self.src["digest"] = fingerprint(self.src["files"])
                save(root / "source.json", self.src)
            with self.subTest(case=case), patch.object(sfm.pc, "extract_features", side_effect=damaged), \
                    patch.object(sfm.pc, "match_exhaustive") as matcher:
                with self.assertRaisesRegex(ValueError, "intrinsics|features|dimensions"):
                    self.stage(root)
                matcher.assert_not_called()
                self.assertFalse((root / "features.json").exists())
                self.assertFalse((root / "receipts/sparse.json").exists())

    def test_direct_mixed_batch_keeps_per_image_mode_and_protects_issued_features(self):
        import cameragroups

        root = self.fresh_source("direct-mixed", True)
        with patch.object(sfm.pc, "match_exhaustive", side_effect=InterruptedError("matching")), \
                self.assertRaisesRegex(InterruptedError, "matching"):
            sfm.extract(root, self.src)
        self.assertEqual(load(root / "features.json")["camera"], str(sfm.pc.CameraMode.PER_IMAGE))
        self.assertEqual(len(set(self.camera_ids(root).values())), self.count)
        before = self.snapshot(root)
        with patch.object(sfm.pc, "extract_features") as writer:
            with self.assertRaisesRegex(ValueError, "feature receipt"):
                cameragroups.grouped(root / "matches.db", root / "photos", self.src["files"])
            writer.assert_not_called()
        self.assertEqual(self.snapshot(root), before)

    def test_group_assignment_rejects_collapsed_swapped_and_missing_frames(self):
        import cameragroups

        seq = self.src["files"]
        names = [t["name"] for t in seq]
        groups = {0: names[::2], 1: names[1::2]}
        db = self.root / "matches.db"
        with self.assertRaisesRegex(ValueError, "intrinsics group collision"):
            cameragroups.check_groups(db, seq, groups)
        with contextlib.closing(sqlite3.connect(db)) as c, c:
            c.execute("INSERT INTO cameras(model,width,height,params,prior_focal_length) "
                      "SELECT model,width,height,params,prior_focal_length FROM cameras")
            # Two distinct IDs, but only a single frame carries the new ID.
            c.execute("UPDATE images SET camera_id=(SELECT max(camera_id) FROM cameras) "
                      "WHERE name=?", (names[0],))
        with self.assertRaisesRegex(ValueError, "intrinsics group collision"):
            cameragroups.check_groups(db, seq, groups)
        with contextlib.closing(sqlite3.connect(db)) as c, c:
            c.execute("DELETE FROM keypoints WHERE image_id=(SELECT min(image_id) FROM images)")
        with self.assertRaisesRegex(ValueError, "incomplete features"):
            cameragroups.check_groups(db, seq, groups)

    def test_matching_retry_keeps_committed_local_wal_with_issued_features(self):
        import subprocess
        import sys

        root = self.root
        for name in ("matches.json", "models.json"):
            (root / name).unlink()
        shutil.rmtree(root / "sparse")
        identity = sha(root / "features.json")
        # Simulate a matching process exiting without closing the connection.
        # The committed, test-only marker must survive the native retry.
        db = root / "matches.db"
        marker = 37
        subprocess.run([sys.executable, "-c",
                        "import os, sqlite3, sys\n"
                        "c = sqlite3.connect(sys.argv[1])\n"
                        "c.execute('PRAGMA journal_mode=WAL').fetchone()\n"
                        "c.execute('PRAGMA wal_autocheckpoint=0')\n"
                        "c.execute('CREATE TABLE retry_witness(value INTEGER)')\n"
                        "c.execute('INSERT INTO retry_witness VALUES (?)', (int(sys.argv[2]),))\n"
                        "c.commit()\n"
                        "os._exit(0)\n", str(db), str(marker)], check=True)
        self.assertGreater((root / "matches.db-wal").stat().st_size, 0)
        with patch.object(sfm.pc, "extract_features") as extract, \
                patch.object(sfm.pc, "incremental_mapping", side_effect=InterruptedError("mapper")):
            with self.assertRaisesRegex(InterruptedError, "mapper"):
                self.stage(root)
            extract.assert_not_called()
        with contextlib.closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as c:
            self.assertEqual(c.execute("SELECT value FROM retry_witness").fetchone(), (marker,))
        self.assertEqual(sha(root / "features.json"), identity)
        self.assertEqual(sha(db), load(root / "matches.json")["database"])
        self.assertFalse(list(root.glob(".unsigned-features-*")))

    def test_receipt_publication_does_not_follow_an_old_pid_temp_file(self):
        import os

        for link in ("regular", "soft", "hard"):
            owner = self.clone("signed-" + link)
            target = owner / "matches.db"
            root = self.clone("retry-" + link)
            for name in ("matches.json", "models.json"):
                (root / name).unlink()
            shutil.rmtree(root / "sparse")
            stale = root / ("matches.json.tmp-" + str(os.getpid()))
            if link == "regular":
                stale.write_text("other uncommitted receipt")
            elif link == "soft":
                stale.symlink_to(target)
            else:
                stale.hardlink_to(target)
            original, leftover = self.snapshot(owner), sha(stale)
            with self.subTest(link=link), \
                    patch.object(sfm.pc, "incremental_mapping", side_effect=InterruptedError("mapper")):
                with self.assertRaisesRegex(InterruptedError, "mapper"):
                    self.stage(root)
                self.assertEqual(self.snapshot(owner), original)
                self.assertEqual(sfm.extract(owner, self.src).num_reg_images(), self.count)
                self.assertTrue(stale.exists())
                self.assertEqual(sha(stale), leftover)
                self.assertFalse((root / "matches.json").is_symlink())
                self.assertEqual(load(root / "matches.json")["database"], sha(root / "matches.db"))

    def test_failed_receipt_replace_leaves_no_scratch_file_or_partial_output(self):
        import os

        receipt = self.root / "matches.json"
        before = self.snapshot(self.root)
        entries = set(self.root.iterdir())
        for error in (OSError, KeyboardInterrupt):
            with self.subTest(error=error), patch.object(os, "replace", side_effect=error):
                with self.assertRaises(error):
                    save(receipt, dict(load(receipt), sec=0))
                self.assertEqual(set(self.root.iterdir()), entries)
                self.assertEqual(self.snapshot(self.root), before)
        with self.assertRaises(ValueError):
            save(receipt, {"sec": float("nan")})
        self.assertEqual(set(self.root.iterdir()), entries)
        self.assertEqual(self.snapshot(self.root), before)
        save(receipt, load(receipt))
        self.assertEqual(self.snapshot(self.root), before)
        self.assertEqual(sfm.extract(self.root, self.src).num_reg_images(), self.count)

    def test_same_frames_split_across_two_native_cameras_cannot_enter_matching(self):
        root = self.fresh_source("changed-features", False)
        with patch.object(sfm.pc, "match_exhaustive", side_effect=InterruptedError("matching")):
            with self.assertRaisesRegex(InterruptedError, "matching"):
                self.stage(root)
        self.assertEqual(len(set(self.camera_ids(root).values())), 1)
        features = sha(root / "features.json")
        other = root / "other.db"
        options = sfm.pc.FeatureExtractionOptions(num_threads=8, max_image_size=1600)
        options.sift.max_num_features = 3200
        names = [row["name"] for row in self.src["files"]]
        for subset in (names[:3], names[3:]):
            sfm.pc.extract_features(other, root / "photos", image_names=subset,
                                    camera_mode=sfm.pc.CameraMode.SINGLE,
                                    extraction_options=options, device=sfm.pc.Device.cpu)
        other.replace(root / "matches.db")
        self.assertEqual(sha(root / "features.json"), features)
        self.assertEqual(len(set(self.camera_ids(root).values())), 2)
        before = self.snapshot(root)
        with patch.object(sfm.pc, "match_exhaustive") as match, \
                patch.object(sfm.pc, "incremental_mapping") as solve:
            for run in (self.stage, lambda p: sfm.extract(p, self.src)):
                with self.assertRaisesRegex(ValueError, "intrinsics|feature"):
                    run(root)
                match.assert_not_called()
                solve.assert_not_called()
                self.assertEqual(self.snapshot(root), before)

    def test_issued_feature_inputs_are_verified_before_and_after_matching(self):
        def change(db, sql):
            with contextlib.closing(sqlite3.connect(db)) as c, c:
                changes = c.execute(sql).rowcount
                if sql.startswith("DROP"):
                    self.assertIsNone(c.execute("SELECT name FROM sqlite_schema WHERE name='keypoints'").fetchone())
                else:
                    self.assertGreater(changes, 0)

        for when in ("before", "during"):
            for label, sql in {
                "descriptor": "UPDATE descriptors SET data=zeroblob(length(data)) WHERE image_id=1",
                "keypoints": "UPDATE keypoints SET data=zeroblob(length(data)) WHERE image_id=1",
                "camera": "UPDATE cameras SET params=zeroblob(length(params))",
                "dimensions": "UPDATE cameras SET width=width+1",
                "rows": "UPDATE keypoints SET rows=rows-1 WHERE image_id=1",
                "missing": "DELETE FROM descriptors WHERE image_id=1",
                "schema": "DROP TABLE keypoints",
            }.items():
                root = self.clone(when + label)
                shutil.rmtree(root / "sparse")
                (root / "models.json").unlink()
                (root / "matches.json").unlink()
                if when == "before":
                    change(root / "matches.db", sql)

                def match(db, **kwargs):
                    if when == "during":
                        change(db, sql)

                with self.subTest(when=when, label=label), \
                        patch.object(sfm.pc, "match_exhaustive", side_effect=match) as writer, \
                        patch.object(sfm.pc, "incremental_mapping", return_value={}) as solver:
                    with self.assertRaisesRegex(ValueError, "feature|dimensions"):
                        self.stage(root)
                    self.assertEqual(writer.call_count, int(when == "during"))
                    solver.assert_not_called()
                    for rel in ("matches.json", "models.json", "receipts/sparse.json"):
                        self.assertFalse((root / rel).exists())

    def test_recovery_checks_frame_counts_and_recorded_camera_assignment(self):
        import cameragroups

        mixed = self.fresh_source("two-groups", True)
        cameragroups.prepare(mixed, self.src)
        path = mixed / "features.json"
        original = load(path)
        for case in ("mapping", "mode", "frame_type", "missing_frame", "absent_binding", "group_type"):
            record = load(path)
            if case == "mapping":
                mapping = record["group_to_camera"]
                mapping["0"], mapping["1"] = mapping["1"], mapping["0"]
            elif case == "group_type":
                record["group_to_camera"]["0"] = float(record["group_to_camera"]["0"])
            elif case == "mode":
                record["camera"] = "unknown"
            elif case == "absent_binding":
                record.pop("feature_data", None)
            elif case == "missing_frame":
                record["frames"].popitem()
            else:
                key = next(iter(record["frames"]))
                record["frames"][key] = float(record["frames"][key])
            save(path, record)
            before = self.snapshot(mixed)
            with self.subTest(case=case), patch.object(sfm.pc, "match_exhaustive") as writer:
                with self.assertRaisesRegex(ValueError, "feature|camera"):
                    self.stage(mixed)
                writer.assert_not_called()
                self.assertEqual(before, self.snapshot(mixed))
            save(path, original)

    def test_resume_after_each_partial_archive_move_never_replays_or_loses_sidecars(self):
        import cameragroups

        for stop in range(1, 5):
            root = self.work / f"archive-{stop}"
            root.mkdir()
            db = root / "matches.db"
            originals = {"matches.db" + s: ("payload" + s).encode()
                         for s in ("", "-wal", "-shm", "-journal")}
            for name, data in originals.items():
                (root / name).write_bytes(data)
            moved = []
            rename = Path.rename

            def interrupt(src, dest):
                result = rename(src, dest)
                moved.append(result)
                if len(moved) == stop:
                    raise InterruptedError("during archive")
                return result

            with self.subTest(stop=stop):
                with patch.object(Path, "rename", interrupt), \
                        self.assertRaisesRegex(InterruptedError, "during archive"):
                    cameragroups.begin_features(db)
                cameragroups.begin_features(db)
                self.assertFalse(list(root.glob("matches.db*")))
                saved = list(root.glob(".unsigned-features-*/matches.db*"))
                self.assertEqual(len(saved), len(originals))
                self.assertEqual({p.name: p.read_bytes() for p in saved}, originals)
                self.assertEqual(len({p.parent for p in saved}), 1 if stop == len(saved) else 2)

    def test_signed_match_without_its_verified_feature_binding_is_not_recertified(self):
        for fault in ("lost", "different", "missing_both"):
            root = self.clone(fault)
            match = load(root / "matches.json")
            if fault == "different":
                match["feature_data"] = "unrelated"
            else:
                match.pop("feature_data", None)
            if fault == "missing_both":
                features = load(root / "features.json")
                features.pop("feature_data", None)
                save(root / "features.json", features)
                match["features_sha"] = sha(root / "features.json")
            save(root / "matches.json", match)
            model = dict(load(root / "models.json"), matches_sha=sha(root / "matches.json"))
            save(root / "models.json", model)
            save(root / "sparse/manifest.json", model)
            before = self.snapshot(root)
            with self.subTest(fault=fault), patch.object(sfm.pc, "incremental_mapping") as solver:
                for run in (self.stage, lambda p: sfm.extract(p, self.src)):
                    with self.assertRaisesRegex(ValueError, "feature"):
                        run(root)
                    self.assertEqual(before, self.snapshot(root))
                solver.assert_not_called()

    def test_changed_feature_visible_only_in_wal_stops_before_native_matching(self):
        import subprocess
        import sys

        root = self.root
        db = root / "matches.db"
        for name in ("matches.json", "models.json"):
            (root / name).unlink()
        shutil.rmtree(root / "sparse")
        initial = sha(db)
        subprocess.run([sys.executable, "-c",
                        "import os, sqlite3, sys\n"
                        "c = sqlite3.connect(sys.argv[1])\n"
                        "c.execute('PRAGMA journal_mode=WAL').fetchone()\n"
                        "c.execute('PRAGMA wal_autocheckpoint=0')\n"
                        "c.execute('UPDATE cameras SET width=width+1')\n"
                        "c.commit()\n"
                        "os._exit(0)\n", str(db)], check=True)
        wal = root / "matches.db-wal"
        self.assertGreater(wal.stat().st_size, 0)
        before = sha(wal)
        self.assertEqual(sha(db), initial)
        with patch.object(sfm.pc, "match_exhaustive") as match:
            with self.assertRaisesRegex(ValueError, "dimensions"):
                self.stage(root)
            match.assert_not_called()
        self.assertFalse((root / "matches.json").exists())
        self.assertEqual(sha(db), initial)
        self.assertEqual(sha(wal), before)

    def test_previously_signed_matching_requires_the_actual_feature_store_before_mapping(self):
        root = self.root
        db = root / "matches.db"
        (root / "models.json").unlink()
        shutil.rmtree(root / "sparse")
        with contextlib.closing(sqlite3.connect(db)) as c, c:
            c.execute("UPDATE descriptors SET data=zeroblob(length(data)) WHERE image_id=1")
        path = root / "matches.json"
        previous = load(path)
        self.assertNotEqual(sha(db), previous["database"])
        save(path, dict(previous, database=sha(db)))
        before = self.snapshot(root)
        with patch.object(sfm.pc, "incremental_mapping", return_value={}) as solve:
            with self.assertRaisesRegex(ValueError, "feature"):
                self.stage(root)
            solve.assert_not_called()
        self.assertEqual(self.snapshot(root), before)

    def test_malformed_feature_counts_do_not_authorize_publication(self):
        import cameragroups

        for fault, k, d in (("unequal", 4, 5), ("negative", -2, -2), ("real", 1.5, 1.5)):
            root = self.clone(fault)
            db = root / "matches.db"
            with contextlib.closing(sqlite3.connect(db)) as c, c:
                for table, count in (("keypoints", k), ("descriptors", d)):
                    c.execute(f"UPDATE {table} SET rows=? WHERE image_id=1", (count,))
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "inconsistent feature counts"):
                cameragroups.feature_tables(db)

    def test_feature_counts_checked_before_first_receipt_including_a_zero_frame(self):
        native = sfm.pc.extract_features

        def first_extract(db, photos, **kwargs):
            native(db, photos, **kwargs)
            # Keep every input frame, including the one without any detected features.
            with contextlib.closing(sqlite3.connect(db)) as conn, conn:
                for table, count in (("keypoints", keypoints), ("descriptors", descriptors)):
                    cursor = conn.execute(f"UPDATE {table} SET rows=?, data=zeroblob(cols * max(0,?)) "
                                          "WHERE image_id="
                                          "(SELECT image_id FROM images WHERE name=?)", (count, count, name))
                    self.assertEqual(cursor.rowcount, 1)

        for case, keypoints, descriptors in (("no_features", 0, 0), ("unequal_rows", 0, 1),
                                             ("negative_rows", -1, -1)):
            root = self.fresh_source(case, False)
            name = self.src["files"][0]["name"]
            receipt = root / "features.json"
            with self.subTest(case=case), patch.object(sfm.pc, "extract_features", side_effect=first_extract), \
                    patch.object(sfm.pc, "match_exhaustive", side_effect=InterruptedError("matching boundary")) as matcher:
                if case == "no_features":
                    for _ in range(2):
                        try:
                            with self.assertRaisesRegex(InterruptedError, "matching boundary"):
                                self.stage(root)
                        except ValueError as err:
                            self.fail(f"a valid empty frame was rejected: {err}")
                        frames = load(receipt)["frames"]
                        self.assertEqual(frames[name], 0)
                        self.assertEqual(set(frames), {row["name"] for row in self.src["files"]})
                        self.assertEqual(len(frames), self.count)
                    self.assertEqual(matcher.call_count, 2)
                else:
                    try:
                        with self.assertRaisesRegex(ValueError, "inconsistent feature counts"):
                            self.stage(root)
                    finally:
                        matcher.assert_not_called()
                        self.assertFalse(receipt.exists())
                self.assertFalse((root / "matches.json").exists())
                self.assertFalse((root / "receipts/sparse.json").exists())
