"""Sparse matching must fail the same way on a fresh run and on resume."""

import runpy
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from coreio import X, load, save
from test_job_fixtures import feature_inputs


class MatchReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = dict(digest="survey", files=[
            dict(role="model", name=name, camera=0, w=256, h=192) for name in ("a.jpg", "b.jpg")
        ])
        feature_inputs(self.root, self.src["digest"], self.src["files"])
        self.receipt = self.root / "matches.json"
        self.db = sqlite3.connect(self.root / "matches.db")
        self.addCleanup(self.db.close)
        self.db.executescript("CREATE TABLE two_view_geometries (pair_id INTEGER PRIMARY KEY, rows INTEGER);"
                              "CREATE TABLE matches (pair_id INTEGER PRIMARY KEY, rows INTEGER);")
        self.pc = Mock()
        self.pc.incremental_mapping.side_effect = InterruptedError("mapper reached")
        with patch.dict(sys.modules, {"pycolmap": self.pc, "scipy.spatial": Mock()}):
            self.extract = runpy.run_path(str(X / "sfm.py"))["extract"]

    def valid_pair(self):
        self.db.executescript("INSERT INTO matches VALUES (2147483649,15);"
                              "INSERT INTO two_view_geometries VALUES (2147483649,15);")

    def test_zero_matches_never_authorize_mapping(self):
        for attempt in range(2):
            with self.subTest(attempt=attempt):
                with self.assertRaisesRegex(ValueError, "no matches"):
                    self.extract(self.root, self.src)
                self.assertFalse(self.receipt.exists())
        self.pc.incremental_mapping.assert_not_called()

    def test_old_failed_or_malformed_receipts_are_rejected(self):
        for fields in ({}, {"verified15": 0}, {"verified15": -1}, {"verified15": True},
                       {"verified15": "1"}, {"verified15": 0.5}):
            with self.subTest(fields=fields):
                save(self.receipt, dict(source=self.src["digest"], **fields))
                with self.assertRaises(ValueError):
                    self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_not_called()

    def test_interrupted_matching_retries_and_valid_receipt_is_reused(self):
        self.pc.match_exhaustive.side_effect = [InterruptedError("during matching"), None]
        with self.assertRaisesRegex(InterruptedError, "during matching"):
            self.extract(self.root, self.src)
        self.assertFalse(self.receipt.exists())
        self.valid_pair()
        for _ in range(2):
            with self.assertRaisesRegex(InterruptedError, "mapper reached"):
                self.extract(self.root, self.src)
            self.assertEqual(load(self.receipt)["verified15"], 1)
        self.assertEqual(self.pc.match_exhaustive.call_count, 2)
        self.assertEqual(self.pc.incremental_mapping.call_count, 2)
        with self.assertRaisesRegex(ValueError, "stale output"):
            self.extract(self.root, dict(self.src, digest="different"))

    def test_positive_receipt_cannot_authorize_an_empty_or_changed_database(self):
        self.valid_pair()
        with self.assertRaises(InterruptedError):
            self.extract(self.root, self.src)
        before = self.pc.incremental_mapping.call_count
        self.db.executescript("DELETE FROM two_view_geometries; DELETE FROM matches;")
        with self.assertRaises(ValueError):
            self.extract(self.root, self.src)
        self.valid_pair()
        self.db.executescript("INSERT INTO matches VALUES (2147483650,3);")
        with self.assertRaises(ValueError):
            self.extract(self.root, self.src)
        self.db.close()
        (self.root / "matches.db").unlink()
        with self.assertRaises(ValueError):
            self.extract(self.root, self.src)
        self.assertFalse((self.root / "matches.db").exists())
        self.assertEqual(self.pc.incremental_mapping.call_count, before)

    def test_invalid_schema_is_not_a_comparison(self):
        self.valid_pair()
        with self.assertRaises(InterruptedError):
            self.extract(self.root, self.src)
        self.db.executescript("DROP TABLE matches;")
        with self.assertRaises(ValueError):
            self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_called_once()

    def test_pair_identity_and_integer_rows_are_required(self):
        self.valid_pair()
        for sql in ["update matches set pair_id=2147483650",
                    "update two_view_geometries set rows='not a count'",
                    "update two_view_geometries set rows=20.5",
                    "update matches set rows=-1"]:
            self.db.executescript("update matches set rows=15,pair_id=2147483649;"
                                  "update two_view_geometries set rows=15;" + sql)
            with self.subTest(sql=sql), self.assertRaises(ValueError):
                self.extract(self.root, self.src)
            self.assertFalse(self.receipt.exists())
        self.pc.incremental_mapping.assert_not_called()

    def test_same_counts_are_not_a_database_identity(self):
        self.valid_pair()
        with self.assertRaises(InterruptedError):
            self.extract(self.root, self.src)
        self.db.executescript("UPDATE matches SET rows=16;")
        with self.assertRaises(ValueError):
            self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_called_once()

    def test_mapper_cannot_replace_the_match_receipt(self):
        self.valid_pair()

        def mutate(*args, **kwargs):
            save(self.receipt, dict(load(self.receipt), tested=2))
            return {}

        self.pc.incremental_mapping.side_effect = mutate
        with self.assertRaisesRegex(ValueError, "match receipt"):
            self.extract(self.root, self.src)
        self.assertFalse((self.root / "models.json").exists())
        self.pc.incremental_mapping.assert_called_once()

    def test_mapper_writes_never_modify_verified_matches_even_on_retry(self):
        from coreio import sha
        self.valid_pair()
        original = self.root / "matches.db"
        before = sha(original)
        calls = []

        def mapper(db, *args, **kwargs):
            calls.append(Path(db))
            self.assertEqual(sha(db), before)
            writer = sqlite3.connect(db)
            try:
                writer.execute("PRAGMA user_version = 17")
                writer.commit()
            finally:
                writer.close()
            self.assertNotEqual(sha(db), before)
            raise InterruptedError("stopped in mapper")

        self.pc.incremental_mapping.side_effect = mapper
        for _ in range(2):
            with self.assertRaisesRegex(InterruptedError, "stopped in mapper"):
                self.extract(self.root, self.src)
            self.assertEqual(sha(original), before)
            self.assertEqual(load(self.receipt)["database"], before)
            self.assertFalse(calls[-1].exists())
            self.assertFalse((self.root / "models.json").exists())
        self.assertNotEqual(calls[0], calls[1])
        self.pc.match_exhaustive.assert_called_once()

    def test_wrong_mapper_copy_is_refused_before_solver(self):
        import shutil
        from coreio import sha
        self.valid_pair()
        original = self.root / "matches.db"
        before = sha(original)
        copied = []

        def bad_copy(src, dest):
            copied.append(Path(dest))
            return Path(dest).write_bytes(b"incomplete database")

        with patch.object(shutil, "copyfile", side_effect=bad_copy):
            with self.assertRaisesRegex(ValueError, "copy"):
                self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_not_called()
        self.assertEqual(len(copied), 1)
        self.assertFalse(copied[0].exists())
        self.assertEqual(sha(original), before)
        self.assertFalse((self.root / "models.json").exists())

    def test_live_database_change_during_mapping_still_blocks_publication(self):
        self.valid_pair()
        def mutate(*args, **kwargs):
            self.db.executescript("UPDATE matches SET rows=16;")
            return {}
        self.pc.incremental_mapping.side_effect = mutate
        with self.assertRaisesRegex(ValueError, "match database changed"):
            self.extract(self.root, self.src)
        self.assertFalse((self.root / "models.json").exists())
        with self.assertRaisesRegex(ValueError, "match database changed"):
            self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_called_once()

    def test_grouped_preflight_respects_dangling_outer_receipt(self):
        import cameragroups
        self.db.close()
        (self.root / "features.json").unlink()
        (self.root / "receipts").mkdir()
        (self.root / "receipts/sparse.json").symlink_to("lost")
        self.pc.extract_features.side_effect = AssertionError("wrote after a lost publication")
        with patch.dict(sys.modules, {"pycolmap": self.pc}), self.assertRaises(ValueError):
            cameragroups.grouped(self.root / "matches.db", self.root / "photos", self.src["files"])
        self.pc.extract_features.assert_not_called()

    def test_pair_list_retry_never_follows_a_link_to_another_database(self):
        from coreio import sha

        # Cross the existing exhaustive matching limit by one frame.
        rows = [dict(role="model", name=f"F{i:06d}.JPG", camera=0, w=256, h=192) for i in range(181)]
        feature_inputs(self.root, self.src["digest"], rows)
        source = dict(self.src, files=rows)
        target = self.root / "pairs.txt"
        expected = "".join(f"{a} {b}\n" for a, b in self.extract.__globals__["pairs"](rows))
        self.pc.match_image_pairs.side_effect = InterruptedError("before native matching")
        for prior in (None, "partial pair list"):
            if prior is not None:
                target.write_text(prior)
                old = self.enterContext(target.open())
                identity = target.stat()
            with self.assertRaisesRegex(InterruptedError, "before native matching"):
                self.extract(self.root, source)
            if prior is not None:
                self.assertEqual(old.read(), prior)
                self.assertNotEqual(identity.st_ino, target.stat().st_ino)
            self.assertEqual(target.read_text(), expected)
            self.assertEqual(self.pc.ImportedPairingOptions.call_args.kwargs["match_list_path"], target)
            self.assertFalse(self.receipt.exists())
        self.assertEqual(self.pc.match_image_pairs.call_count, 2)
        self.pc.match_image_pairs.reset_mock()
        target.unlink()
        for kind in ("hard", "soft", "dangling", "directory"):
            owner = self.root / kind
            owner.mkdir()
            self.pc.match_image_pairs.reset_mock()
            signed = owner / "matches.db"
            if kind != "dangling":
                signed.write_bytes((self.root / "matches.db").read_bytes())
            before = sha(signed) if signed.exists() else None
            if kind == "directory":
                target.mkdir()
            elif kind == "hard":
                target.hardlink_to(signed)
            else:
                target.symlink_to(signed)
            with self.subTest(kind=kind):
                try:
                    with self.assertRaisesRegex(ValueError, "pair list"):
                        self.extract(self.root, source)
                finally:
                    self.assertEqual(sha(signed) if signed.exists() else None, before)
                    self.pc.match_image_pairs.assert_not_called()
                    self.assertFalse(self.receipt.exists())
            if kind == "directory":
                target.rmdir()
            else:
                target.unlink()

    def test_unsafe_sqlite_sidecars_stop_native_writers(self):
        from coreio import sha

        owner = self.root / "other"
        owner.mkdir()
        original = owner / "matches.db"
        original.write_bytes((self.root / "matches.db").read_bytes())
        before = sha(original)
        for suffix in ("-wal", "-shm", "-journal"):
            path = self.root / ("matches.db" + suffix)
            for kind in ("hard", "soft", "dangling", "directory"):
                if kind == "directory":
                    path.mkdir()
                elif kind == "hard":
                    path.hardlink_to(original)
                else:
                    path.symlink_to(original if kind == "soft" else owner / "missing")
                with self.subTest(suffix=suffix, kind=kind):
                    self.pc.match_exhaustive.reset_mock()
                    with self.assertRaisesRegex(ValueError, "unsafe writable"):
                        self.extract(self.root, self.src)
                    self.pc.match_exhaustive.assert_not_called()
                    self.assertEqual(sha(original), before)
                if kind == "directory":
                    path.rmdir()
                else:
                    path.unlink()

    def test_feature_change_after_matching_blocks_mapper_reentry(self):
        from coreio import sha

        self.valid_pair()
        with self.assertRaisesRegex(InterruptedError, "mapper reached"):
            self.extract(self.root, self.src)
        features = self.root / "features.json"
        original = features.read_bytes()
        db = self.root / "matches.db"
        recorded = sha(self.receipt), sha(db)
        self.pc.incremental_mapping.reset_mock()
        save(features, dict(load(features), sec=123))
        for _ in range(2):
            try:
                with self.assertRaisesRegex(ValueError, "changed feature receipt"):
                    self.extract(self.root, self.src)
            finally:
                self.pc.incremental_mapping.assert_not_called()
            self.assertEqual((sha(self.receipt), sha(db)), recorded)
            self.assertFalse((self.root / "models.json").exists())
        features.write_bytes(original)
        with self.assertRaisesRegex(InterruptedError, "mapper reached"):
            self.extract(self.root, self.src)
        self.pc.incremental_mapping.assert_called_once()
        self.pc.match_exhaustive.assert_called_once()

    def test_special_files_are_not_writable_outputs(self):
        import os
        from scene_pipeline.match_store import local_output

        for name in ("matches.db-wal", "matches.db-shm", "matches.db-journal", "pairs.txt"):
            path = self.root / name
            os.mkfifo(path)
            with self.subTest(name=name):
                self.assertEqual(path.stat().st_nlink, 1)
                self.assertFalse(local_output(path))
            path.unlink()

    def test_last_exhaustive_frame_count_does_not_write_a_list(self):
        rows = [dict(role="model", name=f"F{i:06d}.JPG", camera=0, w=256, h=192) for i in range(180)]
        feature_inputs(self.root, self.src["digest"], rows)
        self.pc.match_exhaustive.side_effect = InterruptedError("exhaustive")
        with self.assertRaisesRegex(InterruptedError, "exhaustive"):
            self.extract(self.root, dict(self.src, files=rows))
        self.pc.match_exhaustive.assert_called_once()
        self.pc.match_image_pairs.assert_not_called()
        self.assertFalse((self.root / "pairs.txt").exists())
        self.assertFalse(self.receipt.exists())

    def test_receipt_format_has_stable_utf8_bytes(self):
        import numpy as np

        path = self.root / "reference.json"
        save(path, {"分组": Path("images/synthetic"), "counts": np.array([1, 2]), "ok": True})
        self.assertEqual(path.read_bytes(),
                         '{\n "分组": "images/synthetic",\n "counts": [\n  1,\n  2\n ],\n "ok": true\n}'.encode("utf-8"))

    def test_raw_matching_reader_rejects_non_objects(self):
        from scene_pipeline.match_store import verify_matches
        for record in ([], None, 0, {"source": "other"}):
            with self.subTest(value=record), self.assertRaisesRegex(ValueError, "foreign match source"):
                verify_matches(self.root, self.src["digest"], record)

    def test_mapper_must_leave_typed_match_and_feature_receipts_intact(self):
        self.valid_pair()
        with self.assertRaises(InterruptedError):
            self.extract(self.root, self.src)
        features = self.root / "features.json"
        original = self.receipt.read_bytes()
        original_features = features.read_bytes()
        values = load(self.receipt)
        self.assertEqual(values["tested"], 1)

        def change(*args, **kwargs):
            if kind == "features":
                save(features, dict(load(features), changed=True))
            elif kind == "feature_link":
                other = self.root / "same.json"
                features.rename(other)
                features.symlink_to(other)
            elif kind == "bytes":
                self.receipt.write_bytes(original + b" ")
            elif kind == "removed":
                self.receipt.unlink()
            elif kind == "linked":
                other = self.root / "other.json"
                self.receipt.rename(other)
                self.receipt.symlink_to(other)
            else:
                save(self.receipt, dict(values, tested=kind))
            return {}

        self.pc.incremental_mapping.side_effect = change
        for kind in (1.0, True, 2, "features", "bytes", "removed", "linked", "feature_link"):
            self.receipt.unlink(missing_ok=True)
            self.receipt.write_bytes(original)
            features.write_bytes(original_features)
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "receipt"):
                    self.extract(self.root, self.src)
                self.assertFalse((self.root / "models.json").exists())
                self.assertFalse((self.root / "failure.json").exists())


class RealMapper(unittest.TestCase):
    def test_pycolmap_writer_and_stage_reopen_share_the_original_match_receipt(self):
        from coreio import sha
        from test_gap_solver import survey
        import sfm
        from workflow import stage_outputs

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        sample = folder / "synthetic"
        sample.mkdir()
        survey(sample)
        root = folder / "fresh"
        root.mkdir()
        (sample / "photos").rename(root / "photos")
        source = load(sample / "source.json")
        save(root / "source.json", source)
        files = ["features.json", "matches.json", "models.json"]
        model = sfm.extract(root, source)
        self.assertEqual(model.num_reg_images(), len(source["files"]))
        self.assertGreater(model.num_points3D(), 0)
        self.assertEqual(stage_outputs(root, "sparse", files), files)
        receipt = load(root / "matches.json")
        self.assertGreater(receipt["verified15"], 0)
        self.assertEqual(sha(root / "matches.db"), receipt["database"])
        hashes = [sha(root / f) for f in files]
        reopened = sfm.extract(root, source)
        self.assertEqual(reopened.num_reg_images(), model.num_reg_images())
        self.assertEqual(reopened.num_points3D(), model.num_points3D())
        self.assertEqual([sha(root / f) for f in files], hashes)
        self.assertEqual(stage_outputs(root, "sparse", files), files)
        (root / "matches.db").write_bytes((root / "matches.db").read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "changed sparse results"):
            stage_outputs(root, "sparse", files)
