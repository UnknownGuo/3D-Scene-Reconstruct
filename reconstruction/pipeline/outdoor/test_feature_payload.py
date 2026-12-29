"""SIFT first publication, retries, and empty images with real COLMAP tables."""
import shutil
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import cameragroups
import sfm
from coreio import fingerprint, load, save, sha
from test_gap_solver import survey


class FeaturePayload(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        survey(self.work)
        self.images = self.work / "photos"
        self.src = load(self.work / "source.json")

    def job(self, name):
        root = self.work / name
        root.mkdir()
        (root / "photos").symlink_to(self.images)
        save(root / "source.json", self.src)
        return root

    def test_first_issue_refuses_invalid_payloads_and_retries_before_matching(self):
        # Materialize once, then inject into a separate native copy at each extraction.
        template = self.job("template") / "matches.db"
        cameragroups.extract_new(template, self.images, self.src["files"])

        def inject(db, *args, **kwargs):
            shutil.copyfile(template, db)
            with closing(sqlite3.connect(db)) as conn, conn:
                cursor = conn.execute(f"UPDATE {table} SET {fault} WHERE image_id=1")
                self.assertEqual(cursor.rowcount, 1)
                self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone(), ("ok",))

        common = ("data=NULL", "data=x''", "data=substr(data,1,length(data)-1)",
                  "data=zeroblob(length(data)+1)", "data=printf('%*s',length(data),'')",
                  "cols=0,data=x''", "cols=1.5")
        for table, faults in (
            ("keypoints", (*common, "cols=3,data=zeroblob(12*rows)", "data=zeroblob(rows*cols)")),
            ("descriptors", (*common, "cols=64,data=zeroblob(64*rows)", "type=1")),
        ):
            for i, fault in enumerate(faults):
                root = self.job(table + str(i))
                with self.subTest(table=table, fault=fault), \
                        patch.object(sfm.pc, "extract_features", side_effect=inject) as extract, \
                        patch.object(sfm.pc, "match_exhaustive", side_effect=AssertionError("unsafe match")) as match:
                    for attempt in (1, 2):
                        with self.assertRaisesRegex(ValueError, "feature payload"):
                            sfm.extract(root, self.src)
                        self.assertEqual(extract.call_count, attempt)
                        match.assert_not_called()
                        for name in ("features.json", "matches.json", "models.json", "receipts/sparse.json"):
                            self.assertFalse((root / name).exists())

    def test_zero_rows_allow_only_null_or_empty_blobs_and_valid_shapes(self):
        root = self.job("empty")
        db = root / "matches.db"
        seq = self.src["files"]
        cameragroups.extract_new(db, self.images, seq)
        for table in ("keypoints", "descriptors"):
            for payload in ("NULL", "x''", "x'00'", "''"):
                with self.subTest(table=table, payload=payload):
                    with closing(sqlite3.connect(db)) as c, c:
                        for t in ("keypoints", "descriptors"):
                            c.execute(f"UPDATE {t} SET rows=0,data=NULL")
                        c.execute(f"UPDATE {table} SET data={payload} WHERE image_id=1")
                    if payload in ("NULL", "x''"):
                        try:
                            frames = cameragroups.feature_tables(db)[1]
                        except ValueError as exc:
                            self.fail(f"valid empty payload {payload} rejected: {exc}")
                        self.assertEqual(frames, {r["name"]: 0 for r in seq})
                    else:
                        with self.assertRaisesRegex(ValueError, "feature payload"):
                            cameragroups.feature_tables(db)

    def test_native_blank_frame_is_retained_through_matching_and_reopen(self):
        sample = self.src["files"][0]
        blank = dict(sample, name="blank.JPG")
        path = self.images / blank["name"]
        Image.new("L", (sample["w"], sample["h"])).save(path)
        blank["sha256"] = sha(path)
        self.src["files"].append(blank)
        self.src["digest"] = fingerprint(self.src["files"])
        root = self.job("native")
        model = sfm.extract(root, self.src)
        record = load(root / "features.json")
        self.assertEqual(record["frames"][blank["name"]], 0)
        self.assertEqual(set(record["frames"]), {row["name"] for row in self.src["files"]})
        self.assertEqual(model.num_reg_images(), len(self.src["files"]) - 1)
        self.assertEqual(load(root / "models.json")["missing"], [blank["name"]])
        signed = sha(root / "features.json")
        with patch.object(sfm.pc, "extract_features") as writer, patch.object(sfm.pc, "match_exhaustive") as match:
            self.assertEqual(sfm.extract(root, self.src).num_reg_images(), model.num_reg_images())
            writer.assert_not_called()
            match.assert_not_called()
        self.assertEqual(sha(root / "features.json"), signed)

    def test_colmap_keypoint_layouts_use_the_declared_float_width(self):
        db = self.job("layouts") / "matches.db"
        seq = self.src["files"]
        cameragroups.extract_new(db, self.images, seq)
        for cols in (2, 4, 6):
            with self.subTest(cols=cols):
                with closing(sqlite3.connect(db)) as c, c:
                    c.execute("UPDATE keypoints SET cols=?, data=zeroblob(rows*?*4)", (cols, cols))
                try:
                    frames = cameragroups.feature_tables(db)[1]
                except ValueError as exc:
                    self.fail(f"valid {cols}-column keypoints rejected: {exc}")
                self.assertEqual(set(frames), {row["name"] for row in seq})
                self.assertGreater(min(frames.values()), 0)
                with closing(sqlite3.connect(db)) as c, c:
                    c.execute("UPDATE keypoints SET data=substr(data,1,length(data)-1) WHERE image_id=1")
                with self.assertRaisesRegex(ValueError, "feature payload"):
                    cameragroups.feature_tables(db)

    def test_blank_frame_survives_three_group_recovery_with_either_owner(self):
        rows = self.src["files"]
        for i, row in enumerate(rows):
            row["camera"] = i % 3
        blank = rows[0]
        path = self.images / blank["name"]
        Image.new("L", (blank["w"], blank["h"])).save(path)
        blank["sha256"] = sha(path)
        self.src["digest"] = fingerprint(rows)
        for marker in ("workflow.json", "receipts/intrinsics.json"):
            root = self.job(marker.split("/")[0])
            owner = root / marker
            owner.parent.mkdir(exist_ok=True)
            save(owner, {"source": self.src["digest"]})
            cameragroups.prepare(root, self.src)
            receipt = root / "features.json"
            receipt.unlink()
            with self.subTest(marker=marker), patch.object(sfm.pc, "match_exhaustive",
                    side_effect=InterruptedError("before matching")) as matcher:
                for _ in range(2):
                    with self.assertRaisesRegex(InterruptedError, "before matching"):
                        sfm.extract(root, self.src)
                    record = load(receipt)
                    self.assertEqual(record["camera"], "grouped")
                    self.assertEqual(len(set(record["group_to_camera"].values())), 3)
                    self.assertEqual(record["frames"][blank["name"]], 0)
                    cameras, frames, digest = cameragroups.feature_tables(root / "matches.db")
                    self.assertEqual(frames, record["frames"])
                    self.assertEqual(digest, record["feature_data"])
                    for row in rows:
                        self.assertEqual(cameras[row["name"]][0], record["group_to_camera"][str(row["camera"])])
                self.assertEqual(matcher.call_count, 2)
                self.assertFalse((root / "matches.json").exists())
