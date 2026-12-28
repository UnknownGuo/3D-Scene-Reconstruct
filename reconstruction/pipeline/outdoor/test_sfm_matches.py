"""Sparse matching must fail the same way on a fresh run and on resume."""

import runpy
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from coreio import X, load, save


class MatchReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = dict(digest="survey", files=[
            dict(role="model", name=name, camera=0) for name in ("a.jpg", "b.jpg")
        ])
        save(self.root / "features.json", {"source": self.src["digest"]})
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
