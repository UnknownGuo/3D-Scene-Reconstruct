"""Exercise the real water-review writer with synthetic inputs and no photo or mesh I/O."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import coreio


def isolated_writer():
    # Import a private copy so the doubles never replace the production module.
    spec = importlib.util.spec_from_file_location(
        "_ledger_writer", Path(__file__).with_name("water_review.py"))
    writer = importlib.util.module_from_spec(spec)
    deps = {name: Mock() for name in (
        "observation", "builders", "structure_pass", "water_consensus", "lock_scene")}
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(writer)
    return writer


class WaterLedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "parent"
        self.dest = self.root.parent / "child"
        self.base = self.root / "assembly"
        self.base.mkdir(parents=True)
        for name in ("inventory.json", "solids.npz", "Scene.blend"):
            (self.base / name).write_bytes(b"synthetic")
        coreio.save(self.base / "coarse.json", dict(
            inventory=coreio.sha(self.base / "inventory.json"),
            mesh_sha=coreio.sha(self.base / "solids.npz")))
        self.writer = isolated_writer()
        self.writer.persist = np.savez
        self.writer.log = Mock()
        self.body = np.array([[1, 2, 0, 0]], dtype="i4")
        self.rows = [dict(id=i, cells=1, level=4.) for i in (1, 2)]

    def replay(self, *, add=True, child_dry=0, total=None):
        wet = self.body > 0
        old = dict(body=self.body, w=wet * 2, level=np.where(wet, 4., np.nan),
                   src=(~wet).astype("u1"), ambig=np.zeros_like(wet))
        coreio.save(self.base / "water.json", dict(
            bodies=self.rows, rejected=[], cells=int(wet.sum()) if total is None else total))
        gain = np.array([[False, False, add, False]])
        delta = dict(add=gain, adjust=np.zeros_like(wet), retire=np.zeros_like(wet),
                     prior_anchor=gain)
        new = {k: v.copy() for k, v in old.items()}
        new["w"][gain] = 4
        new["level"][gain] = 4.
        new["body"][0, -1] = child_dry
        self.writer.plan = Mock(return_value=(
            delta, [dict(group=1, level=4., add=int(add), shift=0)], "ref",
            (old, old, {}, {}, {}), dict(groups=np.ones_like(self.body))))
        self.writer.update = Mock(return_value=(new, new, dict(direct=wet, reason=self.body)))
        new["cls"] = np.zeros_like(self.body)
        self.writer.run(self.root, self.dest, "tag")

    def test_duplicate_masks_missing_body(self):
        self.rows[0]["id"] = 2
        with self.assertRaises(ValueError):
            self.replay()

    def test_wrong_parent_count_not_silently_repaired(self):
        self.rows[0]["cells"] = 2
        with self.assertRaises(ValueError):
            self.replay()

    def test_same_total_wrong_per_id_counts(self):
        self.body[0, 2] = 1
        self.rows[1]["cells"] = 2
        with self.assertRaises(ValueError):
            self.replay(add=False)

    def test_unknown_id(self):
        self.rows[1]["id"] = 3
        with self.assertRaises(ValueError):
            self.replay(add=False)

    def test_noop_still_checks_parent_levels(self):
        self.rows[1]["level"] = 7.
        with self.assertRaises(ValueError):
            self.replay(add=False)

    def test_total_cells(self):
        with self.assertRaises(ValueError):
            self.replay(total=3)

    def test_invalid_child_before_persist(self):
        with self.assertRaises(ValueError):
            self.replay(child_dry=-1)
        self.assertFalse((self.dest / "assembly/water.npz").exists())

    def test_sparse_id_and_new_body(self):
        self.rows[1]["id"] = 1000000000
        self.body[0, 1] = self.rows[1]["id"]
        self.replay()
        out = self.dest / "assembly"
        rows = coreio.load(out / "water.json")["bodies"]
        self.assertEqual([r["id"] for r in rows], [1, 1000000000, 1000000001])
        with np.load(out / "water.npz") as f:
            self.assertEqual(f["body"].tolist(), [[1, 1000000000, 1000000001, 0]])

    def test_ledger_compares_grid_precision(self):
        water = dict(body=np.array([[1]]), w=np.array([[2]]),
                     level=np.array([[1500.]], dtype='f4'))
        row = dict(id=1, cells=1, level=1500.014)
        with self.assertRaises(ValueError):
            self.writer.check_body_ledger(water, [row], 1, 'parent')
        # Different decimal representations of the same stored float32 are valid.
        water['level'][0, 0] = row['level']
        self.writer.check_body_ledger(water, [row], 1, 'parent')

    def test_empty_water_noop(self):
        self.rows.clear()
        self.body.fill(0)
        self.replay(add=False)
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
