"""Regression for non-building scene obstacles in the real review path."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha
from scene_pipeline.bridge import build_exchange
from scene_pipeline.lod22 import review
from scene_pipeline.lod22.conflicts import pair
from scene_pipeline.lod22.review import regularize
from scene_pipeline.lod22.snapshot import resolve
from scene_pipeline.welded.compiler import compile_scene
from scene_pipeline.welded.exchange import read
from test_exchange_bridge import _box, _seal
from test_lod22_flow import survey


def put_canopy_at_eave(root, z_min, z_max):
    """An adjacent tree whose crown extends over the test building's eave."""
    out = root / "assembly"
    path = out / "inventory.json"
    rows = load(path)
    tree = next(row for row in rows if row["id"] == "T001")
    tree.update(center=[9.5, 4.0], top=z_max)
    save(path, rows)
    with np.load(out / "solids.npz", allow_pickle=False) as f:
        solids = {k: f[k] for k in f.files}
    trunk, tf = _box(0.1, 0.1, z_min)
    crown, cf = _box(1.0, 1.0, z_max - z_min)
    solids["T001v"] = np.concatenate((trunk, crown + [0.0, 0.0, z_min])).astype("f4")
    solids["T001f"] = np.concatenate((tf, cf + 8))
    np.savez(out / "solids.npz", **solids)
    with np.load(out / "render.npz", allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    idx = np.flatnonzero(arrays["id"] == "T001").item()
    arrays["xyz"][arrays["index"] == idx] = (
        solids["T001v"] + [9.5, 4.0, 0.0]
    )[solids["T001f"]]
    np.savez(out / "render.npz", **arrays)
    coarse = load(out / "coarse.json")
    coarse.update(inventory=sha(path), mesh_sha=sha(out / "solids.npz"))
    save(out / "coarse.json", coarse)
    stage = load(root / "structure.json")
    stage["output_inventory"] = sha(path)
    save(root / "structure.json", stage)
    _seal(root)


class InheritedCollision(unittest.TestCase):
    def check_eave(self, z_min, z_max, *, prior_contact, should_promote):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = survey(d / "batch")
            put_canopy_at_eave(root, z_min, z_max)
            base = build_exchange(root, d / "exchange", "synthetic", "Synthetic")
            old = read(base.base / base.site / "B001.npz")
            crown = read(base.objects / base.site / "T001.npz")
            self.assertEqual(pair(old, crown)["positive"], prior_contact)
            result = regularize(root, base, d / "review")
            folder = result.lod22 / base.site
            dec = load(folder / "decisions.json")["decisions"][0]
            self.assertEqual(dec["replace"], should_promote, dec["reasons"])
            self.assertEqual((folder / "B001.npz").is_file(), should_promote)
            if should_promote:
                picked = read(folder / "B001.npz")
                self.assertAlmostEqual(pair(picked, crown)["volume_m3"], pair(old, crown)["volume_m3"])
            else:
                self.assertIn("inherited_object_intrusion", dec["reasons"])
                report = load(folder / "reviews/B001.json")
                hits = [hit for trial in report["trials"] if trial.get("generated")
                        for hit in trial.get("inherited_neighbors", {}).get("intersections", [])]
                self.assertTrue(any(hit["b"] == "T001" and hit["volume_m3"] > 0.0 for hit in hits))

    def test_new_crown_collision_blocks_promotion(self):
        self.check_eave(5.25, 6.0, prior_contact=False, should_promote=False)

    def test_growing_existing_collision_blocks_promotion(self):
        self.check_eave(4.75, 6.0, prior_contact=True, should_promote=False)

    def test_unchanged_existing_contact_does_not_block_promotion(self):
        self.check_eave(4.0, 4.5, prior_contact=True, should_promote=True)

    def test_valid_objects_from_another_review_cannot_reuse_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a, b = survey(d / "a"), survey(d / "b")
            put_canopy_at_eave(b, 5.25, 6.0)
            x = build_exchange(a, d / "x", "synthetic", "Synthetic")
            y = build_exchange(b, d / "y", "synthetic", "Synthetic")
            approved = regularize(a, x, d / "first")
            first = resolve(approved)
            second = resolve(regularize(b, y, d / "second"))
            self.assertEqual(first.receipts["terrain"], second.receipts["terrain"])
            self.assertNotEqual(first.receipts["objects"], second.receipts["objects"])
            self.assertEqual(compile_scene(first, d / "good")["building_updates"], ["B001"])
            self.assertFalse(second.decisions["B001"]["replace"])
            self.assertIn("inherited_object_intrusion", second.decisions["B001"]["reasons"])
            with self.assertRaisesRegex(ValueError, "exchange"):
                resolve(replace(approved, objects=y.objects))

    def test_missing_or_changed_exchange_is_not_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = survey(d / "batch", buildings=False)
            base = build_exchange(root, d / "exchange", "synthetic", "Synthetic")
            result = regularize(root, base, d / "review")
            exchange = base.base.parent / "exchange.json"
            original = exchange.read_bytes()
            exchange.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "exchange"):
                resolve(result)
            exchange.unlink()
            with self.assertRaisesRegex(ValueError, "exchange"):
                resolve(result)
            exchange.write_bytes(original)
            folder = result.lod22 / base.site
            ledger, ready = folder / "decisions.json", folder / "ready.json"
            proof = load(ledger)
            del proof["exchange_sha"]
            save(ledger, proof)
            save(ready, dict(load(ready), decision_sha=sha(ledger)))
            with self.assertRaisesRegex(ValueError, "exchange"):
                resolve(result)

    def test_obstacle_mutation_during_review_prevents_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            root = survey(d / "batch")
            base = build_exchange(root, d / "exchange", "synthetic", "Synthetic")
            tree = base.objects / base.site / "T001.npz"
            assess = review.assess

            def mutate(*args):
                result = assess(*args)
                tree.write_bytes(tree.read_bytes() + b"changed")
                return result

            with patch.object(review, "assess", side_effect=mutate):
                with self.assertRaisesRegex(ValueError, "changed during review"):
                    regularize(root, base, d / "review")
            self.assertFalse((d / "review").exists())


if __name__ == "__main__":
    unittest.main()
