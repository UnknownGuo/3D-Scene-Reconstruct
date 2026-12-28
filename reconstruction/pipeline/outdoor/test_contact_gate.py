"""Readback success and signed tire clearance are distinct from the vehicle contact gate."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from coreio import load, save, sha
from scene_pipeline.bridge import build_exchange
from scene_pipeline.lod22.snapshot import resolve
from scene_pipeline.welded.compiler import compile_scene
from test_exchange_bridge import _seal, fixture
from test_welded_release import fixture as no_cars


class VehicleContact(unittest.TestCase):
    def compile(self, dz=0., *, change=None, legacy=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        root = fixture(work / "batch", legacy=legacy)
        out = root / "assembly"
        qa = load(out / "qa.json")
        if dz:
            rows = load(out / "inventory.json")
            with np.load(out / "render.npz") as archive:
                data = dict(archive)
            for row in rows:
                if row["cls"] != "vehicle":
                    continue
                key = row["id"]
                row["bottom"] += dz
                row["top"] += dz
                data[key + "_matrix"][2, 3] += dz
                data["xyz"][data["index"] == data["id"].tolist().index(key), :, 2] += dz
                qa["contact"][key] = [dz] * 4
            np.savez(out / "render.npz", **data)
            save(out / "inventory.json", rows)
            digest = sha(out / "inventory.json")
            save(out / "coarse.json", dict(load(out / "coarse.json"), inventory=digest))
            save(root / "structure.json", dict(load(root / "structure.json"), output_inventory=digest))
        if change:
            change(qa)
        save(out / "qa.json", qa)
        _seal(root)
        inputs = build_exchange(root, work / "exchange", "synthetic", "test")
        md = compile_scene(resolve(inputs), work / "out")
        report = load(work / "out/tire_clearance.json")
        self.assertEqual(report["a5_vehicle_contact"], md["a5_vehicle_contact"])
        self.assertEqual(report["a5_vehicle_contact"]["expected"], 8)
        return report["result"], report["a5_vehicle_contact"]

    def test_accepted_contact(self):
        result, gate = self.compile()
        self.assertEqual(result["status"], "CLEAR")
        self.assertEqual(gate["status"], "PASS")
        self.assertFalse(gate["review_required"])

    def test_penetrating_and_hanging_are_review_outputs(self):
        for dz, diagnostic, cause in [(-.25, "REVIEW", "penetrating"), (.50, "CLEAR", "hanging")]:
            with self.subTest(dz=dz):
                result, gate = self.compile(dz, change=lambda qa: qa.update(over=8))
                self.assertEqual(result["status"], diagnostic)
                self.assertEqual(gate["status"], "FAIL")
                self.assertTrue(gate["review_required"])
                self.assertEqual(gate[cause], 8)
                self.assertEqual(gate["over"], 8)

    def test_point_and_mesh_evidence_are_independent(self):
        _, points = self.compile(change=lambda qa: qa["contact"]["V001"].__setitem__(0, .5))
        self.assertEqual(points["over"], 1)
        self.assertEqual(points["status"], "FAIL")
        _, gap = self.compile(.5, change=lambda qa: qa.update(
            contact={k: [0.] * 4 for k in qa["contact"]}, over=0))
        self.assertEqual(gap["over"], 0)
        self.assertEqual(gap["hanging"], 8)
        self.assertEqual(gap["status"], "FAIL")

    def test_unknown_geometry_or_point_support_never_passes(self):
        result, gate = self.compile(legacy=True)
        self.assertEqual(result["status"], "UNVERIFIED")
        self.assertEqual(gate["status"], "UNVERIFIED")
        for change in (lambda qa: qa["contact"]["V001"].pop(),
                       lambda qa: qa["contact"]["V001"].__setitem__(0, None),
                       lambda qa: qa.update(over=1), lambda qa: qa.update(missing=1)):
            _, gate = self.compile(change=change)
            self.assertTrue(gate["review_required"])
            self.assertEqual(gate["status"], "UNVERIFIED")

    def test_partial_tread_coverage_with_complete_points(self):
        from scene_pipeline.clearance import measure
        from scene_pipeline.contact import point_summary, vehicle_contact
        from test_tire_clearance import plane, tire

        result = measure({"car": {str(i): tire() for i in range(4)}}, [plane()[:1]])
        points = point_summary({"contact": {"car": [0.] * 4}})
        gate = vehicle_contact(result, points)
        self.assertEqual(gate["fully_covered"], 0)
        self.assertEqual(gate["status"], "UNVERIFIED")
        self.assertEqual(gate["expected"], 4)
        self.assertIn("incomplete_tire_coverage", gate["reasons"])
        self.assertTrue(gate["review_required"])

    def test_malformed_or_missing_point_ledger_never_passes(self):
        from scene_pipeline.clearance import measure
        from scene_pipeline.contact import point_summary, vehicle_contact
        from test_tire_clearance import plane, tire

        result = measure({"car": {str(i): tire() for i in range(4)}}, [plane()])
        points = point_summary({"contact": {"car": [0.] * 4}})
        for invalid in (None, {}, dict(points, valid="false"), dict(points, missing=None),
                        dict(points, over=False), dict(points, over=None, missing=None, valid="false"),
                        dict(points, vehicles=["other"])):
            with self.subTest(points=invalid):
                self.assertEqual(vehicle_contact(result, invalid)["status"], "UNVERIFIED")

    def test_lod1_point_receipt_cannot_be_resigned_in_isolation(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            root = fixture(work / "batch")
            qa = root / "assembly/qa.json"
            data = load(qa)
            data["contact"]["V001"][0] = .5
            save(qa, data)
            _seal(root)
            inputs = build_exchange(root, work / "exchange", "synthetic", "test")
            ready = inputs.objects / inputs.site / "ready.json"
            book = load(ready)
            self.assertEqual(book["vehicle_contacts"]["over"], 1)
            book["vehicle_contacts"]["over"] = 0
            save(ready, book)
            with self.assertRaisesRegex(ValueError, "different LoD1 exchange"):
                resolve(inputs)
            (inputs.base.parent / "exchange.json").unlink()
            md = compile_scene(resolve(inputs), work / "out")
            self.assertEqual(md["a5_vehicle_contact"]["status"], "UNVERIFIED")

    def test_no_vehicle_is_not_a_pass(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            md = compile_scene(resolve(no_cars(work)), work / "out")
            report = load(work / "out/tire_clearance.json")
            self.assertEqual(report["result"]["status"], "N/A")
            self.assertEqual(md["a5_vehicle_contact"]["status"], "N/A")
            self.assertEqual(md["a5_vehicle_contact"]["expected"], 0)
