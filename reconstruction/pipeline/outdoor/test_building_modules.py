"""Offline broad-roof checks with synthetic grid polygons and stubbed geometry I/O."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy import ndimage as nd

import structure_pass as stage
from coreio import load, save, sha
from scene_pipeline.buildings.handoff import COPIED_INPUTS, SHARED_INPUTS


class GridPolygon:
    """Small raster stand-in to exercise the inventory policy without a geometry engine."""

    def __init__(self, mask):
        self.mask = mask
        self.area = 0.25 * int(mask.sum())

    def intersection(self, other):
        return GridPolygon(self.mask & other.mask)

    def covers(self, point):
        x, y = np.floor(point * 2).astype(int)
        return self.mask[y, x]


def read_arrays(path):
    with np.load(path, allow_pickle=False) as pack:
        return dict(pack)


class BuildingStage(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "base"
        self.dest = self.root.with_name("revised")
        self.dest.mkdir()
        self.parent = self.root / "assembly"
        self.parent.mkdir(parents=True)
        (self.root / "diagnostics").mkdir()
        (self.parent / "Scene.blend").write_bytes(b"synthetic")
        save(self.parent / "qa.json", dict(errors=[], sha=sha(self.parent / "Scene.blend")))
        for name in SHARED_INPUTS:
            if Path(name).suffix:
                save(self.root / name, {})
            else:
                (self.root / name).mkdir()

        shape = (10, 10)
        roof = np.zeros(shape, bool)
        roof[2:5, 2:5] = True
        h = np.where(roof, 8.0, 1.0)
        self.land = dict(
            h=h,
            a=h.copy(),
            src=np.ones(shape, "u1"),
            w=np.zeros(shape, "u1"),
            ambig=np.zeros(shape, bool),
            level=np.full(shape, np.nan),
            cls=np.ones(shape, "u1"),
        )
        self.plane = dict(z=h.copy(), good=np.ones(shape, bool), e=np.ones(shape, bool))
        self.groups = [([dict(polygon="roof", status="review")], dict(area=roof, roof=roof), 1.0)]
        self.old = [
            dict(id="B011", polygon="roof", status="review"),
            dict(id="B004", polygon="outside", status="candidate"),
        ]
        self.scene = SimpleNamespace(out=self.dest / "map", source=dict(digest="test"), shape=shape)
        polygons = {"roof": roof, "outside": np.flip(roof)}
        self.builders = SimpleNamespace(
            objects=SimpleNamespace(raster=lambda poly, shape: poly.mask),
            floor_test=Mock(),
            materials=Mock(),
            geometry=self.geometry,
        )
        self.modules = {
            "core": SimpleNamespace(
                extend=lambda values, known: values[
                    tuple(
                        nd.distance_transform_edt(
                            ~known, return_distances=False, return_indices=True
                        )
                    )
                ]
            ),
            "plateaus": SimpleNamespace(
                dilation=lambda mask, size: nd.binary_dilation(mask, iterations=size),
                measured_floor=lambda land: np.isin(land["src"], [1, 3]),
                profile=lambda mask, level: np.full(mask.shape, level),
            ),
            "spans": SimpleNamespace(
                cells=lambda poly, shape: poly.mask,
                assess=lambda root: (self.groups, dict(regions=[])),
            ),
            "shapely": SimpleNamespace(
                Point=np.asarray,
                from_geojson=lambda key: GridPolygon(polygons[key]),
                union_all=lambda parts: GridPolygon(np.logical_or.reduce([p.mask for p in parts])),
            ),
            "observation": SimpleNamespace(
                Scene=self.pending_scene,
                arrays=read_arrays,
                persist=np.savez_compressed,
            ),
            "builders": self.builders,
        }
        self.enterContext(patch.dict(sys.modules, self.modules))

    def pending_scene(self, root, check, *, pending_parent):
        self.assertEqual((root, check, pending_parent), (self.dest, False, self.root))
        return self.scene

    def geometry(self, scene, work):
        items = load(work / "buildings.json")
        save(work / "inventory.json", items)
        return items

    def prepare_assembly(self):
        for name in COPIED_INPUTS:
            save(self.parent / name, {})
        for name, arrays in [("grid", {}), ("plane", self.plane), ("land", self.land)]:
            np.savez(self.parent / (name + ".npz"), **arrays)
        save(self.parent / "buildings.json", self.old)
        save(self.parent / "vehicles.json", [dict(id="V1", status="review", center=[1.5, 1.5])])
        save(self.parent / "trees.json", [])
        save(self.parent / "facades.json", [])

    def test_handoff_rejects_stale_parent_and_retargeted_links(self):
        stage.input_links(self.root, self.dest)
        stage.input_links(self.root, self.dest)
        link = self.dest / "source.json"
        link.unlink()
        link.symlink_to(self.root / "alignment.json")
        with self.assertRaisesRegex(ValueError, "input changed"):
            stage.input_links(self.root, self.dest)
        (self.parent / "Scene.blend").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unverified parent"):
            stage.input_links(self.root, self.dest)

    def test_no_change_shares_both_parent_outputs(self):
        self.groups.clear()
        stage.run(self.root, self.dest)
        for name in ("assembly", "diagnostics"):
            self.assertTrue((self.dest / name).samefile(self.root / name))
        receipt = load(self.dest / "structure.json")
        self.assertFalse(receipt["applied"])
        self.assertIn("scene_pipeline/buildings/surface.py", receipt["code"])
        self.builders.materials.assert_not_called()

    def test_rebuild_keeps_parent_and_rechecks_ground(self):
        self.prepare_assembly()
        parent_sha = sha(self.parent / "land.npz")
        stage.run(self.root, self.dest)
        report = load(self.dest / "structure.json")["assembly"]
        self.assertEqual(report["sections"], ["B012"])
        self.assertEqual(report["replaced"], [dict(id="B011", ratio=1.0)])
        self.assertEqual(report["vehicles_moved_to_candidates"], ["V1"])
        self.assertEqual((report["withdrawn"], report["preserved"]), (9, 91))
        self.assertEqual(self.builders.floor_test.call_count, 2)
        self.assertEqual(sha(self.parent / "land.npz"), parent_sha)
        revised = read_arrays(self.dest / "assembly/land.npz")
        np.testing.assert_array_equal(revised["h"], 1.0)
        self.assertEqual((revised["src"] == 4).sum(), 9)
        with self.assertRaisesRegex(ValueError, "fresh location"):
            stage.run(self.root, self.dest)

    def test_frozen_cells_and_invalid_support(self):
        self.land["ambig"][2, 2] = True
        self.land["w"][3, 3] = 2
        revised, evidence, controls = stage.revise_surface(self.land, self.plane, self.groups)
        self.assertEqual(controls["withdrawn"], 7)
        self.assertFalse(evidence["changes"][2, 2])
        self.assertEqual(revised["h"][3, 3], 8.0)
        self.assertEqual(self.land["h"][4, 4], 8.0)
        self.plane["good"][4, 4] = False
        with self.assertRaisesRegex(ValueError, "wrong removal"):
            stage.revise_surface(self.land, self.plane, self.groups)

    def test_partial_candidate_and_duplicate_section(self):
        self.plane["good"][:] = False
        records, report = stage.combine(self.old, self.groups, self.plane)
        self.assertEqual(records[0]["status"], "candidate")
        self.assertEqual(report["clipped"], [dict(id="B004", missing=1.0)])
        with self.assertRaisesRegex(ValueError, "overlapping envelopes"):
            stage.combine(self.old, self.groups * 2, self.plane)

    def test_failed_material_pass_restores_output_and_refuses_receipt(self):
        self.prepare_assembly()
        self.builders.materials.side_effect = RuntimeError("projection failed")
        with self.assertRaisesRegex(RuntimeError, "projection failed"):
            stage.run(self.root, self.dest)
        self.assertEqual(self.scene.out, self.dest / "map")
        self.assertFalse((self.dest / "structure.json").exists())

    def test_water_conflict_prevents_geometry(self):
        self.land["w"][4, 4] = 2
        self.prepare_assembly()
        with self.assertRaisesRegex(ValueError, "crosses water"):
            stage.run(self.root, self.dest)
        self.builders.materials.assert_not_called()
        self.assertFalse((self.dest / "structure.json").exists())
