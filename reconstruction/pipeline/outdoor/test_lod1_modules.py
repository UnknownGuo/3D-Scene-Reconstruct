"""Synthetic LoD1 stage boundaries, using real meshes and sparse support tables."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import shapely as sh

import builders
from coreio import load, save, sha
from observation import persist
from scene_pipeline.contracts import MAP_INPUTS
from scene_pipeline.lod1.ground import lower_under_roofs, validate_land
from scene_pipeline.lod1.placement import assign_materials, place_trees


def ground(shape):
    return dict(
        h=np.zeros(shape),
        a=np.zeros(shape),
        src=np.ones(shape, "u1"),
        cls=np.zeros(shape, "u1"),
        w=np.zeros(shape, "u1"),
        ambig=np.zeros(shape, bool),
    )


class GroundTests(unittest.TestCase):
    def test_roof_guard_preserves_input(self):
        shape = (60, 60)
        roof = np.s_[20:40, 20:40]
        grid = dict(aux=np.zeros((*shape, 7)), vote=np.zeros((*shape, 7)))
        grid["vote"][:, :, 0][roof] = 1
        z = np.zeros(shape)
        z[roof] = 5
        plane = dict(z=z, grade=z.copy(), good=np.ones(shape, bool))
        revised, changes = lower_under_roofs(grid, plane)
        np.testing.assert_array_equal(revised["grade"], 0)
        np.testing.assert_array_equal(plane["grade"], z)
        self.assertEqual([c["cells"] for c in changes], [400])

    def test_land_contracts(self):
        for field, value, reason in [
            ("w", 2, "collision"),
            ("a", 1, "measured"),
            ("h", np.nan, "unknown height"),
        ]:
            land = ground((2, 2))
            land[field][0, 0] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                validate_land(land)

    def test_tree_contact_and_rejection_reasons(self):
        land = ground((4, 4))
        built = np.zeros((4, 4), bool)
        built[0, 1] = True
        land["src"][1, 0] = 0
        land["w"][1, 0] = 2
        trees = [
            dict(center=xy, top=4, lower=-1)
            for xy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
        ]
        trees[-1]["top"] = 0.5
        place_trees(trees, land, built, builders.seat)
        self.assertEqual((trees[0]["bottom"], trees[0]["lower"]), (0.0, 0.08))
        self.assertEqual(
            [t["review"] for t in trees[1:]],
            ["unverified ground", "unverified ground", "conflicting ground height"],
        )

    def test_material_failure_restores_output(self):
        scene = SimpleNamespace(out="map")

        def fail(current, *args):
            self.assertEqual(current.out, "assembly")
            raise ValueError("vote failed")

        with self.assertRaisesRegex(ValueError, "vote failed"):
            assign_materials(scene, "assembly", ground((2, 2)), {}, fail)
        self.assertEqual(scene.out, "map")


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.scene = SimpleNamespace(
            root=root,
            out=root / "map",
            work=root / "geometry",
            shape=(16, 16),
            size=256,
            names=["a", "b"],
            key="sample",
            bounds=(0, 8, 0, 8),
            geo=None,
            dets=None,
        )
        self.scene.out.mkdir()
        self.out = root / "assembly"
        self.calls = []

    def test_scene_bindings_are_local(self):
        first = builders.scope(self.scene, self.out)
        second = builders.scope(self.scene, self.scene.out)
        self.assertEqual(first.terrain.folder("sample"), self.out)
        self.assertEqual(second.terrain.folder("sample"), self.scene.out)
        with self.assertRaisesRegex(ValueError, "scene not bound"):
            first.terrain.folder("another")

    def scope(self, scene, out):
        self.calls.append(out.name)

        def terrain(key):
            persist(out / "land.npz", **ground(scene.shape))
            save(out / "land.json", {})

        def objects(key):
            save(out / "buildings.json", [])
            save(out / "trees.json", [])
            np.save(out / "built.npy", np.zeros(scene.shape, bool))

        noop = lambda key: None
        return SimpleNamespace(
            terrain=SimpleNamespace(run=terrain),
            ob=SimpleNamespace(
                run=objects,
                data=lambda key: (None, ground(scene.shape), None),
                trees=lambda *args: [],
            ),
            ridge=SimpleNamespace(build=noop),
            facade=SimpleNamespace(run=noop),
            cars=SimpleNamespace(run=lambda key: save(out / "vehicles.json", [])),
            transport=None,
        )

    def prepare_maps(self):
        scene = self.scene
        shape = scene.shape
        save(scene.root / "semantic.json", {})
        for name in MAP_INPUTS:
            if name.endswith(".json"):
                save(scene.out / name, {})
            else:
                persist(scene.out / name)
        persist(scene.out / "grid.npz", aux=np.zeros((*shape, 7)), vote=np.zeros((*shape, 7)))
        persist(
            scene.out / "plane.npz",
            z=np.zeros(shape),
            grade=np.zeros(shape),
            good=np.ones(shape, bool),
            e=np.ones(shape, bool),
            v=np.zeros((*shape, 8)),
        )

    def test_explicit_and_legacy_scope_selectors(self):
        self.prepare_maps()
        with patch.object(builders, "materials", return_value=None):
            self.assertEqual(builders.build(self.scene, scope_fn=self.scope), self.out)
            expected = load(self.out / "pre_mesh.json")
            legacy = builders.clone(builders, scope=self.scope)
            self.assertEqual(legacy.build(self.scene), self.out)
        self.assertEqual(self.calls, ["base", "assembly"] * 2)
        self.assertEqual(expected, load(self.out / "pre_mesh.json"))
        for name in MAP_INPUTS:
            self.assertEqual(sha(self.scene.root / "base" / name), sha(self.scene.out / name))

    def prepare_solids(self):
        scene, out = self.scene, self.out
        out.mkdir()
        persist(out / "land.npz", **ground(scene.shape))
        save(scene.work / "extent.json", {})
        np.save(scene.work / "index.npy", np.tile(np.arange(scene.size), 2))
        np.save(scene.work / "height.npy", np.full(2 * scene.size, 4.0))
        np.save(scene.work / "offset.npy", np.array([0, scene.size, 2 * scene.size]))
        outline = sh.to_geojson(sh.box(1, 1, 4, 4))
        cap = sh.to_geojson(sh.box(2, 2, 3, 3))
        building = dict(
            id="house",
            cls="building",
            status="kept",
            center=[2.5, 2.5],
            bottom=0.0,
            top=5.0,
            polygon=outline,
            extras=[[cap, 6.0]],
        )
        tree = dict(
            id="plant",
            cls="tree",
            status="kept",
            center=[6, 6],
            radii=[1.0] * 12,
            lower=1.0,
            bottom=0.0,
            top=5.0,
        )
        lib = scene.root / "assets/vehicles"
        lib.mkdir(parents=True)
        persist(lib / "sedan.npz")
        save(lib / "library.json", dict(choices={"sedan": dict(sha256=sha(lib / "sedan.npz"))}))
        vehicle = dict(
            id="car", cls="vehicle", center=[5, 5], status="kept", template="sedan", frames=["a"]
        )
        for name, row in [("buildings", building), ("trees", tree), ("vehicles", vehicle)]:
            save(out / (name + ".json"), [row])

    def test_inventory_and_candidate_denominators(self):
        self.prepare_solids()
        with patch.object(builders, "P", self.scene.root):
            rows = builders.geometry(self.scene, self.out)
        self.assertEqual(rows[0]["support_per_view"], [36, 36])
        self.assertEqual(rows[2]["review"], ["single witness"])
        counts = load(self.out / "coarse.json")
        self.assertEqual(counts["whole"], dict(building=1, vehicle=1, tree=1))
        self.assertEqual(counts["visible"], dict(building=1, vehicle=0, tree=1))
        with np.load(self.out / "solids.npz") as data:
            self.assertEqual(set(data.files), {"housev", "housef", "plantv", "plantf"})
            self.assertEqual(data["housev"].dtype, np.float32)
            self.assertEqual(data["plantf"].dtype, np.int32)
            np.testing.assert_array_equal(data["housev"].max(0), [1.5, 1.5, 6.0])

    def test_changed_asset_fails_before_inventory(self):
        self.prepare_solids()
        (self.scene.root / "assets/vehicles/sedan.npz").write_bytes(b"changed")
        with (
            patch.object(builders, "P", self.scene.root),
            self.assertRaisesRegex(ValueError, "wrong asset"),
        ):
            builders.geometry(self.scene, self.out)
        self.assertFalse((self.out / "inventory.json").exists())
