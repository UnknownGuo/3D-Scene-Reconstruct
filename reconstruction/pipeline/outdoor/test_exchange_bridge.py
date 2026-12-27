"""Synthetic Outdoor readback and failure cases. No model cache or photographs needed."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from coreio import fingerprint, load, save, sha
from scene_pipeline.contracts import STRUCTURE_OUTPUTS
from scene_pipeline.delivery.surface import shared_heights, shore_tiles, surface_tiles


def _box(x, y, z):
    v = np.asarray(
        [[a * x, b * y, c * z] for c in (0, 1) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
        "f",
    )
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        f.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    return v, np.asarray(f, "i")


def _seal(root):
    save(
        root / "timeline/structure.json",
        {"sha": {name: sha(root / name) for name in STRUCTURE_OUTPUTS}, "execution": {"exit": 0}},
    )


def fixture(root, site="synthetic", *, applied=True, buildings=True, legacy=False):
    root = Path(root)
    out = root / "assembly"
    out.mkdir(parents=True)
    origin = {
        "latlon": [10.0, 20.0],
        "xy_per_degree": [100000.0, 110000.0],
        "alt": "rel_alt",
        "z_offset": 0.0,
        "source": "GNSS",
    }
    views = ["a.jpg", "b.jpg"]
    files = [
        {
            "name": name,
            "role": "model",
            "lat": 10.0,
            "lon": 20.0,
            "rel_alt": 20.0,
            "abs_alt": 70.0,
            "x": 0.0,
            "y": 0.0,
            "z": 20.0,
        }
        for name in views
    ]
    digest = fingerprint(files)
    save(root / "source.json", {"key": site, "files": files, "digest": digest, "origin": origin})
    save(
        root / "alignment.json",
        {"source": digest, "projection": origin, "transform": np.eye(4)[:3]},
    )
    save(root / "undistorted.json", {"images": dict.fromkeys(views, "synthetic")})
    extent = [-3, 13, 4, 20]
    shape = (32, 32)
    save(
        root / "geometry/extent.json",
        {"bounds": extent, "metric": origin, "spacing": 0.5, "shape": shape},
    )
    save(out / "domain.json", {"extent": extent, "views": views})
    save(out / "Scene.ui.json", {})
    save(root / "diagnostics/health.json", {})
    (out / "Scene.blend").write_bytes(b"synthetic hash target")
    land = {
        "h": np.zeros(shape, "f"),
        "level": np.full(shape, np.nan, "f"),
        "src": np.ones(shape, "u1"),
        "cls": np.full(shape, 5, "u1"),
        "w": np.zeros(shape, "u1"),
    }
    land["src"][0, :3] = [2, 3, 4]
    land["cls"][0, :3] = [2, 4, 0]
    land["h"][0, 0] = 1
    land["src"][-1, -2:] = 0
    land["w"][-1, -2:] = [2, 4]
    land["cls"][-1, -2:] = 6
    land["level"][-1, -2:] = -1
    np.savez(out / "land.npz", **land)
    keys, xyz, layers, index = [], [], [], []
    stats = Counter()

    def render(key, layer, faces):
        index.append(np.full(len(faces), len(keys), "i"))
        keys.append(key)
        xyz.append(faces.astype("f"))
        layers.append(np.full(len(faces), layer, "u1"))

    heights = shared_heights(land)
    for t in surface_tiles(land, heights):
        key = f"{t.layer + 1:02}_{t.level_index:02}_{t.y:03}_{t.x:03}"
        diagonal = [0, 1, 2, 0, 2, 3] if t.layer == 3 else [1, 2, 3, 1, 3, 0]
        render(key, t.layer, t.vertices[t.faces[:, diagonal].reshape(-1, 3)])
        stats[t.kind] += len(t.faces)
    for key, layer, _, faces in shore_tiles(land, heights):
        render(key, layer, faces)
        stats["shore"] += len(faces)
    rows, solids = [], {}
    if buildings:
        rows.append(
            {
                "id": "B001",
                "cls": "building",
                "status": "main",
                "mesh": "B001",
                "center": [5.0, 4.0],
                "bottom": 0.0,
                "top": 5.0,
                "frames": views,
                "extras": [],
                "polygon": json.dumps(
                    {"type": "Polygon", "coordinates": [[[1, 1], [9, 1], [9, 7], [1, 7], [1, 1]]]}
                ),
            }
        )
        solids["B001v"], solids["B001f"] = _box(4.0, 3.0, 5.0)
    tv, tf = _box(0.1, 0.1, 1.5)
    cv, cf = _box(1.0, 1.0, 2.0)
    for key, status in (("T001", "review"), ("T002", "candidate")):
        rows.append(
            {
                "id": key,
                "cls": "tree",
                "mesh": key,
                "center": [12, 12],
                "bottom": 0.0,
                "top": 3.5,
                "frames": views,
                "vertex_groups": [["主干", 0, 8], ["树冠", 8, 16]],
                "status": status,
                "review": "limited support",
            }
        )
        solids[key + "v"] = np.concatenate([tv, cv + [0, 0, 1.5]]).astype("f")
        solids[key + "f"] = np.concatenate([tf, cf + 8])
    body, body_f = _box(1.5, 0.6, 0.65)
    wheel, wheel_f = _box(0.2, 0.1, 0.4)
    wheels = [wheel + [x, y, 0] for x in (-1.0, 1.0) for y in (-0.65, 0.65)]
    car = np.concatenate([body + [0, 0, 0.45], *wheels])
    f = np.concatenate([body_f, *[wheel_f + 8 * j for j in range(1, 5)]])
    extra = {}
    for i in range(2):
        key = "V00" + str(i + 1)
        rot = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) if i else np.eye(3)
        target = [10 + 3 * i, 5]
        scale = [1.0, 1.0, 1.0 + i * 0.25]
        rows.append(
            {
                "id": key,
                "cls": "vehicle",
                "status": "main",
                "mesh": "sedan",
                "template": "sedan",
                "asset": "b" * 64,
                "center": target,
                "bottom": 0.0,
                "top": scale[2],
                "R": rot,
                "template_scale": scale,
                "frames": views,
            }
        )
        m = np.eye(4)
        m[:3, :3] = rot * scale
        m[:2, 3] = target
        if not legacy:
            extra[key + "_f"] = f
            extra[key + "_parts"] = np.repeat(np.arange(5), 12)
            extra[key + "_matrix"] = m
        render(key, 1, (car @ m[:3, :3].T + m[:3, 3])[f])
        stats["vehicle"] += len(f)
    for row in rows:
        if row["cls"] == "vehicle":
            continue
        key = row["id"]
        faces = solids[key + "f"]
        stats[row["cls"]] += len(faces)
        if row["status"] != "candidate":
            render(
                key,
                9 if row["status"] == "review" else 0,
                (solids[key + "v"] + [*row["center"], row["bottom"]])[faces],
            )
    np.savez(out / "solids.npz", **solids)
    np.savez(
        out / "render.npz",
        xyz=np.concatenate(xyz),
        id=np.asarray(keys),
        layer=np.concatenate(layers),
        index=np.concatenate(index),
        rgb=np.zeros((sum(map(len, xyz)), 3), "u1"),
        **extra,
    )
    save(out / "inventory.json", rows)
    whole = {"building": int(buildings), "tree": 2, "vehicle": 2}
    coarse = {
        "inventory": sha(out / "inventory.json"),
        "mesh_sha": sha(out / "solids.npz"),
        "height": sha(out / "land.npz"),
        "whole": whole,
        "visible": dict(whole, tree=1),
        "weak": [],
    }
    save(out / "coarse.json", coarse)
    blend = sha(out / "Scene.blend")
    save(
        out / "qa.json",
        {
            "sha": blend,
            "size": (out / "Scene.blend").stat().st_size,
            "objects": len(keys) + 1,
            "errors": [],
            "faces": stats,
            "summary": Counter(x["cls"] + "_" + x["status"] for x in rows),
            "contact": {"V001": [0.0] * 4, "V002": [0.0] * 4},
        },
    )
    structure = {"applied": applied, "source": digest, "old_scene": blend}
    if applied:
        np.savez(out / "section_evidence.npz", changes=np.zeros(shape, bool))
        structure.update(
            output_inventory=coarse["inventory"],
            ground=coarse["height"],
            demotion_map=sha(out / "section_evidence.npz"),
        )
    save(root / "structure.json", structure)
    _seal(root)
    return root


class BridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.root = fixture(self.path / "source")
        self.a = self.root / "assembly"
        self.dest = self.path / "exchange"

    def build(self, root=None):
        from scene_pipeline.bridge import build_exchange

        return build_exchange(root or self.root, self.dest, "synthetic", "test")

    def reject(self, error):
        with self.assertRaisesRegex(ValueError, error):
            self.build()
        self.assertFalse(self.dest.exists())

    def rewrite_render(self, change):
        path = self.a / "render.npz"
        with np.load(path) as archive:
            data = dict(archive)
        change(data)
        np.savez(path, **data)
        _seal(self.root)

    def test_roundtrip(self):
        from scene_pipeline.lod22.snapshot import resolve
        from scene_pipeline.welded import geo, scene_tools
        from scene_pipeline.welded.compiler import compile_scene
        from scene_pipeline.welded.exchange import read

        inputs = self.build()
        self.assertIsNone(inputs.lod22)
        snapshot = resolve(inputs)
        book = load(self.dest / "exchange.json")
        meta = compile_scene(snapshot, self.path / "release")
        self.assertEqual(meta["faces"], book["triangles"])
        self.assertEqual(book["visible"], {"building": 1, "tree": 1, "vehicle": 2})
        self.assertEqual([e["id"] for e in book["candidates"]], ["T002"])
        self.assertEqual(book["whole"], {"building": 1, "tree": 2, "vehicle": 2})
        self.assertNotIn("T002", meta["entities"])
        chart = load(inputs.geo_transform)
        self.assertEqual(chart["model_shift_m"], [-3.0, 4.0, 0.0])
        self.assertEqual(geo.to_local(10.0, 20.0, 70.0, source=chart), (3.0, -4.0, 20.0))
        p = [12.0, 15.0, 2.0]
        np.testing.assert_allclose(
            geo.enu_to_local(*geo.to_enu(*p, source=chart), source=chart), p, atol=1e-6
        )
        data = read(snapshot.parts[0].path)
        with np.load(self.a / "render.npz") as source:
            expected = source["xyz"][np.isin(source["layer"], [3, 4, 5, 6, 7, 8])]
        self.assertCountEqual(map(bytes, data["v"][data["f"]].astype("f")), map(bytes, expected))
        self.assertEqual(set(data["groups"]), {3, 4, 5, 6, 7, 8, 11, 12})
        self.assertEqual(set(data["mat"]), {"asphalt", "water", "soil_dry", "grass", "soil_wet"})
        self.assertEqual(set(data["evidence"]), {"observed", "inferred", "placeholder"})
        rt = self.path / "release" / "rt"
        self.assertEqual(set(scene_tools.assembly("T001", rt)), {"T001", "T001_trunk"})
        self.assertEqual(len(scene_tools.assembly("V002", rt)), 5)
        cars = [row for row in meta["objects"] if row["id"] in ("V001", "V002")]
        self.assertEqual(cars[0]["prototype"], cars[1]["prototype"])
        self.assertTrue(all(t["instance_residual_m"] < 0.0005 for t in cars))
        self.assertEqual(cars[1]["transform"][2][2], 1.25)

    def test_legacy_readback_no_buildings(self):
        from scene_pipeline.lod22.snapshot import resolve
        from scene_pipeline.welded.compiler import compile_scene

        source = fixture(self.path / "legacy", applied=False, buildings=False, legacy=True)
        inputs = self.build(source)
        self.assertEqual(load(inputs.base / inputs.site / "ready.json")["objects"], [])
        meta = compile_scene(resolve(inputs), self.path / "release")
        self.assertNotIn("building", meta["solid_counts"])

    def test_no_overwrite(self):
        self.build()
        before = sha(self.dest / "exchange.json")
        with self.assertRaisesRegex(ValueError, "fresh exchange"):
            self.build()
        self.assertEqual(before, sha(self.dest / "exchange.json"))

    def test_coarse_binding(self):
        p = self.a / "coarse.json"
        save(p, dict(load(p), height="wrong"))
        self.reject("coarse hashes")

    def test_structure_binding(self):
        p = self.root / "structure.json"
        save(p, dict(load(p), ground="wrong"))
        _seal(self.root)
        self.reject("structure revision")

    def test_unverified_scene(self):
        p = self.a / "qa.json"
        save(p, dict(load(p), errors=["failed"]))
        self.reject("structure outputs")
        _seal(self.root)
        self.reject("failed Blender")

    def test_missing_terrain_cell(self):
        def duplicate(data):
            data["xyz"][1] = data["xyz"][0]

        self.rewrite_render(duplicate)
        self.reject("tile overlap")

    def test_moved_top(self):
        def move(data):
            data["xyz"][0, 0, 2] += 1

        self.rewrite_render(move)
        self.reject("tile height")

    def test_moved_shore(self):
        def move(data):
            row = np.flatnonzero(np.char.startswith(data["id"], "shore_"))[0]
            data["xyz"][data["index"] == row, :, 2] += 1

        self.rewrite_render(move)
        self.reject("shore mismatch")

    def test_moved_vehicle(self):
        def move(data):
            data["V001_matrix"][0, 3] += 1

        self.rewrite_render(move)
        self.reject("vehicle transform")

    def test_partial_instance(self):
        self.rewrite_render(lambda data: data.pop("V001_f"))
        self.reject("partial instance")

    def test_denominators(self):
        path = self.a / "coarse.json"
        counts = load(path)
        counts["whole"]["tree"] -= 1
        save(path, counts)
        self.reject("inventory whole")

    def test_foreign_view(self):
        path = self.a / "domain.json"
        save(path, dict(load(path), views=["unregistered.jpg"]))
        self.reject("modelling view")

    def test_grid_extent(self):
        path = self.a / "domain.json"
        save(path, dict(load(path), extent=[0, 16, 0, 16]))
        self.reject("grid domain")

    def test_native_capture(self):
        from types import SimpleNamespace

        from scene_pipeline.delivery.reader import world_mesh

        class Sequence:
            def __init__(self, **fields):
                self.fields = fields

            def __len__(self):
                return len(next(iter(self.fields.values())))

            def foreach_get(self, k, out):
                out[:] = self.fields[k].ravel()

        v, f = _box(2.0, 1.0, 1.0)
        mesh = SimpleNamespace(
            vertices=Sequence(co=v),
            polygons=Sequence(material_index=np.zeros(len(f), int)),
            loop_triangles=Sequence(vertices=f, polygon_index=np.arange(len(f))),
            materials=[SimpleNamespace(name="00")],
            calc_loop_triangles=lambda: None,
        )
        matrix = np.eye(4)
        matrix[:3, 3] = [2.0, 3.0, 4.0]
        ob = SimpleNamespace(data=mesh, name="V001", matrix_world=matrix)
        instance = {}
        _, _, xyz, _ = world_mesh(ob, [[0, 0, 0]], instance=instance)
        np.testing.assert_array_equal(instance["V001_f"], f)
        np.testing.assert_array_equal(instance["V001_matrix"], matrix)
        np.testing.assert_array_equal(xyz, v[f] + matrix[:3, 3])

    def test_unchanged_revision_must_bind_scene(self):
        p = self.root / "structure.json"
        save(p, dict(load(p), applied=False, old_scene="wrong"))
        _seal(self.root)
        self.reject("unchanged scene")

    def test_missing_absolute_height(self):
        source = load(self.root / "source.json")
        for row in source["files"]:
            row["abs_alt"] = None
        source["digest"] = fingerprint(source["files"])
        save(self.root / "source.json", source)
        for name in ("alignment.json", "structure.json"):
            p = self.root / name
            save(p, dict(load(p), source=source["digest"]))
        _seal(self.root)
        self.reject("absolute elevation")

    def test_failed_execution(self):
        p = self.root / "timeline/structure.json"
        save(p, dict(load(p), execution={"exit": 1}))
        self.reject("failed structure stage")

    def test_inconsistent_component(self):
        def split(data):
            data["V001_parts"][0] = 1

        self.rewrite_render(split)
        self.reject("invalid solid")

    def test_vehicle_labels_and_source_hash(self):
        from scene_pipeline.delivery.reader import vehicle_parts

        v, f = _box(1.0, 1.0, 1.0)
        path = self.path / "asset.npz"
        names = np.repeat(["body", "wheel1"], len(v))
        np.savez(path, v=np.concatenate([v, v + [2.0, 0, 0]]), names=names)
        parts = vehicle_parts(path, sha(path), np.concatenate([f, f + len(v)]))
        np.testing.assert_array_equal(parts, np.repeat([0, 1], len(f)))
        with self.assertRaisesRegex(ValueError, "template changed"):
            vehicle_parts(path, "wrong", f)
        with self.assertRaisesRegex(ValueError, "mixed vehicle"):
            vehicle_parts(path, sha(path), np.array([[0, 1, 8]]))
