"""Synthetic exchange products, with no dependency on images, GPU tools, or archived scripts."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha
from scene_pipeline.lod22.snapshot import Inputs, resolve
from scene_pipeline.welded.compiler import compile_scene
from scene_pipeline.welded.exchange import put
from scene_pipeline.welded.release import Tools, check_pair, publish
from scene_pipeline.welded.rtmodel import FACETS, readmesh


def fixture(root, *, buildings=True, trees=True, extent=10.,
            ground_material=("soil_dry", "asphalt"), ground_evidence="observed"):
    """Construct an editable terrain, two shared prototypes and an optional two-building cohort."""
    site = "synthetic"
    spec = Inputs(
        site,
        "Synthetic",
        root / "terrain",
        root / "base",
        root / "objects",
        root / "geo_transform.json",
        root / "replacements",
    )
    save(
        spec.geo_transform,
        dict(
            projection=dict(
                type="linear_degree",
                latlon_zero_deg=[0, 0],
                metres_per_lon_lat_degree=[111320, 110574],
            ),
            local_zero_lat_lon_h=[0, 0, 0],
            model_shift_m=[0, 0, 0],
            vertical=dict(photo_absolute_at_metric_zero_m=0),
            ecef_origin_m=[6378137, 0, 0],
            ecef_to_enu_rotation=[[0, 1, 0], [0, 0, 1], [1, 0, 0]],
        ),
    )
    terrain = put(
        spec.terrain,
        site,
        "Terrain",
        "terrain",
        [[0, 0, 0], [extent, 0, 0], [extent, extent, 0], [0, extent, 0]],
        [[0, 1, 2], [0, 2, 3]],
        ground_material,
        ground_evidence,
    )
    terrain_sha = sha(terrain)
    save(terrain.parent / "ready.json", dict(site=site, sha256=terrain_sha))
    triangles = [[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]]

    def solid(folder, name, x, height, kind="building"):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, height]]) + [x, 1, 0]
        transform = np.eye(4)
        transform[:3, 3] = [x, 1, 0]
        path = put(
            folder,
            site,
            name,
            kind,
            vertices,
            triangles,
            ["concrete", "tile", "concrete", "concrete"],
            "inferred",
            groups=[1, 2, 1, 3],
            meta=dict(group_names={"1": "wall", "2": "roof", "3": "base"}),
            transform=transform,
            prototype="tree" if kind == "canopy" else None,
        )
        return dict(id=name, kind=kind, sha256=sha(path))

    def book(folder, rows, **kwargs):
        save(
            folder / site / "ready.json",
            dict(site=site, objects=rows, n=len(rows), terrain_sha=terrain_sha, **kwargs),
        )

    book(
        spec.objects,
        [solid(spec.objects, "Oak", 6, 1, "canopy"), solid(spec.objects, "Elm", 8, 1, "canopy")] if trees else [],
    )
    base = []
    changed = []
    decisions = []
    if buildings:
        base = [solid(spec.base, "First", 1, 1), solid(spec.base, "Second", 3, 1)]
        changed = [solid(spec.lod22, "First", 1, 2)]
        decisions = [
            dict(
                id="First",
                replace=True,
                base_sha=base[0]["sha256"],
                sha256=changed[0]["sha256"],
                mode="refit",
                method="planes",
                reasons=["lower_3d_residual"],
            ),
            dict(
                id="Second",
                replace=False,
                base_sha=base[1]["sha256"],
                reasons=["no_supported_improvement"],
            ),
        ]
    book(spec.base, base)
    trace = spec.lod22 / site / "decisions.json"
    save(trace, dict(site=site, terrain_sha=terrain_sha, decisions=decisions))
    book(spec.lod22, changed, n_source=len(base), decision_sha=sha(trace))
    return spec


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = fixture(self.root)

    def modify_decisions(self, change):
        folder = self.spec.lod22 / self.spec.site
        path = folder / "decisions.json"
        trace = load(path)
        change(trace["decisions"])
        save(path, trace)
        ready = folder / "ready.json"
        save(ready, dict(load(ready), decision_sha=sha(path)))

    def test_overlay_and_fallback(self):
        base = compile_scene(resolve(replace(self.spec, lod22=None)), self.root / "one")
        full = compile_scene(resolve(self.spec), self.root / "two")
        self.assertEqual(base["building_updates"], [])
        self.assertEqual(full["building_updates"], ["First"])
        self.assertEqual(list(base["entities"]), list(full["entities"]))
        self.assertEqual(
            full["entities"]["Second"]["stage2"]["reasons"], ["no_supported_improvement"]
        )
        self.assertEqual(full["solid_counts"]["building"], 2)
        for name in ("First", "Second", "Oak", "Elm"):
            mesh = Path("rt/meshes") / (name + ".ply")
            self.assertEqual(
                sha(self.root / "one" / mesh) == sha(self.root / "two" / mesh), name != "First"
            )

    def test_exchange_does_not_convert_false_to_observed(self):
        for label, material, evidence in (("bad-evidence", [1, 3], [False, 3]),
                                          ("bad-material", [True, 3], [0, 3])):
            dest = self.root/label
            with self.subTest(label=label), self.assertRaises(ValueError):
                source = fixture(dest, trees=False, buildings=False,
                                 ground_material=material, ground_evidence=evidence)
                report = compile_scene(resolve(source), dest/"export")
                self.fail("accepted false labels: " + str(report["terrain"]["evidence"]))
            with self.subTest(label=label, manifest=True):
                self.assertFalse((dest/"export/rt/manifest.json").exists())
        for mode, evidence in (("codes", [0, 3]), ("names", np.array(["observed", "unknown"], object))):
            dest = self.root/mode
            source = fixture(dest, trees=False, buildings=False,
                             ground_material=[1, 3], ground_evidence=evidence)
            report = compile_scene(resolve(source), dest/"export")
            self.assertEqual(report["terrain"]["evidence"]["area_fraction"]["observed"], .5)
            self.assertEqual(report["terrain"]["evidence"]["faces"]["unknown"], 1)
            labels = np.fromfile(dest/"export/rt/faces.bin", dtype=FACETS)
            self.assertEqual(sorted(labels["material"]), [1, 3])
            self.assertEqual(sorted(labels["evidence"]), [0, 3])

    def test_missing_faces_never_contribute_observed_area(self):
        for tag, values, flags in (
                ("zero", [0, 3], [True, False]), ("nonzero", [0, 3], [False, True]),
                ("names", ["observed", "unknown"], [True, False])):
            dest = self.root/tag
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "masked"):
                source = fixture(dest, trees=False, buildings=False, ground_material=[1, 3],
                                 ground_evidence=np.ma.array(values, mask=flags))
                report = compile_scene(resolve(source), dest/"export")
                self.fail("compiled incomplete evidence " + str(report["terrain"]["evidence"]))
            with self.subTest(tag=tag, published=True):
                self.assertFalse((dest/"export/rt/manifest.json").exists())

        for i, data in enumerate(([0, 3], ["observed", "unknown"])):
            dest = self.root/("complete"+str(i))
            source = fixture(dest, trees=False, buildings=False,
                             ground_material=np.ma.array([1, 3], mask=False),
                             ground_evidence=np.ma.array(data, mask=False))
            report = compile_scene(resolve(source), dest/"export")
            self.assertEqual(report["terrain"]["evidence"]["area_fraction"]["observed"], .5)
            self.assertEqual(report["terrain"]["evidence"]["faces"]["unknown"], 1)

    def test_welded_face_layout(self):
        md = compile_scene(resolve(self.spec), self.root / "out")
        rt = self.root / "out/rt"
        self.assertEqual(md["mode"], "welded")
        self.assertEqual(md["solver_options"], dict(diffraction=True, edge_diffraction=False))
        self.assertEqual(md["entities"]["First"]["children"], ["First"])
        self.assertEqual(md["faces"], 18)
        labels = np.fromfile(rt / "faces.bin", dtype=FACETS)
        self.assertEqual(len(labels), 18)
        shape = next(o for o in md["objects"] if o["id"] == "First")
        start = shape["face_start"]
        self.assertEqual(len(np.unique(labels[start : start + 4]["material"])), 2)
        self.assertEqual(readmesh(rt / shape["mesh"])[1].shape, (4, 3))
        with np.load(rt / "topology/prototypes.npz") as z:
            self.assertEqual(z.files, ["tree"])

    def test_ply_rejects_invalid_counts_and_body(self):
        from scene_pipeline.welded.rtmodel import storemesh

        path = self.root / "test.ply"
        storemesh(path, np.eye(3), [[0, 1, 2]])
        raw = path.read_bytes()
        for bad in (raw.replace(b"vertex 3", b"vertex -1"),
                    raw.replace(b"vertex 3", b"vertex 99999999999999"),
                    raw.replace(b"face 1", b"face 0"),
                    raw[:-13] + b"\x02" + raw[-12:],
                    raw[:-4] + np.array([3], "<i4").tobytes(),
                    raw[:-49] + np.array([np.nan], "<f4").tobytes() + raw[-45:]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                readmesh(path)

    def test_empty_building_roster(self):
        spec = fixture(self.root / "empty", buildings=False)
        md = compile_scene(resolve(spec), self.root / "out")
        self.assertEqual(md["building_updates"], [])
        self.assertEqual(md["entity_count"], 3)

    def test_missing_decision_is_not_fallback(self):
        self.modify_decisions(lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "roster"):
            resolve(self.spec)

    def test_duplicate_decision(self):
        self.modify_decisions(lambda rows: rows.append(rows[0]))
        with self.assertRaisesRegex(ValueError, "duplicate decision"):
            resolve(self.spec)

    def test_rejected_id_cannot_be_replaced(self):
        self.modify_decisions(lambda rows: rows[0].update(replace=False))
        with self.assertRaisesRegex(ValueError, "representation mismatch"):
            resolve(self.spec)

    def test_stale_base(self):
        self.modify_decisions(lambda rows: rows[0].update(base_sha="not current"))
        with self.assertRaisesRegex(ValueError, "stale baseline"):
            resolve(self.spec)

    def test_changed_mesh(self):
        snap = resolve(self.spec)
        snap.parts[-1].path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "snapshot mismatch"):
            compile_scene(snap, self.root / "out")

    def test_checker_failure_does_not_publish(self):
        folder = self.root / "out"
        with patch(
            "scene_pipeline.welded.release.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "check"),
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                publish(self.spec, folder, Tools("blender", "python"))
        self.assertFalse((folder / self.spec.site).exists())
        with self.assertRaises(FileExistsError):
            publish(self.spec, folder, Tools("blender", "python"))

    def test_existing_release_untouched(self):
        folder = self.root / "out"
        marker = folder / self.spec.site / "original"
        marker.parent.mkdir(parents=True)
        marker.write_bytes(b"kept")
        with self.assertRaisesRegex(ValueError, "new destination"):
            publish(self.spec, folder, Tools("blender", "python"))
        self.assertEqual(marker.read_bytes(), b"kept")

    def test_legacy_receipts_and_explicit_count(self):
        path = self.spec.base / self.spec.site / "ready.json"
        original = load(path)
        book = load(path)
        del book["objects"][0]["kind"]
        save(path, book)
        self.assertEqual(len(resolve(replace(self.spec, lod22=None)).parts), 5)
        save(path, original)
        path = self.spec.lod22 / self.spec.site / "ready.json"
        book = load(path)
        del book["n"]
        save(path, book)
        self.assertEqual(len(resolve(self.spec).decisions), 2)
        save(path, dict(book, n=0))
        with self.assertRaisesRegex(ValueError, "builder count"):
            resolve(self.spec)

    def test_trace_is_private_and_not_in_the_payload(self):
        work = self.root / "release"
        trace = self.root / "private"
        compile_scene(resolve(self.spec), work, trace_root=trace)
        manifest = work / "rt/manifest.json"
        ledger = load(trace / sha(manifest) / "links.json")
        self.assertEqual(set(ledger["sources"]), set(load(manifest)["entities"]))
        self.assertNotIn(str(self.root), manifest.read_text())
        self.assertFalse(list(work.rglob("links.json")))
        invalid = self.root / "unsafe"
        with self.assertRaisesRegex(ValueError, "outside"):
            compile_scene(resolve(self.spec), invalid, trace_root=invalid / "links")

    def test_checks_are_bound_to_the_delivered_files(self):
        work = self.root / "out"
        md = compile_scene(resolve(self.spec), work)
        rt = work / "rt"
        model = work / "model.blend"
        model.write_bytes(b"synthetic")
        shared = dict(status="pass", scope="scene", stage=2, site=self.spec.site)
        files = (
            "geo.py",
            "geo_transform.json",
            "materials.json",
            "manifest.json",
            "scene.xml",
            "scene_tools.py",
            "rtmodel.py",
        )
        hashes = {name: sha(rt / name) for name in files}
        save(
            work / "rt_check.json",
            dict(
                shared,
                file_sha256=hashes,
                faces=md["faces"],
                mesh_id_count=md["object_count"],
                merge_shapes=False,
                all_positions_bitwise=True,
                all_indices_bitwise=True,
            ),
        )
        save(
            work / "blend_check.json",
            dict(
                shared,
                model_sha256=sha(model),
                manifest_sha256=hashes["manifest.json"],
                rt_faces=md["faces"],
                full=md["object_count"],
                finite_geometry=True,
                all_layers_world=True,
                max_vertex_m=0.,
                topology_match=True,
                colors_match=True,
                terrain_all_faces_once=True,
            ),
        )
        check_pair(work)
        for file, fields in (
            ("rt_check.json", ("all_positions_bitwise", "all_indices_bitwise")),
            ("blend_check.json", ("topology_match", "colors_match", "terrain_all_faces_once", "all_layers_world")),
        ):
            path = work / file
            receipt = load(path)
            for field in fields:
                for bad in (False, "false", 0, 1, None):
                    save(path, {**receipt, field: bad})
                    with self.subTest(flag=field, value=bad), self.assertRaises(ValueError):
                        check_pair(work)
            save(path, receipt)
        report = work / "blend_check.json"
        verified = load(report)
        legacy = dict(verified)
        del legacy["finite_geometry"]
        for change in [legacy, *(dict(verified, max_vertex_m=v)
                                for v in (None, False, -1, 0.0005, 3., np.nan, np.inf))]:
            with self.subTest(report=change):
                report.write_text(json.dumps(change))
                with self.assertRaisesRegex(ValueError, "vertex"):
                    check_pair(work)
        save(report, verified)
        tires = work / "tire_clearance.json"
        original = tires.read_bytes()
        tires.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "tire clearance"):
            check_pair(work)
        options = work / "load_options.json"
        settings = load(options)
        for field in ("result", "a5_vehicle_contact"):
            with self.subTest(tampered=field):
                report = json.loads(original)
                report[field]["status"] = "PASS"
                save(tires, report)
                save(options, dict(settings, tire_clearance_sha256=sha(tires)))
                with self.assertRaisesRegex(ValueError, "unbound tire"):
                    check_pair(work)
        save(options, settings)
        tires.write_bytes(original)
        for name in (
            "materials.json",
            "geo_transform.json",
            "faces.bin",
            "topology/surface.npz",
            "topology/prototypes.npz",
            "meshes/First.ply",
            "topology/Terrain.ply",
        ):
            with self.subTest(name=name):
                path = rt / name
                before = path.read_bytes()
                path.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
                try:
                    with self.assertRaises(ValueError):
                        check_pair(work)
                finally:
                    path.write_bytes(before)
        for name in ("meshes/First.ply", "topology/Terrain.ply"):
            path = rt / name
            raw = path.read_bytes()
            for changed in (
                raw.replace(b"float x", b"float z").replace(b"float z\nelement", b"float x\nelement"),
                raw.replace(b"float y", b"int y"),
                raw.replace(b"uchar int", b"uchar uint"),
                raw.replace(b"element vertex", b"element points"),
                raw.replace(b"element face", b"element quad"),
                raw[:-1],
                raw + b"extra",
            ):
                with self.subTest(mesh=name, header=changed[:170]):
                    self.assertNotEqual(changed, raw)
                    path.write_bytes(changed)
                    try:
                        with self.assertRaises(ValueError):
                            check_pair(work)
                    finally:
                        path.write_bytes(raw)
        options = work / "load_options.json"
        old = load(options)
        for flag, value in [("edge_diffraction", 0), ("edge_diffraction", 0.0), ("diffraction", 1)]:
            with self.subTest(flag=flag, value_type=type(value)):
                save(options, dict(old, path_solver=dict(old["path_solver"], **{flag: value})))
                with self.assertRaisesRegex(ValueError, "load options"):
                    check_pair(work)
        save(options, old)
        check_pair(work)
        for name, value in [("xml", "other.xml"), ("merge_shapes", True), ("path_solver", {})]:
            with self.subTest(option=name):
                save(options, {**old, name: value})
                with self.assertRaises(ValueError):
                    check_pair(work)

    def test_terrain_replay_preserves_prior_decisions(self):
        site = self.spec.site
        trace = self.spec.lod22 / site / "decisions.json"
        data = load(trace)
        current = data["terrain_sha"]
        data["terrain_sha"] = "previous"
        eligibility = []
        for row in data["decisions"]:
            review = self.root / (row["id"] + ".json")
            save(review, dict(trials=[]))
            row.update(review=str(review), review_sha=sha(review), trials=[])
            eligibility.append(
                dict(
                    id=row["id"],
                    replace=row["replace"],
                    mode=row.get("mode"),
                    point_masks_equal=True,
                    checks=[],
                )
            )
        save(trace, data)
        for directory in [self.spec.base, self.spec.lod22]:
            path = directory / site / "ready.json"
            book = load(path)
            witness = path.with_name("recheck.json")
            checked = [
                dict(
                    id=r["id"],
                    unchanged=True,
                    precision="32+64",
                    distance_to_changed_cells=1.0,
                    closure=dict(worst=0.0),
                )
                for r in book["objects"]
            ]
            save(
                witness,
                dict(
                    site=site,
                    old_terrain="previous",
                    new_terrain=current,
                    min_distance=1.0,
                    changed_area_m2=1.0,
                    objects=checked,
                    adjacency=dict(n=2, intersections=[]),
                    eligibility=eligibility,
                ),
            )
            book.update(
                original_terrain_sha="previous",
                terrain_recheck=str(witness),
                terrain_recheck_sha=sha(witness),
            )
            if directory == self.spec.lod22:
                book["decision_sha"] = sha(trace)
            save(path, book)
        snapshot = resolve(self.spec)
        self.assertEqual(snapshot.terrain_replay["source_terrain_sha"], "previous")
        self.assertEqual(snapshot.terrain_replay["terrain_sha"], current)
        with self.subTest("changed review"):
            save(self.root / "First.json", dict(trials=[{}]))
            with self.assertRaisesRegex(ValueError, "review binding"):
                resolve(self.spec)
        with self.subTest("changed terrain check"):
            save(witness, {})
            with self.assertRaisesRegex(ValueError, "untrusted terrain replay"):
                resolve(self.spec)
