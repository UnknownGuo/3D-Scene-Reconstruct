import json
import shutil
import numpy as np
from plyfile import PlyData, PlyElement
import unittest
from pathlib import Path
from unittest.mock import patch

import fusion_probe
import fusion_resume
from coreio import load, save, sha


def result(program, model, dest):
    cmd = [str(program), "stereo_fusion", "--workspace_path", str(model), "--input_type",
           "geometric", "--output_path", str(dest), "--StereoFusion.num_threads", "6",
           "--StereoFusion.use_cache", "1", "--StereoFusion.cache_size", "6"]
    vis = Path(str(dest) + ".vis")
    vis.write_bytes(b"visibility")
    return dict(exit=0, cmd=cmd), dict(
        points=PlyData.read(dest)["vertex"].count, cloud=sha(dest), visibility=sha(vis),
        cameras=len((model / "stereo/fusion.cfg").read_text().splitlines()))


def release_files(root):
    for rel in ("geometry/extent.json", "assembly/inventory.json", "assembly/land.npz",
                "assembly/solids.npz", "assembly/render.npz", "assembly/Scene.blend",
                "semantic.json"):
        save(root / rel, {})
    save(root / "assembly/qa.json", dict(errors=[], sha=sha(root/"assembly/Scene.blend")))
    save(root / "assembly/Scene.ui.json", {"0": {}, "1": {}, "2": {}})
    save(root / "agent/result.json", {"status": "abstain"})


class ReachedObservation(Exception):
    pass


class FusionScope(unittest.TestCase):
    def setUp(self):
        from test_recovery_bindings import WorkingSet
        fixture = WorkingSet()
        fixture.names = [f"frame{i}.jpg" for i in range(9)]
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.root = fixture.root
        self.folder = fixture.path
        self.control = self.folder / "checks/site/trial"
        (self.folder / "fusion_probe.py").write_bytes(Path(fusion_probe.__file__).read_bytes())
        for k in ("inputs.json", "ready.json"):
            save(self.root / k, {"test": "fixture"})
        self.native = self.folder / "native"
        self.engine = self.folder / "mapped"
        self.native.write_bytes(b"native")
        self.engine.write_bytes(b"mapped")
        save(self.folder / "verified.json", {"program": sha(self.engine)})
        for module in [fusion_probe, fusion_resume]:
            for name, value in {"COL": self.native, "X": self.folder,
                                "path_for": lambda *args: self.root,
                                "binary": lambda build: self.engine}.items():
                self.enterContext(patch.object(module, name, value))

        def invoke(engine, model, dest, log):
            vertices = np.zeros(5, dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")])
            PlyData([PlyElement.describe(vertices, "vertex")]).write(dest)
            return result(engine, model, dest)

        self.enterContext(patch.object(fusion_probe, "invoke", invoke))
        self.invoke = self.enterContext(patch.object(fusion_resume, "invoke", side_effect=invoke))
        self.stage = self.fixture.staged()

    @staticmethod
    def bind_handoff(root):
        """Add the solver artifacts to the small cache-only fixture."""
        from test_job_fixtures import matched_db, write_metric, depth_job
        alignment = root / "alignment.json"
        original = load(alignment) if alignment.exists() else {}
        matched_db(root)
        path = root / "dense_plan.json"
        write_metric(root, load(path)["images"])
        save(alignment, {**load(alignment), **original})
        save(path, dict(load(path), alignment=sha(alignment)))
        depth = root / "depth.json"
        save(depth, dict(load(depth), execution=depth_job(root)))

    def prepare_mapped(self):
        self.bind_handoff(self.root)
        shutil.rmtree(self.stage)
        self.stage = self.fixture.staged()

    def test_mapped_source_must_be_current_before_execution(self):
        self.prepare_mapped()
        self.probe()
        alignment = self.root / "alignment.json"
        prior = alignment.read_bytes()
        save(alignment, dict(load(alignment), scale=1.01))
        with self.assertRaisesRegex(ValueError, "wrong dense inputs"):
            self.execute()
        self.invoke.assert_not_called()
        self.assertFalse((self.root / "restart/run").exists())
        alignment.write_bytes(prior)
        self.execute()
        self.invoke.assert_called_once()

    def probe(self):
        fusion_probe.probe("site", "batch", "build", "trial", "direct", 0)

    def execute(self):
        fusion_resume.execute("site", self.root.name, "cache", "build", "run", "site/trial")

    def test_same_site_is_not_authority_for_a_different_trial(self):
        self.prepare_mapped()
        self.probe()
        self.invoke.side_effect = AssertionError("fusion invoked with stale comparison")
        original = self.control / "comparison.json"
        proof = json.loads(original.read_text())
        for field in ("source", "config", "code", "scope"):
            save(original, {**proof, field: "wrong"})
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.execute()
            self.invoke.assert_not_called()
        save(original, proof)
        for filename in ("depth.json", "dense_plan.json", "mvs/stereo/fusion.cfg"):
            path = self.root / filename
            data = path.read_bytes()
            path.write_bytes(data + (b" " if filename.endswith(".json") else b"c.jpg\n"))
            with self.subTest(filename=filename), self.assertRaises(ValueError):
                self.execute()
            path.write_bytes(data)
            self.invoke.assert_not_called()
        old = self.root
        self.root = self.root.rename(self.root.with_name("other"))
        with self.assertRaises(ValueError):
            self.execute()
        self.root = self.root.rename(old)
        self.invoke.assert_not_called()

    def test_current_control_executes_and_publishes(self):
        self.prepare_mapped()
        self.probe()
        self.execute()
        self.invoke.assert_called_once()
        self.assertEqual(json.loads((self.root / "fusion.json").read_text())["points"], 5)

    def test_mapped_publication_reopens_as_lod22_survey(self):
        import pycolmap
        import fusion_storage
        from scene_pipeline.calibration import calibration
        from scene_pipeline.lod22.observations import Survey
        from test_lod22_flow import survey
        self.root = root = survey(self.root.with_name("survey"), site="site")
        mvs = root / "mvs"
        self.bind_handoff(root)
        old = root / "fusion.json"
        from scene_pipeline.calibration import dense_sources
        save(old, dict(load(old), params=sha(root / "dense_plan.json"), inputs=dense_sources(root)))
        before = Survey(root)
        native = (mvs / "fused.ply").rename(self.folder / "fixture.ply")
        (root / "fusion.json").unlink()
        pycolmap.Reconstruction(mvs / "sparse").write_binary(mvs / "sparse")
        undistorted = root / "undistorted.json"
        save(undistorted, dict(load(undistorted), calibration=calibration(mvs)))
        normals = mvs / "stereo/normal_maps"
        normals.mkdir()
        depth = load(root / "depth.json")
        for r in depth["frames"]:
            normal = normals / (r["name"] + ".geometric.bin")
            normal.write_bytes(b"256&256&3&" + np.zeros((3, 256, 256), "<f4").tobytes())
            r["n_sha"] = sha(normal)
        save(root / "depth.json", depth)
        cfg = mvs / "stereo/fusion.cfg"
        cfg.write_text("".join(n + "\n" for n in load(root / "dense_plan.json")["images"]))
        self.fixture.root, self.fixture.model = root, mvs
        cache = self.fixture.staged()
        # The NVMe staging format selects the binary reconstruction only.
        for txt in (cache / "mvs/sparse").glob("*.txt"):
            txt.unlink()
        self.assertEqual(fusion_storage.ready(root, "cache"), cache)

        def produce(engine, model, dest, log):
            shutil.copyfile(native, dest)
            return result(engine, model, dest)

        with patch.object(fusion_probe, "invoke", produce):
            self.probe()
        self.invoke.side_effect = produce
        self.execute()
        after = Survey(root)
        for key in ("point_count", "n_cameras", "calibration_sha", "cloud_sha"):
            self.assertEqual(before.proof[key], after.proof[key])

    def test_only_real_outputs_and_serialized_commands_authorize_run(self):
        self.prepare_mapped()
        self.probe()
        original = self.control / "comparison.json"
        proof = load(original)
        for index, field, bad in (("output", "cloud", None), ("output", "visibility", ""),
                                  ("command", "cmd", ["echo", "success"]),
                                  ("output", "points", 6), ("output", "points", 5.0)):
            trial = load(original)
            for entry in trial["tests"].values():
                entry[index][field] = bad
            save(original, trial)
            with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                self.execute()
            save(original, proof)
        for f in ("original.ply", "mapped.ply", "original.ply.vis", "mapped.ply.vis"):
            path = self.control / f
            old = path.read_bytes()
            path.write_bytes(old + b"x")
            with self.subTest(file=f), self.assertRaises(ValueError):
                self.execute()
            path.write_bytes(old)
        self.invoke.assert_not_called()

    def test_mutation_during_direct_or_staged_probe(self):
        invoke = fusion_probe.invoke
        for mode, base in (("direct", self.root), ("cache", self.stage)):
            path = base / "mvs/stereo/depth_maps/frame0.jpg.geometric.bin"
            original = path.read_bytes()

            def mutate(*args):
                out = invoke(*args)
                path.write_bytes(b"changed")
                return out

            with patch.object(fusion_probe, "invoke", mutate), self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    fusion_probe.probe("site", "batch", "build", mode, mode, 0)
                self.assertFalse((self.control.parent / mode / "comparison.json").exists())
            path.write_bytes(original)

    def test_selected_prefix_is_useful_but_not_a_whole_reference(self):
        self.prepare_mapped()
        fusion_probe.probe("site", "batch", "build", "trial", "cache", 8)
        with self.assertRaises(ValueError):
            fusion_resume.repeat("site", "batch", "trial", "build", "repeat")
        self.invoke.assert_not_called()
        self.execute()
        self.invoke.assert_called_once()

    def test_repeat_validates_its_reference_and_native_pair(self):
        self.prepare_mapped()
        self.probe()
        fusion_resume.repeat("site", "batch", "trial", "build", "repeat")
        proof = self.control / "comparison.json"
        data = proof.read_bytes()
        proof.write_bytes(data + b"\n")
        args = ("site", "batch", "cache", "build", "release", "site/repeat")
        with self.assertRaises(ValueError):
            fusion_resume.execute(*args)
        proof.write_bytes(data)
        fusion_resume.execute(*args)
        self.assertEqual(self.invoke.call_count, 2)

    def test_repeat_rehashes_planes_before_invocation(self):
        self.prepare_mapped()
        self.probe()
        path = self.root / "mvs/stereo/depth_maps/frame0.jpg.geometric.bin"
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            fusion_resume.repeat("site", "batch", "trial", "build", "repeat")
        self.invoke.assert_not_called()

    def test_nested_repeat_records_keep_exact_types(self):
        self.prepare_mapped()
        self.probe()
        fusion_resume.repeat("site", "batch", "trial", "build", "repeat")
        path = self.control.parent / "repeat/comparison.json"
        original = path.read_bytes()
        for section,key,bad in [("command","exit",False),("output","points",5.0),
                                ("output","cameras",9.0)]:
            trial = json.loads(original)
            trial["tests"]["original"][section][key]=bad
            save(path,trial)
            with self.subTest(key=key),self.assertRaises(ValueError):
                fusion_resume.execute("site","batch","cache","build","release","site/repeat")
        self.invoke.assert_called_once()

    def test_physical_sources_rechecked_even_with_valid_staging(self):
        self.prepare_mapped()
        self.probe()
        for rel in ["images/frame0.jpg", "stereo/depth_maps/frame0.jpg.geometric.bin",
                    "stereo/normal_maps/frame0.jpg.geometric.bin"]:
            p = self.root / "mvs" / rel
            old = p.read_bytes()
            p.write_bytes(old[:-1]+bytes([old[-1]^1]))
            with self.subTest(file=rel), self.assertRaises(ValueError):
                self.execute()
            p.write_bytes(old)
        self.invoke.assert_not_called()

    def test_drift_during_mapped_execution_prevents_publication(self):
        self.prepare_mapped()
        self.probe()
        invoke = self.invoke.side_effect
        def drift(*args):
            reply = invoke(*args)
            p = self.root / "mvs/stereo/normal_maps/frame0.jpg.geometric.bin"
            p.write_bytes(b"drift")
            return reply
        self.invoke.side_effect = drift
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse((self.root / "fusion.json").exists())
        self.assertFalse((self.root / "mvs/fused.ply").exists())

    def test_stale_depth_plan_cannot_start_staging_or_control(self):
        from fusion_storage import manifest
        path = self.root / "dense_plan.json"
        save(path, dict(load(path), iterations=4))
        with self.assertRaises(ValueError):
            manifest(self.root)
        with self.assertRaises(ValueError):
            self.probe()
        self.invoke.assert_not_called()

    def test_reject_damaged_secondary_and_invalid_trial_keys(self):
        self.prepare_mapped()
        self.probe()
        for extra in ("unknown", "site/trial", "site/../trial", "../site", "other/missing"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                fusion_resume.execute("site","batch","cache","build","start","site/trial",extra)
        proof = self.control / "comparison.json"
        original = proof.read_bytes()
        for path, change in (("model", "other"), ("identical", 1), ("tests", {}),
                            ("mode", "../cache"), ("label", "elsewhere"), ("binding", None)):
            row = json.loads(original)
            row[path] = change
            save(proof,row)
            with self.subTest(field=path), self.assertRaises(ValueError):
                self.execute()
        proof.write_bytes(original)
        self.invoke.assert_not_called()

    def test_staged_provenance_binds_the_original_program_and_command(self):
        from scene_pipeline.calibration import checked_depth
        from fusion_storage import manifest
        receipt = self.root / "depth.json"
        data = load(receipt)
        cmd = data["execution"]["cmd"]
        legacy = dict(data, execution=dict(exit=0, cmd=cmd))
        save(receipt, legacy)
        self.assertEqual(checked_depth(self.root), legacy)
        self.assertNotIn("binding", load(receipt)["execution"])
        for command in ([], ["echo", "ok"], cmd[:-2], cmd[:3]+["/missing"]+cmd[4:]):
            save(receipt, dict(legacy, execution=dict(exit=0, cmd=command)))
            with self.subTest(command=command), self.assertRaises(ValueError):
                manifest(self.root)

    def test_control_output_changes_during_execution_prevent_publication(self):
        self.prepare_mapped()
        self.probe()
        invoke=self.invoke.side_effect
        def damage(*args):
            reply=invoke(*args)
            (self.control / "original.ply.vis").write_bytes(b"other")
            return reply
        self.invoke.side_effect=damage
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse((self.root/"fusion.json").exists())

    def test_program_change_after_invocation_prevents_publication(self):
        self.prepare_mapped()
        self.probe()
        invoke=self.invoke.side_effect
        def change(*args):
            reply=invoke(*args)
            self.engine.write_bytes(b"another program")
            return reply
        self.invoke.side_effect=change
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse((self.root/"fusion.json").exists())

    def native_run(self):
        import dense
        from types import SimpleNamespace
        from test_job_fixtures import depth_job

        root = self.root
        source = load(root / "source.json")
        from test_job_fixtures import matched_db, write_metric
        matched_db(root)
        write_metric(root, self.fixture.names)
        plan = root / "dense_plan.json"
        save(plan, dict(load(plan), binary=sha(self.native), algorithm="photometric-geometric",
                        alignment=sha(root / "alignment.json"), numsrc=10, dim=1440))
        save(root / "depth.json", dict(frames=self.fixture.rows, execution=depth_job(root, self.native)))
        cameras = {i: SimpleNamespace(name=n) for i, n in enumerate(self.fixture.names)}
        model = SimpleNamespace(images=cameras, reg_image_ids=lambda: cameras.keys())
        self.enterContext(patch.object(dense, "COL", self.native))
        self.enterContext(patch.object(dense, "verified", return_value=(source, source["files"])))
        self.enterContext(patch("pycolmap.Reconstruction", return_value=model))

        def run(cmd, log, env):
            dst = self.fixture.model / "output.part.ply"
            vertices = np.zeros(5, dtype=[(k, "f4") for k in ("x", "y", "z", "nx", "ny", "nz")])
            PlyData([PlyElement.describe(vertices, "vertex")]).write(dst)
            dst.with_suffix(".ply.vis").write_bytes(b"visibility")
            return dict(exit=0, cmd=list(map(str, cmd)))

        invoke = self.enterContext(patch.object(dense, "safe_run", side_effect=run))
        return lambda: dense.run(root), invoke

    def test_paired_alignment_does_not_make_local_fusion_a_shared_cloud(self):
        import dense
        from scene_pipeline.calibration import fusion_workspace
        native, invoke = self.native_run()
        root = self.root
        owner = self.folder / "resolution"
        owner.mkdir()
        source = load(root / "source.json")
        save(owner / "source.json", source)
        for name in ("models.json", "alignment.json", "sparse", "metric",
                     "matches.json", "matches.db", "features.json"):
            target = (root / name).rename(owner / name)
            (root / name).symlink_to(target)
        link = root / "link.json"
        record = dict(child=source["digest"], cameras=sha(owner / "alignment.json"))
        save(link, record)
        native()
        dense.verify_completed(root)
        native()
        invoke.assert_called_once()
        self.assertEqual(fusion_workspace(root, semantic=True), root / "mvs")
        link.unlink()
        with self.assertRaisesRegex(ValueError, "invalid fusion parent"):
            fusion_workspace(root)
        link.symlink_to(self.folder / "missing-link")
        with self.assertRaisesRegex(ValueError, "split sparse"):
            fusion_workspace(root)
        link.unlink()
        save(link, dict(record, child="foreign"))
        with self.assertRaisesRegex(ValueError, "split sparse"):
            fusion_workspace(root)
        save(link, record)
        for rel in ("mvs", "fusion.json", "dense_plan.json", "source.json", "semantic.json", "masks"):
            path = root / rel
            if not path.exists():
                save(path, {})
            other = path.rename(self.folder / rel)
            path.symlink_to(other)
            with self.subTest(rel=rel), self.assertRaisesRegex(ValueError, "split paired"):
                fusion_workspace(root, semantic=True)
            path.unlink()
            other.rename(path)
        for kind in ("variant", "structure", "surface"):
            path = root / (kind + ".json")
            for attrs in ({}, {"parent": "other"}):
                save(path, attrs)
                with self.subTest(kind=kind, attrs=attrs), self.assertRaisesRegex(ValueError, "split paired"):
                    fusion_workspace(root)
            path.unlink()
        with self.assertRaisesRegex(ValueError, "split paired"):
            fusion_workspace(root, semantic=True, pending_parent=root.with_name("pilot"))
        dense.verify_completed(root)

    def test_native_and_mapped_require_full_selection_before_launch(self):
        from fusion_storage import manifest

        native, invoke = self.native_run()
        names, cfg = self.fixture.names, self.fixture.cfg
        for rows in (names[:-1], names[:-1] + names[:1], names[:-1] + ["other.jpg"],
                     names + names[:1], ["\v".join(names)], [], None):
            # Keep negatives independent even when testing a broken publisher.
            for dest in (self.root / "fusion.json", self.fixture.model / "fused.ply",
                         self.fixture.model / "fused.ply.vis"):
                dest.unlink(missing_ok=True)
            invoke.reset_mock()
            with self.subTest(rows=rows):
                if rows is None:
                    cfg.unlink()
                else:
                    cfg.write_text("".join(n + "\n" for n in rows))
                with self.assertRaises(ValueError):
                    manifest(self.root)
                with self.assertRaises(ValueError):
                    native()
                invoke.assert_not_called()
                self.assertFalse((self.root / "fusion.json").exists())
                self.assertFalse((self.fixture.model / "fused.ply").exists())

    def test_unordered_selection_then_stale_selection(self):
        from fusion_storage import manifest

        native, invoke = self.native_run()
        names, cfg = self.fixture.names, self.fixture.cfg
        cfg.write_text("".join(n + "\n" for n in reversed(names)))
        self.assertEqual(manifest(self.root)["frames"], len(names))
        native()
        invoke.assert_called_once()
        self.assertEqual(load(self.root / "fusion.json")["points"], 5)
        native()
        cfg.write_text("".join(n + "\n" for n in names[:-1]))
        with self.assertRaises(ValueError):
            native()
        invoke.assert_called_once()

    def test_untrusted_link_to_selection(self):
        from fusion_storage import manifest

        native, invoke = self.native_run()
        cfg = self.fixture.cfg
        cfg.symlink_to(cfg.rename(self.folder / "foreign.cfg"))
        for op in (native, lambda: manifest(self.root)):
            with self.subTest(op=op), self.assertRaises(ValueError):
                op()
        invoke.assert_not_called()

    def test_reopen_binds_exact_configuration_of_new_fusion(self):
        native, invoke = self.native_run()
        native()
        cfg = self.fixture.cfg
        cfg.write_text("".join(n + "\n" for n in reversed(self.fixture.names)))
        with self.assertRaises(ValueError):
            native()
        invoke.assert_called_once()

    def managed_geometry(self, *, mapped=False, init_cache=None, during=None, after_dense=None):
        import workflow
        from coreio import fingerprint
        root = self.root
        images = self.folder / "originals"
        images.mkdir()
        (root / "photos").mkdir()
        source = load(root / "source.json")
        for row in source["files"]:
            raw = images / row["name"]
            raw.write_bytes(row["name"].encode())
            (root / "photos" / raw.name).symlink_to(raw)
            row.update(rel_path=raw.name, sha256=sha(raw))
        source.update(root=str(images), digest=fingerprint(source["files"]))
        save(root / "source.json", source)
        plan = root / "dense_plan.json"
        save(plan, dict(load(plan), source=source["digest"]))
        from PIL import Image
        bound = load(root / "undistorted.json")
        for item in self.fixture.rows:
            item["size"] = [4, 3]
            photo = self.fixture.model / "images" / item["name"]
            Image.new("RGB", item["size"]).save(photo)
            bound["images"][item["name"]] = sha(photo)
        save(root / "undistorted.json", bound)
        native, call = self.native_run()
        if during is not None:
            engine = self.invoke if mapped else call
            produce = engine.side_effect

            def drift(*args):
                result = produce(*args)
                during(root)
                return result

            engine.side_effect = drift
        (root / "source.json").unlink()
        if mapped:
            # Restage after adding the signed source inventory.
            save(root / "source.json", source)
            shutil.rmtree(self.stage)
            self.stage = self.fixture.staged()
            (root / "source.json").unlink()

        def stage(cmd, *args):
            step = Path(cmd[1]).name
            if step == "preflight.py":
                save(root / "source.json", source)
            elif step == "sfm.py":
                # native_run prepared the complete synthetic handoff before patching the reader.
                self.assertEqual(sha(root / "models.json"), sha(root / "sparse/manifest.json"))
            elif step == "dense.py":
                if mapped:
                    self.probe()
                    self.execute()
                else:
                    native()
                if after_dense is not None:
                    after_dense(root)
            elif step == "semantic.py":
                # Use the production binding and frame writer. Only network
                # evaluation and the pinned ADE checkpoint are stand-ins.
                from test_semantic_contracts import Cache
                import semantic
                cache = getattr(self, "segmentation", None)
                if cache is None:
                    cache = Cache()
                    self.addCleanup(cache.doCleanups)
                    cache.setUp()
                    self.segmentation = cache
                    cache.t.detect.return_value = []
                    if init_cache is not None:
                        init_cache(cache)
                semantic.predict(root)
            elif step == "observation.py":
                raise ReachedObservation
            else:
                self.fail("unexpected stage " + step)
            return dict(exit=0)

        self.enterContext(patch.object(workflow, "dependency", return_value={}))
        execute = self.enterContext(patch.object(workflow, "safe_run", side_effect=stage))
        self.enterContext(patch.object(workflow, "log"))

        def run(goal="geometry"):
            execute.reset_mock()
            workflow.pipeline(root, "site", "batch", images, goal, None)
            return execute.call_count

        self.assertEqual(run(), 4)
        self.assertEqual(run(), 0)
        return run

    def assert_dense_reuse(self, mapped):
        run = self.managed_geometry(mapped=mapped)
        name = self.fixture.names[0]
        marker = self.root / "receipts/dense.json"
        before = sha(marker)
        for rel in ("stereo/fusion.cfg", "fused.ply.vis", "images/" + name,
                    "sparse/images.bin", "stereo/depth_maps/" + name + ".geometric.bin",
                    "stereo/normal_maps/" + name + ".geometric.bin"):
            path = self.fixture.model / rel
            data = path.read_bytes()
            with self.subTest(rel=rel):
                try:
                    if path == self.fixture.cfg:
                        path.write_bytes(data.split(b"\n", 1)[1])
                    else:
                        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    with self.assertRaises(ValueError):
                        run()
                finally:
                    path.write_bytes(data)
                self.assertEqual(sha(marker), before)
                self.assertEqual(run(), 0)

    def test_native_workflow_rechecks_dense_artifacts(self):
        self.assert_dense_reuse(False)

    def test_mapped_workflow_rechecks_dense_artifacts(self):
        self.assert_dense_reuse(True)

    def test_workflow_rejects_stale_semantic_artifact_before_observation(self):
        run = self.managed_geometry()
        for _ in range(2):
            with self.assertRaises(ReachedObservation):
                run("coarse")
        record = self.root / "receipts/semantics.json"
        prior = sha(record)
        mask = self.root / "masks" / (Path(self.fixture.names[0]).stem + ".npz")
        for path in (mask, mask.with_suffix(".npz.receipt.json")):
            with self.subTest(path=path.name):
                data = path.read_bytes()
                try:
                    if path == mask:
                        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    else:
                        save(path, dict(load(path), name="alien.jpg"))
                    with self.assertRaises(ValueError):
                        run("coarse")
                finally:
                    path.write_bytes(data)
                self.assertEqual(sha(record), prior)
                with self.assertRaises(ReachedObservation):
                    run("coarse")

    def metric_reuse(self, mapped):
        import dense
        import lock_scene
        from pycolmap import Reconstruction
        from test_job_fixtures import write_metric

        # Take the real reader before the fixture installs its fake external solver.
        run = self.managed_geometry(mapped=mapped)
        root, names = self.root, self.fixture.names
        metric = root / "metric"
        release_files(root)
        frozen = lock_scene.lock(root)
        (root/"freeze.json").unlink()
        self.assertEqual(len(Reconstruction(metric).reg_image_ids()), len(names))
        shadow = self.folder / "shadow"
        for f in ("models.json", "source.json"):
            save(shadow/f, load(root/f))
        for group in (names[:-1], names):
            write_metric(shadow, group)
            # Different focal length, even when all frame names are the same.
            (shadow/"metric/cameras.txt").write_text("1 SIMPLE_RADIAL 256 192 250 128 96 0\n")
            Reconstruction(shadow/"metric").write_binary(metric)
            other = Reconstruction(metric)
            self.assertEqual(len(other.reg_image_ids()), len(group))
            self.assertEqual(other.cameras[1].focal_length, 250)
            for use, consumer in (("outer", run), ("inner", lambda: dense.verify_completed(root))):
                with self.subTest(mapped=mapped, use=use, frames=len(group)), self.assertRaises(ValueError):
                    consumer()
            save(root/"freeze.json", frozen)
            with self.subTest(mapped=mapped, use="frozen", frames=len(group)), self.assertRaises(ValueError):
                lock_scene.verify(root)
            for f in metric.glob("*.bin"):
                f.unlink()
            self.assertEqual(Reconstruction(metric).cameras[1].focal_length, 240)
            lock_scene.verify(root)
            dense.verify_completed(root)
            (root/"freeze.json").unlink()
            self.assertEqual(run(), 0)

        relative = "sparse/0/frames.bin"
        frames = root / relative
        self.assertEqual(frozen["release"][relative], sha(frames))
        data = frames.read_bytes()
        frames.write_bytes(data + b"changed")
        with self.assertRaises(ValueError):
            dense.verify_completed(root)
        with self.assertRaises(ValueError):
            run()
        save(root / "freeze.json", frozen)
        with self.assertRaises(ValueError):
            lock_scene.verify(root)
        frames.write_bytes(data)
        lock_scene.verify(root)
        (root / "freeze.json").unlink()
        alignment = root / "alignment.json"
        original = load(alignment)
        save(alignment, dict(original, source="other survey"))
        with self.assertRaisesRegex(ValueError, "alignment"):
            lock_scene.lock(root)
        self.assertFalse((root / "freeze.json").exists())
        save(alignment, dict(original, model_sha="other generation"))
        with self.assertRaisesRegex(ValueError, "sparse alignment"):
            lock_scene.lock(root)
        self.assertFalse((root / "freeze.json").exists())

    def test_native_metric_shadow_and_freeze(self):
        self.metric_reuse(False)

    def test_mapped_metric_shadow_and_freeze(self):
        self.metric_reuse(True)

    def test_alignment_must_not_sign_preexisting_files(self):
        import dense
        root = self.root
        metric = root / "metric"
        metric.mkdir()
        extra = metric / "images.bin"
        extra.write_bytes(b"left over")
        src = load(root/"source.json")
        save(root/"models.json", dict(source=src["digest"], index=0))
        with patch.object(dense, "verified", return_value=(src, src["files"])):
            with self.assertRaisesRegex(ValueError, "metric"):
                dense.align(root)
        self.assertEqual(extra.read_bytes(), b"left over")
        self.assertFalse((root/"alignment.json").exists())

    def semantic_reuse(self, mapped):
        import semantic
        run = self.managed_geometry(mapped=mapped)
        with self.assertRaises(ReachedObservation):
            run("coarse")
        folder = self.segmentation.aux.WEIGHTS
        self.segmentation.t.detect.reset_mock()
        before = sha(self.root/"receipts/semantics.json")
        for file, op in (("sam.pt", "replace"), ("config.json", "replace"),
                         ("sam.pt", "remove"), ("new.bin", "add")):
            path = folder / file
            data = path.read_bytes() if path.exists() else None
            try:
                if op == "remove":
                    path.unlink()
                else:
                    path.write_bytes(b"unexpected")
                for route, verify in (("direct", lambda: semantic.predict(self.root)),
                                      ("completed", lambda: semantic.verify_completed(self.root)),
                                      ("workflow", lambda: run("coarse"))):
                    with self.subTest(route=route, file=file, mutation=op, mapped=mapped):
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            verify()
            finally:
                if data is None:
                    path.unlink()
                else:
                    path.write_bytes(data)
            with self.assertRaises(ReachedObservation):
                run("coarse")
            self.assertEqual(sha(self.root/"receipts/semantics.json"), before)
        self.segmentation.t.detect.assert_not_called()

    def semantic_drift_recovery(self, mapped):
        loaded = []

        def change_once(cache):
            path = Path(cache.t.SAM_CKPT)
            original = path.read_bytes()
            def build(*args, **kwargs):
                if not loaded:
                    path.write_bytes(b"alternative weights")
                loaded.append(path.read_bytes())
                return object()
            cache.t.build_sam2.side_effect = build
            self.restore_weights = lambda: path.write_bytes(original)

        run = self.managed_geometry(mapped=mapped, init_cache=change_once)
        with self.assertRaisesRegex(ValueError, "changed"):
            run("coarse")
        self.assertFalse((self.root/"receipts/semantics.json").exists())
        self.assertFalse((self.root/"semantic.json").exists())
        self.restore_weights()
        for _ in range(2):
            with self.assertRaises(ReachedObservation):
                run("coarse")
        self.assertEqual(loaded, [b"alternative weights", b"standin"])
        self.assertEqual(self.segmentation.t.detect.call_count, len(self.fixture.names))
        self.assertEqual(len(load(self.root/"semantic.json")["frames"]), len(self.fixture.names))

    def test_native_drift_cannot_reuse_uncertain_predictions(self):
        self.semantic_drift_recovery(False)

    def test_mapped_drift_cannot_reuse_uncertain_predictions(self):
        self.semantic_drift_recovery(True)

    def test_native_reuse_requires_current_semantic_weights(self):
        self.semantic_reuse(False)

    def test_mapped_reuse_requires_current_semantic_weights(self):
        self.semantic_reuse(True)

    def test_metric_inventory_for_direct_consumers(self):
        from scene_pipeline.calibration import metric_hashes
        from test_job_fixtures import write_metric
        from types import SimpleNamespace
        from bake import bake
        from pycolmap import Reconstruction
        save(self.root/"models.json", {})
        write_metric(self.root, self.fixture.names)
        source = self.root/"metric"
        self.assertEqual(metric_hashes(source), load(self.root/"alignment.json")["hashes"])
        other = self.folder/"other"
        with self.assertRaisesRegex(ValueError, "missing metric model"):
            metric_hashes(other)
        other.mkdir()
        Reconstruction(source).write_binary(other)
        self.assertIn("cameras.bin", metric_hashes(other))
        link = source/"images.bin"
        link.symlink_to(other/"images.bin")
        with self.assertRaisesRegex(ValueError, "invalid metric file"):
            metric_hashes(source)
        link.unlink()
        (source/"images.bin").write_bytes((other/"images.bin").read_bytes())
        with self.assertRaisesRegex(ValueError, "ambiguous or incomplete metric"):
            metric_hashes(source)
        ev = SimpleNamespace(q=SimpleNamespace(root=self.root))
        with self.assertRaisesRegex(ValueError, "ambiguous or incomplete metric"):
            bake(ev, None, self.folder/"texture")

class FusionHandoff(unittest.TestCase):
    """Each interruption uses an independent, nine-view managed workspace."""

    @staticmethod
    def change(root, key):
        if key == "component":
            path = root / "sparse/0/frames.bin"
            path.write_bytes(path.read_bytes() + b"drift")
        elif key == "source_files":
            path = root / "source.json"
            source = load(path)
            source["files"][0]["sha256"] = "drift"
            save(path, source)
        else:
            path = root / "alignment.json"
            save(path, dict(load(path), **{key: 3.5 if key == "scale" else "other"}))

    def test_native_and_mapped_reject_drift_before_export(self):
        for mapped in (False, True):
            for key in ("scale", "model_sha", "source", "component", "source_files"):
                with self.subTest(mapped=mapped, key=key):
                    case = FusionScope()
                    try:
                        case.setUp()
                        with self.assertRaises(ValueError):
                            case.managed_geometry(mapped=mapped, during=lambda root: self.change(root, key))
                        self.assertTrue((case.root / "receipts/sparse.json").exists())
                        for rel in ("fusion.json", "receipts/dense.json", "mvs/fused.ply",
                                    "mvs/fused.ply.vis", "restart/run/validated.json"):
                            self.assertFalse((case.root / rel).exists(), rel)
                        tmp = "restart/run" if mapped else "mvs"
                        self.assertTrue((case.root / tmp / "output.part.ply").is_file())
                    finally:
                        self.assertTrue(case.doCleanups())

    def test_outer_dense_receipt_validates_a_freshly_exported_handoff(self):
        import dense
        for mapped in (False, True):
            for key in ("component", "scale"):
                with self.subTest(mapped=mapped, key=key):
                    case = FusionScope()
                    try:
                        case.setUp()
                        with self.assertRaises(ValueError):
                            case.managed_geometry(mapped=mapped,
                                                  after_dense=lambda root: self.change(root, key))
                        self.assertTrue((case.root / "fusion.json").exists())
                        self.assertFalse((case.root / "receipts/dense.json").exists())
                        with self.assertRaises(ValueError):
                            dense.verify_completed(case.root)
                    finally:
                        self.assertTrue(case.doCleanups())

    def test_freeze_and_reopen_check_plan_against_source_and_alignment(self):
        import dense
        import lock_scene
        for mapped in (False, True):
            case = FusionScope()
            try:
                case.setUp()
                run = case.managed_geometry(mapped=mapped)
                root = case.root
                release_files(root)
                freeze = root / "freeze.json"
                original = lock_scene.lock(root)
                lock_scene.verify(root)
                freeze.unlink()
                for filename, field, value in (("dense_plan", "source", "other"),
                                               ("dense_plan", "alignment", "other"),
                                               ("dense_plan", "images", ["foreign.jpg"]),
                                               ("alignment", "scale", 3.5),
                                               ("dense_plan", "samples", 7)):
                    path = root / (filename + ".json")
                    data = path.read_bytes()
                    save(path, dict(load(path), **{field: value}))
                    reason = "wrong dense inputs" if field != "samples" else "changed"
                    with self.subTest(mapped=mapped, field=field):
                        try:
                            with self.assertRaisesRegex(ValueError, reason):
                                dense.verify_completed(root)
                            with self.assertRaisesRegex(ValueError, reason):
                                lock_scene.lock(root)
                            self.assertFalse(freeze.exists())
                            # Even a freeze containing the drifted bytes must be checked.
                            changed = dict(original["release"])
                            changed[path.name] = sha(path)
                            save(freeze, dict(original, release=changed))
                            with self.assertRaisesRegex(ValueError, reason):
                                lock_scene.verify(root)
                        finally:
                            freeze.unlink(missing_ok=True)
                            path.write_bytes(data)
                        self.assertEqual(run(), 0)
                        self.assertEqual(lock_scene.lock(root)["release"], original["release"])
                        lock_scene.verify(root)
                        freeze.unlink()
            finally:
                self.assertTrue(case.doCleanups())

    def test_freeze_binds_all_dense_inputs_on_both_paths(self):
        import dense
        import lock_scene
        for mapped in (False, True):
            case = FusionScope()
            try:
                case.setUp()
                run = case.managed_geometry(mapped=mapped)
                root = case.root
                release_files(root)
                marker = root / "freeze.json"
                original = lock_scene.lock(root)
                name = case.fixture.names[0]
                for rel, reason in (("sparse/images.bin", "calibration"),
                                    ("images/" + name, "changed image"),
                                    ("stereo/depth_maps/" + name + ".geometric.bin", "depth_maps"),
                                    ("stereo/normal_maps/" + name + ".geometric.bin", "normal_maps")):
                    path = root / "mvs" / rel
                    content = path.read_bytes()
                    path.write_bytes(content + b"drift")
                    with self.subTest(mapped=mapped, rel=rel):
                        try:
                            with self.assertRaisesRegex(ValueError, reason):
                                dense.verify_completed(root)
                            with self.subTest(mode="existing"), self.assertRaisesRegex(ValueError, reason):
                                lock_scene.verify(root)
                            self.assertEqual(load(marker), original)
                            marker.unlink()
                            with self.subTest(mode="first"), self.assertRaisesRegex(ValueError, reason):
                                lock_scene.lock(root)
                            self.assertFalse(marker.exists())
                        finally:
                            marker.unlink(missing_ok=True)
                            path.write_bytes(content)
                            save(marker, original)
                        self.assertEqual(lock_scene.verify(root), original)
                marker.unlink()
                self.assertEqual(run(), 0)
            finally:
                self.assertTrue(case.doCleanups())
