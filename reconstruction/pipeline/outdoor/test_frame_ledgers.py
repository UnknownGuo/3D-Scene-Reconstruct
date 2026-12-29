"""Offline ledger checks using synthetic files and stand-ins for all camera/GPU operations."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy import ndimage  # load C extensions before temporary module doubles

import coreio
from test_job_fixtures import depth_job, semantic_job
from coreio import fingerprint, load, save, sha


def module(name):
    spec = importlib.util.spec_from_file_location(
        "_frame_" + name, Path(__file__).with_name(name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class FrameLedgers(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        names = ["a.jpg", "b.jpg"]
        files = [dict(name=n, role="model") for n in names]
        source = dict(files=files, digest=fingerprint(files))
        save(root / "source.json", source)
        from test_job_fixtures import matched_db, write_metric
        matched_db(root)
        write_metric(root, names)
        self.depth, self.semantic, images = [], [], {}
        for n in names:
            images[n] = self.write("mvs/images/" + n)
            self.depth.append(dict(name=n, size=[2, 3],
                z_sha=self.write("mvs/stereo/depth_maps/" + n + ".geometric.bin"),
                n_sha=self.write("mvs/stereo/normal_maps/" + n + ".geometric.bin")))
        (root / "mvs/stereo/fusion.cfg").write_text("".join(n + "\n" for n in names))
        save(root / "undistorted.json", dict(images=images))
        self.semantic = semantic_job(root, images, 3, 2)
        save(root / "fusion.json", dict(cloud=self.write("mvs/fused.ply"), points=1))

        rec = SimpleNamespace(images={i: SimpleNamespace(name=n, has_pose=True)
                                      for i, n in enumerate(names)}, reg_image_ids=lambda: [0, 1])
        camera = (None, None, np.zeros(3), None, 2, 3)
        geom = Mock(frame=lambda im: camera,
                    project=lambda points, f: (None, None, np.zeros(len(points), bool)))
        ingest = SimpleNamespace(**{k: v for k, v in vars(coreio).items() if not k.startswith("_")})
        ingest.verified = lambda root: (source, files)
        mods = {key: Mock() for key in ("cv2", "plyfile", "vote3d", "core", "skimage.morphology")}
        mods.update(ingest=ingest, geometry=geom, pycolmap=Mock(Reconstruction=lambda p: rec))
        self.enterContext(patch.dict(sys.modules, mods))
        self.obs = module("observation")
        sys.modules["observation"] = self.obs
        self.water = module("water_consensus")
        self.dense = module("dense")
        self.dense.COL = root / "models.json"
        self.dense.safe_run = Mock(side_effect=AssertionError("unexpected external command"))
        self.dense.log = Mock()
        save(root / "dense_plan.json", dict(
            algorithm="photometric-geometric", source=source["digest"],
            alignment=sha(root / "alignment.json"), binary=sha(self.dense.COL),
            dim=1440, numsrc=10, iterations=3, samples=12, images=names))
        self.execution = depth_job(root, self.dense.COL)
        save(root / "depth.json", dict(frames=self.depth, execution=self.execution))
        save(root / "fusion.json", dict(load(root / "fusion.json"), params=sha(root / "dense_plan.json"),
             execution={"exit": 0}, inputs=self.inputs()))

    def inputs(self):
        from scene_pipeline.calibration import dense_sources
        return dense_sources(self.root)

    def write(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        return sha(path)

    def project(self):
        scene = self.obs.Scene(self.root, check=False)
        scene.o = np.zeros(2)
        return self.water.projected(scene, np.ones((1, 1)), np.ones((1, 1)))

    def test_complete_out_of_order(self):
        save(self.root / "depth.json", dict(frames=self.depth[::-1], execution=self.execution))
        receipt = self.root / "fusion.json"
        save(receipt, dict(load(receipt), inputs=self.inputs()))
        self.assertEqual(self.obs.Scene(self.root).names, ["a.jpg", "b.jpg"])
        self.assertEqual(self.project()[1], [])
        self.dense.run(self.root)
        self.dense.safe_run.assert_not_called()

    def test_depth_missing_duplicate_foreign(self):
        a, b = self.depth
        for label, rows in [("missing", [a]), ("empty", []), ("duplicate", [a, a, b]),
                            ("substitution", [a, a]), ("foreign", [a, dict(b, name="other")])]:
            save(self.root / "depth.json", dict(frames=rows, execution=self.execution))
            for site, read in [("scene", lambda: self.obs.Scene(self.root)), ("water", self.project),
                               ("dense", lambda: self.dense.run(self.root))]:
                with self.subTest(case=label, consumer=site), self.assertRaises(ValueError):
                    read()

    def test_semantic_duplicate(self):
        rows = self.semantic + self.semantic[:1]
        path = self.root / "semantic.json"
        save(path, dict(load(path), frames=rows))
        with self.assertRaises(ValueError):
            self.obs.Scene(self.root)

    def test_dense_rejects_changed_maps(self):
        for key in ("z_sha", "n_sha"):
            rows = [dict(self.depth[0], **{key: "wrong"}), self.depth[1]]
            save(self.root / "depth.json", dict(frames=rows, execution=self.execution))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.dense.run(self.root)

    def test_dense_rejects_missing_undistorted_entry(self):
        path = self.root / "undistorted.json"
        data = load(path)
        del data["images"]["a.jpg"]
        save(path, data)
        with self.assertRaises(ValueError):
            self.dense.run(self.root)

    def test_dense_rejects_wrong_fusion_plan(self):
        cache = self.root / "fusion.json"
        save(cache, dict(load(cache), params="stale"))
        with self.assertRaisesRegex(ValueError, "fusion plan"):
            self.dense.run(self.root)

    def test_dense_rejects_extra_image_on_disk(self):
        self.write("mvs/images/extra.jpg")
        with self.assertRaisesRegex(ValueError, "changed image"):
            self.dense.run(self.root)

    def test_cached_failed_depth_and_fusion_never_authorize_completion(self):
        depth, fusion = [self.root / (s + ".json") for s in ("depth", "fusion")]
        saved = {path: load(path) for path in (depth, fusion)}
        for path in (depth, fusion):
            for execution in ({"exit": 13}, {"exit": False}, None, {}):
                save(depth, saved[depth])
                save(fusion, saved[fusion])
                save(path, dict(saved[path], execution=execution))
                save(fusion, dict(load(fusion), inputs=self.inputs()))
                with self.subTest(path=path.name, execution=execution), self.assertRaises(ValueError):
                    self.dense.run(self.root)
        save(depth, saved[depth])
        old = saved[fusion]
        del old["inputs"]
        save(fusion, old)
        with self.assertRaises(ValueError):
            self.dense.run(self.root)
        self.dense.safe_run.assert_not_called()

    def test_reject_depth_provenance_even_when_other_files_match(self):
        from scene_pipeline.calibration import checked_depth
        receipt = self.root / "depth.json"
        cloud = self.root / "fusion.json"
        bind = self.execution["binding"]
        for change in (dict(binding=None), dict(binding={}), dict(binding=dict(bind, plan="drift")),
                       dict(binding=dict(bind, binary="different")), dict(cmd=["echo","ok"]),
                       dict(cmd=self.execution["cmd"][:-1]+["64"])):
            save(receipt, dict(frames=self.depth, execution=dict(self.execution, **change)))
            save(cloud, dict(load(cloud),inputs=self.inputs()))
            for read in [checked_depth, self.dense.run, self.obs.Scene]:
                with self.subTest(reader=read, change=change), self.assertRaises(ValueError):
                    read(self.root)
        self.dense.safe_run.assert_not_called()

    def reject_stereo_drift(self, target):
        from contextlib import nullcontext

        plan = self.root / "dense_plan.json"
        program = self.root / "stereo"
        program.write_bytes(b"program")
        self.dense.COL = program
        save(plan, dict(load(plan), binary=sha(program)))
        receipt = self.root / "depth.json"
        receipt.unlink()
        (self.root / "fusion.json").unlink()
        (self.root / "mvs/fused.ply").unlink()
        drift = plan if target == "plan" else program

        def produce(command, logfile, environment, *, binding):
            self.assertEqual(command[1], "patch_match_stereo")
            self.assertEqual(binding, dict(plan=sha(plan), binary=sha(program)))
            drift.write_bytes(drift.read_bytes() + b" ")
            return dict(cmd=command, binding=binding, exit=0)

        self.dense.safe_run.side_effect = produce
        images = SimpleNamespace(open=Mock(side_effect=AssertionError("stale stereo read")))
        with (patch.object(self.dense, "gpu", nullcontext),
              patch.object(self.dense, "Image", images, create=True),
              patch.object(self.dense, "checkmap") as check):
            with self.assertRaisesRegex(ValueError, "changed stereo job"):
                self.dense.run(self.root)
            check.assert_not_called()
        self.dense.safe_run.assert_called_once()
        self.assertFalse(receipt.exists())
        self.assertFalse((self.root / "fusion.json").exists())

    def test_stereo_plan_drift_writes_no_depth(self):
        self.reject_stereo_drift("plan")

    def test_stereo_binary_drift_writes_no_depth(self):
        self.reject_stereo_drift("binary")

    def test_native_restart_does_not_adopt_stale_visibility(self):
        dest = self.root / "mvs/fused.ply"
        dest.unlink()
        orphan = dest.with_suffix(".ply.vis")
        orphan.write_bytes(b"earlier batch")
        receipt = self.root / "fusion.json"
        receipt.unlink()
        import plyfile
        vertices = np.ones(5,dtype=[(k,"f4") for k in ("x","y","z","nx","ny","nz")])

        class Table:
            count = len(vertices)
            def __getitem__(self, key):
                return vertices[key]

        plyfile.PlyData.read.return_value={"vertex":Table()}
        def incomplete(*args):
            (self.root / "mvs/output.part.ply").write_bytes(b"new")
            return dict(exit=0)
        self.dense.safe_run.side_effect = incomplete
        with self.assertRaises(ValueError):
            self.dense.run(self.root)
        self.assertFalse(receipt.exists())
        self.assertEqual(orphan.read_bytes(), b"earlier batch")

    def test_native_publication_requires_its_own_visibility(self):
        import plyfile
        dest = self.root/"mvs/fused.ply"
        receipt = self.root/"fusion.json"
        dest.unlink()
        receipt.unlink()
        vertices = np.ones(5, dtype=[(k,"f4") for k in ("x","y","z","nx","ny","nz")])

        class Table:
            count = len(vertices)
            def __getitem__(self, key):
                return vertices[key]

        plyfile.PlyData.read.return_value={"vertex": Table()}
        tmp=self.root/"mvs/output.part.ply"
        def produce(*args):
            tmp.write_bytes(b"new")
            return dict(exit=0)
        self.dense.safe_run.side_effect=produce
        with self.assertRaisesRegex(ValueError,"visibility"):
            self.dense.run(self.root)
        self.assertFalse(receipt.exists())
        tmp.unlink()
        def with_visibility(*args):
            result=produce(*args)
            tmp.with_suffix(".ply.vis").write_bytes(b"visibility")
            return result
        self.dense.safe_run.side_effect=with_visibility
        self.dense.run(self.root)
        output=load(receipt)
        self.assertEqual(output["points"],5)
        self.assertEqual(output["visibility"],sha(dest.with_suffix(".ply.vis")))
        dest.with_suffix(".ply.vis").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError,"visibility"):
            self.dense.run(self.root)

    def test_water_projection_and_binding_require_successful_depth(self):
        for name in ("plane.npz", "water.npz", "water.json"):
            self.write("map/" + name)
        save(self.root / "geometry/extent.json", dict(bounds=[0, 2, 0, 2]))
        self.water.bind(self.root)
        for change in (dict(exit=13), dict(binding=dict(self.execution["binding"], plan="wrong"))):
            save(self.root / "depth.json", dict(frames=self.depth, execution=dict(self.execution, **change)))
            for op in (self.project, lambda: self.water.bind(self.root)):
                with self.subTest(change=change, op=op), self.assertRaises(ValueError):
                    op()

    def _change_during_fusion(self, path):
        import plyfile
        final = self.root / "mvs/fused.ply"
        final.unlink()
        receipt = self.root / "fusion.json"
        receipt.unlink()
        table = Mock(count=5)
        table.__getitem__ = Mock(return_value=np.ones(5))
        plyfile.PlyData.read.return_value = {"vertex": table}

        def produce(*args):
            tmp = self.root / "mvs/output.part.ply"
            tmp.write_bytes(b"cloud")
            tmp.with_suffix(".ply.vis").write_bytes(b"faces")
            value = path.read_bytes()
            path.write_bytes(value[:-1] + bytes([value[-1] ^ 1]))
            return dict(exit=0)

        self.dense.safe_run.side_effect = produce
        with self.assertRaises(ValueError):
            self.dense.run(self.root)
        self.assertFalse(receipt.exists())
        self.assertFalse(final.exists())

    def test_native_rechecks_image(self):
        self._change_during_fusion(self.root / "mvs/images/a.jpg")

    def test_native_rechecks_depth(self):
        self._change_during_fusion(self.root / "mvs/stereo/depth_maps/a.jpg.geometric.bin")

    def test_native_rechecks_normal(self):
        self._change_during_fusion(self.root / "mvs/stereo/normal_maps/b.jpg.geometric.bin")

    def test_native_rechecks_selection(self):
        self._change_during_fusion(self.root / "mvs/stereo/fusion.cfg")
