"""Offline ledger checks using synthetic files and stand-ins for all camera/GPU operations."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import coreio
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
        save(root / "models.json", {})
        save(root / "alignment.json", dict(source=source["digest"], projection={},
                                           model_sha=sha(root / "models.json"), hashes={}))
        self.depth, self.semantic, images = [], [], {}
        for n in names:
            images[n] = self.write("mvs/images/" + n)
            self.depth.append(dict(name=n, size=[2, 3],
                z_sha=self.write("mvs/stereo/depth_maps/" + n + ".geometric.bin"),
                n_sha=self.write("mvs/stereo/normal_maps/" + n + ".geometric.bin")))
            self.semantic.append(dict(name=n, sha256=self.write("masks/" + Path(n).stem + ".npz")))
        save(root / "undistorted.json", dict(images=images))
        save(root / "depth.json", dict(frames=self.depth))
        save(root / "masks/binding.json", {})
        save(root / "semantic.json", dict(source=fingerprint({}), frames=self.semantic))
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
        save(root / "fusion.json", dict(load(root / "fusion.json"), params=sha(root / "dense_plan.json")))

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
        save(self.root / "depth.json", dict(frames=self.depth[::-1]))
        self.assertEqual(self.obs.Scene(self.root).names, ["a.jpg", "b.jpg"])
        self.assertEqual(self.project()[1], [])
        self.dense.run(self.root)
        self.dense.safe_run.assert_not_called()

    def test_depth_missing_duplicate_foreign(self):
        a, b = self.depth
        for label, rows in [("missing", [a]), ("empty", []), ("duplicate", [a, a, b]),
                            ("substitution", [a, a]), ("foreign", [a, dict(b, name="other")])]:
            save(self.root / "depth.json", dict(frames=rows))
            for site, read in [("scene", lambda: self.obs.Scene(self.root)), ("water", self.project),
                               ("dense", lambda: self.dense.run(self.root))]:
                with self.subTest(case=label, consumer=site), self.assertRaises(ValueError):
                    read()

    def test_semantic_duplicate(self):
        rows = self.semantic + self.semantic[:1]
        save(self.root / "semantic.json", dict(source=fingerprint({}), frames=rows))
        with self.assertRaises(ValueError):
            self.obs.Scene(self.root)

    def test_dense_rejects_changed_maps(self):
        for key in ("z_sha", "n_sha"):
            rows = [dict(self.depth[0], **{key: "wrong"}), self.depth[1]]
            save(self.root / "depth.json", dict(frames=rows))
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
