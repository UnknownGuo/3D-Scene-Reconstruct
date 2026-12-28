"""Synthetic, nonzero XY origin. Use real COLMAP text, geometric depths and fused PLY."""

import tempfile
import json
from test_job_fixtures import depth_job, semantic_job
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from coreio import fingerprint, load, save, sha
from scene_pipeline.bridge import build_exchange
from scene_pipeline.calibration import calibration, dense_sources
from scene_pipeline.candidates import MODES
from scene_pipeline.lod22.conflicts import Contacts, replay
from scene_pipeline.lod22.observations import Survey
from scene_pipeline.lod22 import review
from scene_pipeline.lod22.review import regularize
from scene_pipeline.lod22.snapshot import resolve
from scene_pipeline.welded.compiler import compile_scene
from scene_pipeline.welded.exchange import read
from test_exchange_bridge import fixture


def survey(root, *, observed=True, buildings=True, site="synthetic"):
    fixture(root, site=site, buildings=buildings)
    mvs = root / "mvs"
    for d in (mvs / "images", mvs / "sparse", mvs / "stereo/depth_maps", root / "masks"):
        d.mkdir(parents=True)
    src = load(root / "source.json")
    names = [r["name"] for r in src["files"]]
    (mvs / "stereo/fusion.cfg").write_text("".join(n + "\n" for n in names))
    (mvs / "sparse/cameras.txt").write_text("1 PINHOLE 256 256 160 160 128 128\n")
    (mvs / "sparse/points3D.txt").touch()
    poses = []
    images = {}
    frames = []
    origin = np.array([-3, 4, 0])
    y, x = np.mgrid[0:256, 0:256]
    for i, name in enumerate(names):
        cx = 2 + 6 * i
        poses.append(f"{i + 1} 0 1 0 0 {3 - cx} 8 16 1 {name}\n\n")
        image = mvs / "images" / name
        Image.new("RGB", (256, 256)).save(image)
        images[name] = sha(image)
        xx = cx + (x + 0.5 - 128) * 10.5 / 160
        yy = 4 - (y + 0.5 - 128) * 10.5 / 160
        z = np.zeros_like(xx, "<f4")
        if observed:
            z[(xx > 1) & (xx < 9) & (yy > 1) & (yy < 7)] = 10.5
        path = mvs / "stereo/depth_maps" / (name + ".geometric.bin")
        path.write_bytes(b"256&256&1&" + z.tobytes())
        frames.append(dict(name=name, z_sha=sha(path), size=[256, 256]))
    (mvs / "sparse/images.txt").write_text("".join(poses))
    save(root / "undistorted.json", dict(images=images, calibration=calibration(mvs)))
    semantic_job(root, images, 256, 256)
    save(
        root / "dense_plan.json",
        dict(images=names, source=src["digest"], alignment=sha(root / "alignment.json")),
    )
    save(root / "depth.json", dict(frames=frames, execution=depth_job(root)))
    y, x = np.mgrid[1.2:6.9:0.1, 1.2:8.9:0.1]
    xyz = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 5.5)]) + origin
    vertices = np.empty(len(xyz), dtype=[(k, "f4") for k in "xyz"])
    for field, component in zip("xyz", xyz.T):
        vertices[field] = component
    file = mvs / "fused.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(file)
    save(
        root / "fusion.json",
        dict(
            points=len(vertices), execution={"exit": 0},
            params=sha(root / "dense_plan.json"),
            cloud=sha(file),
            inputs=dense_sources(root),
        ),
    )
    return root


class Lod22Flow(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.work = Path(workspace.name)

    def build(self, **kwargs):
        self.root = survey(self.work / "batch", **kwargs)
        self.base = build_exchange(self.root, self.work / "exchange", "synthetic", "Synthetic")
        return regularize(self.root, self.base, self.work / "review")

    def test_true_promotion(self):
        result = self.build()
        snap = resolve(result)
        row = snap.decisions["B001"]
        self.assertTrue(row["replace"], row)
        self.assertEqual([t["mode"] for t in row["trials"]], list(MODES))
        report = result.lod22 / result.site / "reviews/B001.json"
        self.assertEqual(sha(report), row["review_sha"])
        review = load(report)
        best = next(t for t in review["trials"] if t["mode"] == row["mode"])
        self.assertGreater(best["rays"]["totals"]["all"]["valid"], 0)
        self.assertLess(
            best["measured"]["roof"]["mean_clipped_1m"], review["base"]["roof"]["mean_clipped_1m"]
        )
        q = read(result.lod22 / result.site / "B001.npz")
        self.assertAlmostEqual(q["v"][:, 2].max(), 5.5, places=4)
        out = self.work / "model"
        out.mkdir()
        compile_scene(snap, out)
        self.assertEqual(load(out / "rt/manifest.json")["building_updates"], ["B001"])

    def test_no_depth_support_preserves_bytes(self):
        result = self.build(observed=False)
        snap = resolve(result)
        row = snap.decisions["B001"]
        self.assertFalse(row["replace"])
        self.assertTrue(row["reasons"])
        self.assertEqual(snap.parts[1], resolve(self.base).parts[1])
        self.assertEqual(len(row["trials"]), len(MODES))

    def test_empty_roster(self):
        result = self.build(buildings=False)
        self.assertEqual(resolve(result).decisions, {})
        self.assertEqual(load(result.lod22 / result.site / "ready.json")["n_source"], 0)

    def test_no_release_if_a_selected_source_changes_during_review(self):
        root = survey(self.work / "batch")
        base = build_exchange(root, self.work / "exchange", "synthetic", "Synthetic")
        source = base.base / base.site / "B001.npz"
        dest = self.work / "review"
        assess = review.assess

        def concurrent_change(*args):
            result = assess(*args)
            self.assertIsNotNone(result[1])
            source.write_bytes(source.read_bytes() + b"changed")
            return result

        with patch.object(review, "assess", side_effect=concurrent_change):
            with self.assertRaisesRegex(ValueError, "changed during review"):
                regularize(root, base, dest)
        self.assertFalse(dest.exists())

    def test_semantic_corruption_cannot_authorize_promotion_or_video(self):
        from observation import Scene
        root = survey(self.work / "batch")
        base = build_exchange(root, self.work / "exchange", "synthetic", "Synthetic")
        receipt = root / "masks/a.npz.receipt.json"
        manifest = root / "semantic.json"
        good, original = load(receipt), load(manifest)
        for case in ("frame", "batch", "receipt", "invented"):
            batch = load(manifest)
            if case == "frame":
                batch["frames"][0]["counts"] = {"7": True}
            elif case == "batch":
                batch["counts"] = {"7": 9999}
            elif case == "invented":
                batch["frames"][0]["counts"] = batch["counts"] = {"7": 1}
            else:
                save(receipt, dict(good, source="other"))
            save(manifest, batch)
            dest = self.work / ("invalid-" + case)
            for read in (lambda: Scene(root, check=False).video("a.jpg"),
                         lambda: Scene(root).video("a.jpg"), lambda: Survey(root),
                         lambda: regularize(root, base, dest)):
                with self.subTest(case=case, site=read.__code__.co_firstlineno), self.assertRaises(ValueError):
                    read()
            with self.subTest(case=case):
                self.assertFalse(dest.exists())
            save(receipt, good)
            save(manifest, original)
        self.assertEqual(Survey(root).proof["point_count"], 4389)

    def test_signed_mask_minimum_applies_to_video_and_survey(self):
        from observation import Scene
        root = survey(self.work / "batch")
        path = root / "masks/a.npz"
        with np.load(path, allow_pickle=False) as f:
            original = dict(f)
        side = path.with_suffix(".npz.receipt.json")
        for pixels in (0, 1, 99, 100):
            packed = np.packbits(np.arange(100) < pixels).tobytes().hex()
            det = dict(cid=7, cls="vehicle", score=.9, box=[0,0,10,10],
                       mask=dict(x=0, y=0, w=10, h=10, data=packed, px=pixels))
            np.savez(path, **dict(original, dets=json.dumps([det])))
            save(side, dict(load(side), sha256=sha(path)))
            m = load(root/"semantic.json")
            frame = next(row for row in m["frames"] if row["name"] == "a.jpg")
            frame.update(sha256=sha(path), counts={"7": 1})
            m["counts"] = {"7": 1}
            save(root/"semantic.json", m)
            def video():
                return Scene(root, check=False).video("a.jpg")[2]
            if pixels < 100:
                for reader in (video, lambda: Survey(root)):
                    with self.subTest(count=pixels, reader=reader.__name__), self.assertRaises(ValueError):
                        reader()
            else:
                self.assertEqual(np.count_nonzero(video()), 100)
                self.assertEqual(Survey(root).proof["point_count"], 4389)

    def test_changed_sensor_inputs_are_fatal(self):
        root = survey(self.work / "batch")
        for name in ["mvs/fused.ply", "mvs/stereo/depth_maps/a.jpg.geometric.bin", "masks/b.npz"]:
            path = root / name
            original = path.read_bytes()
            path.write_bytes(original + b"changed")
            with self.subTest(name=name), self.assertRaises(ValueError):
                Survey(root)
            path.write_bytes(original)

    def test_same_image_dimensions_changed_calibration(self):
        root = survey(self.work / "batch")
        path = root / "mvs/sparse/cameras.txt"
        path.write_text(path.read_text().replace("160 160", "170 170"))
        with self.assertRaisesRegex(ValueError, "calibration"):
            Survey(root)

    def test_competing_buildings_revert_both(self):
        root = survey(self.work / "batch")
        inputs = build_exchange(root, self.work / "exchange", "synthetic", "Synthetic")
        house = read(inputs.base / inputs.site / "B001.npz")

        def shift(key, offset):
            return dict(house, oid=key, v=house["v"] + [offset, 0, 0])

        base = dict(A=shift("A", 0), B=shift("B", 12))
        picks = dict(A=shift("A", 3), B=shift("B", 9))
        for q in picks.values():
            self.assertEqual(Contacts(base).check(q)["intersections"], [])
        bad, during, post = replay(base, picks)
        self.assertEqual(bad, {"A", "B"})
        self.assertGreater(during["intersections"][0]["float32_m3"], 0)
        self.assertFalse(post["intersections"])
