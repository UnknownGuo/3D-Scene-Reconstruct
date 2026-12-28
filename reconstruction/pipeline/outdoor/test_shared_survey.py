"""Use the production handoff, including both structure-pass layouts."""

import shutil
import tempfile
import unittest
from pathlib import Path

from coreio import load, save, sha
from scene_pipeline.bridge import build_exchange
from scene_pipeline.buildings.handoff import SHARED_INPUTS, input_links, share_outputs
from scene_pipeline.lod22.observations import Survey
from scene_pipeline.lod22.review import regularize
from scene_pipeline.lod22.snapshot import resolve
from test_exchange_bridge import _seal
from test_lod22_flow import survey


def shared(base, changed, variant=False):
    pilot = survey(base / "pilot")
    for name in SHARED_INPUTS:
        p = pilot / name
        if not p.exists():
            if p.suffix:
                save(p, {})
            else:
                p.mkdir()
    (pilot / "diagnostics").mkdir(exist_ok=True)
    path = pilot / "mvs/fused.ply.vis"
    path.write_bytes(b"visibility")
    fusion = pilot / "fusion.json"
    save(fusion, dict(load(fusion), visibility=sha(path)))
    parent = pilot
    if variant:
        parent = base / "floor"
        parent.mkdir()
        input_links(pilot, parent)
        share_outputs(pilot, parent)
        save(parent / "variant.json", dict(parent=str(pilot), source=load(pilot / "source.json")["digest"]))
    child = base / "structure"
    child.mkdir()
    input_links(parent, child)
    if changed:
        shutil.copytree(parent / "assembly", child / "assembly")
        shutil.copytree(parent / "diagnostics", child / "diagnostics")
    else:
        share_outputs(parent, child)
    save(child / "structure.json", dict(load(pilot / "structure.json"), parent=parent.name,
                                         applied=changed))
    _seal(child)
    return pilot, child


class SharedSurvey(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def exercise(self, changed, variant):
        pilot, child = shared(self.base, changed, variant)
        self.assertTrue((child / "mvs/fused.ply").samefile(pilot / "mvs/fused.ply"))
        self.assertEqual((child / "assembly").is_symlink(), not changed)
        exchange = build_exchange(child, self.base / "exchange", "synthetic", "Synthetic")
        result = regularize(child, exchange, self.base / "review")
        self.assertTrue(resolve(result).decisions["B001"]["replace"])

    def test_structure_unchanged(self):
        self.exercise(False, False)

    def test_rebuilt_structure_after_floor(self):
        self.exercise(True, True)

    def test_reject_replaced_parent_even_if_bytes_match(self):
        parent, child = shared(self.base, False)
        other = self.base / "wrong"
        shutil.copytree(parent / "mvs", other)
        (child / "mvs").unlink()
        (child / "mvs").symlink_to(other)
        with self.assertRaises(ValueError):
            Survey(child)

    def test_reject_changed_parent_receipt(self):
        _, child = shared(self.base, True, True)
        receipt = child / "structure.json"
        save(receipt, dict(load(receipt), parent="pilot"))
        with self.assertRaises(ValueError):
            Survey(child)

    def test_reject_foreign_leaf_or_drift(self):
        parent, child = shared(self.base, False)
        for name in ("fused.ply", "fused.ply.vis"):
            with self.subTest(leaf=name):
                path = parent / "mvs" / name
                other = self.base / name
                path.rename(other)
                path.symlink_to(other)
                with self.assertRaises(ValueError):
                    Survey(child)
                path.unlink()
                path.write_bytes(b"wrong")
                with self.assertRaises(ValueError):
                    Survey(child)
                other.replace(path)

    def split_workspace(self):
        pilot, child = shared(self.base, True, True)
        mvs = child / "mvs"
        mvs.unlink()
        mvs.mkdir()
        for name in ("images", "sparse", "stereo"):
            (mvs / name).symlink_to(pilot / "mvs" / name)
        for name in ("fused.ply", "fused.ply.vis"):
            shutil.copyfile(pilot / "mvs" / name, mvs / name)
        return pilot, child

    def test_reject_local_mvs_even_with_identical_output(self):
        _, child = self.split_workspace()
        with self.assertRaises(ValueError):
            Survey(child)

    def test_local_cloud_and_receipt_cannot_change_a_promotion(self):
        from plyfile import PlyData

        pilot, child = self.split_workspace()
        exchange = build_exchange(child, self.base / "exchange", "synthetic", "Synthetic")
        cloud = child / "mvs/fused.ply"
        original = sha(pilot / "mvs/fused.ply")
        points = PlyData.read(cloud, mmap=False)
        points["vertex"]["z"] += 8
        points.write(cloud)
        self.assertNotEqual(original, sha(cloud))
        receipt = child / "fusion.json"
        record = load(receipt)
        receipt.unlink()
        save(receipt, dict(record, cloud=sha(cloud)))
        self.assertEqual(original, sha(pilot / "mvs/fused.ply"))
        with self.assertRaises(ValueError):
            regularize(child, exchange, self.base / "review")

    def test_parent_record_alone_requires_shared_inputs(self):
        from scene_pipeline.calibration import fusion_workspace

        _, child = shared(self.base, False)
        for name in ("mvs", "fusion.json", "dense_plan.json", "depth.json", "undistorted.json",
                     "source.json", "alignment.json"):
            link = child / name
            src = link.resolve()
            link.unlink()
            (shutil.copytree if src.is_dir() else shutil.copyfile)(src, link)
        with self.assertRaises(ValueError):
            fusion_workspace(child)

    def test_incomplete_ambiguous_and_cyclic_handoff(self):
        from scene_pipeline.calibration import fusion_workspace

        pilot, child = shared(self.base, True)
        record = child / "structure.json"
        data = load(record)
        record.unlink()
        with self.assertRaises(ValueError):
            fusion_workspace(child)
        save(record, data)
        save(child / "variant.json", data)
        with self.assertRaises(ValueError):
            fusion_workspace(child)
        (child / "variant.json").unlink()
        save(pilot / "structure.json", dict(parent=child.name))
        save(record, dict(parent=pilot.name))
        for name in ("mvs", "fusion.json", "dense_plan.json", "depth.json", "undistorted.json",
                     "source.json", "alignment.json"):
            path = pilot / name
            path.rename(self.base / name)
            path.symlink_to(child / name)
        with self.assertRaises(ValueError):
            fusion_workspace(child)

    def test_reject_unmarked_owner_with_linked_camera_tree(self):
        from scene_pipeline.calibration import fusion_workspace

        root = survey(self.base / "pilot")
        for name in ("stereo", "images", "sparse"):
            with self.subTest(name=name):
                local = root / "mvs" / name
                moved = local.rename(self.base / name)
                local.symlink_to(moved)
                with self.assertRaises(ValueError):
                    fusion_workspace(root)
                local.unlink()
                moved.rename(local)

    def test_semantic_manifest_and_masks_must_share_the_complete_handoff(self):
        pilot, child = shared(self.base, True, True)
        for at in (child, self.base / "floor"):
            for name in ("masks", "semantic.json"):
                link = at / name
                target = link.readlink()
                link.unlink()
                if name == "masks":
                    shutil.copytree(pilot/name, link)
                else:
                    shutil.copyfile(pilot/name, link)
                with self.subTest(level=at.name, name=name), self.assertRaisesRegex(ValueError, "parent"):
                    Survey(child)
                if link.is_dir():
                    shutil.rmtree(link)
                else:
                    link.unlink()
                link.symlink_to(target)
        self.assertEqual(Survey(child).proof["point_count"], 4389)

    def test_in_progress_structure_requires_the_explicit_parent(self):
        from observation import Scene
        pilot, child = shared(self.base, True, True)
        record = child/"structure.json"
        complete = load(record)
        record.unlink()
        with self.assertRaises(ValueError):
            Scene(child, check=False)
        with self.assertRaises(ValueError):
            Scene(child, check=False, pending_parent=pilot)
        parent = self.base/"floor"
        self.assertEqual(Scene(child, check=False, pending_parent=parent).packet("a.jpg")[0], [])
        with self.assertRaises(ValueError):
            Scene(child, pending_parent=parent)
        save(record, complete)
        with self.assertRaises(ValueError):
            Scene(child, check=False, pending_parent=parent)
        self.assertEqual(Survey(child).proof["point_count"], 4389)
