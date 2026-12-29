"""Macro7 contracts and interrupted inference. Only the model runtimes are stand-ins."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from coreio import load, save, sha
from observation import Scene, arrays
import semantic
from vote3d import masks


def detection(**updates):
    obj = dict(cls="vehicle", cid=7, score=.99, box=[0, 0, 10, 10],
               mask=dict(x=0, y=0, w=2, h=2, px=4, data="f0"))
    return dict(obj, **updates)


class Bitmaps(unittest.TestCase):
    def test_valid_and_legacy_id_only(self):
        car = detection()
        np.testing.assert_array_equal(masks((2, 2), [car, detection(cls="building", cid=1)]), 65)
        del car["cls"]
        np.testing.assert_array_equal(masks((2, 2), [car]), 64)

    def test_class_and_bit_agree_even_before_cap(self):
        for obj in (detection(cid=1), detection(cls="building"), detection(cid=8),
                    detection(cid=True, cls="building"), detection(cid=1, cap5=False)):
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                masks((2, 2), [obj])

    def test_invalid_dimensions_or_packed_length(self):
        for changes in (dict(w=0), dict(h=3), dict(w=1.5), dict(data=""), dict(data="f000"),
                        dict(data="  "), dict(px=2)):
            obj = detection()
            obj["mask"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                masks((2, 2), [obj])


class Inputs(dict):
    input_ids = None

    def to(self, device):
        return self


class ModelStandins(unittest.TestCase):
    def setUp(self):
        modules = {k: MagicMock() for k in ("torch", "transformers", "sam2", "sam2.build_sam",
                                            "sam2.sam2_image_predictor", "huggingface_hub")}
        self.enterContext(patch.dict(sys.modules, modules))
        torch = modules["torch"]
        torch.inference_mode = torch.no_grad = nullcontext
        torch.autocast.return_value = nullcontext()
        torch.isfinite.return_value.all.return_value.item.return_value = True
        torch.cuda.max_memory_allocated.return_value = 0
        # Import the real detector functions against isolated runtime doubles.
        for key in ("t07_semantics", "aux"):
            sys.modules.pop(key, None)
        import t07_semantics
        import aux
        self.t = t07_semantics
        self.aux = aux


class Enabled(ModelStandins):
    def test_prompts_filter_and_bits_follow_enabled_without_renumbering(self):
        t = self.t
        proc = MagicMock(return_value=Inputs())
        output = proc.post_process_grounded_object_detection.return_value = [
            dict(boxes=MagicMock(), scores=MagicMock(), text_labels=["residential building"])]
        output[0]["boxes"].detach().cpu().numpy.return_value = np.array([[0, 0, 16, 16]])
        output[0]["scores"].detach().cpu().numpy.return_value = np.array([.99])
        args = (np.zeros((16, 16, 3), np.uint8), proc, MagicMock())
        raw = t.detect(*args, t.VOCAB, True, True)
        self.assertTrue(t.filtering(raw, .30))
        proc.reset_mock()
        with patch.dict(t.VOCAB[0], enabled=False):
            selected = t.detect(*args, t.VOCAB, True, True)
            with self.subTest("prompt"):
                self.assertFalse(any("building" in c.kwargs["text"][0] for c in proc.call_args_list))
            with self.subTest("detector"):
                self.assertFalse(selected)
            with self.subTest("filter"):
                self.assertEqual([r["cid"] for r in t.filtering(raw + [detection()], .30)], [7])
            with self.subTest("bitmap"), self.assertRaises(ValueError):
                masks((2, 2), [detection(cls="building", cid=1)])
            np.testing.assert_array_equal(masks((2, 2), [detection()]), 64)


class Cache(ModelStandins):
    def setUp(self):
        super().setUp()
        self.root = root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.name = "camera.jpg"
        frame = root / "mvs/images" / self.name
        frame.parent.mkdir(parents=True)
        Image.new("RGB", (16, 16)).save(frame)
        self.images = {self.name: sha(frame)}
        save(root / "undistorted.json", dict(images=self.images))
        save(root / "source.json", dict(files=[dict(name=self.name, role="model")]))
        save(root / "dense_plan.json", dict(images=[self.name]))
        self.out = root / "masks/camera.npz"
        self.manifest = root / "semantic.json"
        weights = root / "standins"
        weights.mkdir()
        for name in ("model.safetensors", "config.json", "sam.pt"):
            (weights / name).write_bytes(b"standin")
        save(weights / "preprocessor_config.json", dict(image_mean=[0]*3, image_std=[1]*3))
        sys.modules["huggingface_hub"].snapshot_download.return_value = weights
        self.t.SAM_CKPT = str(weights / "sam.pt")
        package = weights/"sam2"
        sys.modules["sam2"].__file__ = str(package/"__init__.py")
        self.sam_config = package/self.t.SAM_CFG
        self.sam_config.parent.mkdir(parents=True)
        self.sam_config.write_bytes(b"sam config")
        self.aux.WEIGHTS = weights
        self.enterContext(patch.object(semantic.pkg, "version", return_value="standin"))
        self.enterContext(patch.object(semantic, "log"))
        # Satisfy only the pinned model precondition. All frame/code digests are real.
        self.enterContext(patch.object(semantic, "sha", lambda path:
            "6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9"
            if Path(path) == weights / "model.safetensors" else sha(path)))
        seg = self.t.SegformerForSemanticSegmentation.from_pretrained.return_value.cuda.return_value.eval.return_value
        seg.config.id2label = {i: row[0] for i, row in enumerate(self.aux.LABELS)}
        self.aux.probs = MagicMock()
        probs = self.aux.probs.return_value
        probs.sum.return_value.max.return_value.item.return_value = .9
        probs[0].mul.return_value.round.return_value.byte.return_value.cpu.return_value.numpy.return_value = (
            np.full((7, 3, 4), 10, np.uint8))
        self.t.detect = MagicMock(return_value=[dict(cls="vehicle", cid=7, score=.99, box=[0, 0, 10, 10])])
        mask = np.zeros((1, 16, 16), bool)
        mask[0, :10, :10] = True
        self.t.SAM2ImagePredictor.return_value.predict.return_value = mask, [.8], None

    def scene(self):
        s = Scene.__new__(Scene)
        s.semantic = load(self.manifest)
        s.mask_rows = {self.name: s.semantic["frames"][0]}
        s.hashes = {self.name: s.semantic["frames"][0]["sha256"]}
        s.mask_dir = self.out.parent
        s.approved = self.images
        with Image.open(self.root / "mvs/images" / self.name) as frame:
            s.fs = {self.name: frame.size}
        return s

    def test_interrupted_publish_reuses_bytes_without_model_calls(self):
        def interrupt(path, rows):
            if path == self.manifest:
                raise InterruptedError
            save(path, rows)

        with patch.object(semantic, "save", interrupt), self.assertRaises(InterruptedError):
            semantic.predict(self.root)
        before = sha(self.out)
        self.t.detect.reset_mock()
        semantic.predict(self.root)
        self.t.detect.assert_not_called()
        self.assertEqual(self.scene().hashes[self.name], before)
        self.assertEqual(sha(self.out), before)

    def test_legacy_manifest_without_sidecars_remains_readable(self):
        semantic.predict(self.root)
        for p in self.out.parent.iterdir():
            if p.name not in ("binding.json", self.out.name):
                p.unlink()
        self.t.detect.reset_mock()
        before = self.manifest.read_bytes()
        semantic.predict(self.root)
        self.t.detect.assert_not_called()
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(self.scene().packet(self.name)[0][0]["cid"], 7)
        self.manifest.unlink()
        with self.assertRaisesRegex(ValueError, self.name):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())

    def test_interrupted_resume_rejects_changed_payload_even_if_plausible(self):
        semantic.predict(self.root)
        original = arrays(self.out)
        dets = json.loads(str(original["dets"]))
        for label, changes in (
            ("score", dict(dets=json.dumps([dict(dets[0], score=.98)]))),
            ("class", dict(dets=json.dumps([dict(dets[0], cid=1)]))),
            ("probability", dict(p=original["p"] + 1)),
            ("shape", dict(rgb_shape=[16, 17, 3])),
            ("input", dict(input_sha="other")),
        ):
            self.manifest.unlink(missing_ok=True)
            np.savez_compressed(self.out, **dict(original, **changes))
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, self.name):
                    semantic.predict(self.root)
                self.assertFalse(self.manifest.exists())

    def test_complete_manifest_cannot_recreate_a_missing_binding(self):
        semantic.predict(self.root)
        binding = self.out.parent / "binding.json"
        before = self.manifest.read_bytes()
        binding.unlink()
        with self.assertRaisesRegex(ValueError, "binding"):
            semantic.predict(self.root)
        self.assertFalse(binding.exists())
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_interrupted_files_cannot_recreate_a_missing_binding(self):
        semantic.predict(self.root)
        self.manifest.unlink()
        binding = self.out.parent / "binding.json"
        binding.unlink()
        with self.assertRaisesRegex(ValueError, "binding"):
            semantic.predict(self.root)
        self.assertFalse(binding.exists())
        self.assertFalse(self.manifest.exists())

    def test_complete_manifest_cannot_be_replaced_after_drift(self):
        semantic.predict(self.root)
        before = self.manifest.read_bytes()
        data = arrays(self.out)
        data["p"] += 1
        np.savez_compressed(self.out, **data)
        with self.assertRaisesRegex(ValueError, self.name):
            semantic.predict(self.root)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_complete_manifest_checks_per_frame_and_batch_counts(self):
        semantic.predict(self.root)
        original = self.manifest.read_bytes()
        for row in ("frame", "batch"):
            batch = json.loads(original)
            target = batch["frames"][0] if row == "frame" else batch
            target["counts"] = {"1": 1000}
            save(self.manifest, batch)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "counts"):
                semantic.predict(self.root)

    def test_packet_checks_even_previously_receipted_payloads(self):
        semantic.predict(self.root)
        original = arrays(self.out)
        row = json.loads(str(original["dets"]))[0]
        id_only = dict(row)
        del id_only["cls"]
        for changes in (dict(dets=json.dumps([dict(row, cid=1)])), dict(dets=json.dumps([id_only])),
                        dict(rgb_shape=[15, 16, 3]), dict(rgb_shape=16),
                        dict(p=np.zeros((6, 3, 4), np.uint8)), dict(p=np.full((7, 3, 4), 255, np.uint8)),
                        dict(p=original["p"].astype(float))):
            np.savez_compressed(self.out, **dict(original, **changes))
            scene = self.scene()
            scene.hashes[self.name] = scene.mask_rows[self.name]["sha256"] = sha(self.out)
            with self.subTest(fields=list(changes)), self.assertRaisesRegex(ValueError, self.name):
                scene.packet(self.name)

    def test_packet_rechecks_bytes_after_open(self):
        semantic.predict(self.root)
        scene = self.scene()
        data = arrays(self.out)
        data["p"] += 1
        np.savez_compressed(self.out, **data)
        with self.assertRaisesRegex(ValueError, self.name):
            scene.packet(self.name)

    def test_disabled_channel_stays_in_place_and_zero(self):
        with patch.dict(self.t.VOCAB[5], enabled=False):
            semantic.predict(self.root)
            det, p = self.scene().packet(self.name)
            self.assertEqual(det[0]["cid"], 7)
            np.testing.assert_array_equal(p[:, 0, 0], [10, 10, 10, 10, 10, 0, 10])

    def resized(self, shape, pixels):
        frame = self.root / "mvs/images" / self.name
        Image.new("RGB", shape[::-1]).save(frame)
        self.images[self.name] = sha(frame)
        save(self.root / "undistorted.json", dict(images=self.images))
        a = np.zeros(shape, bool)
        a.flat[:pixels] = True
        self.t.SAM2ImagePredictor.return_value.predict.return_value = a[None], [.8], None

    def test_area_is_the_full_frame_not_box_or_crop(self):
        self.resized((20, 30), 180)
        semantic.predict(self.root)
        q = json.loads(str(arrays(self.out)["dets"]))[0]
        self.assertEqual(q["mask"]["px"], 180)
        self.assertEqual((masks((20, 30), [q, q]) == 64).sum(), 180)

    def test_just_over_cap_retained_as_rejected_detection(self):
        self.resized((20, 30), 181)
        semantic.predict(self.root)
        q = json.loads(str(arrays(self.out)["dets"]))[0]
        self.assertNotIn("mask", q)
        self.assertEqual(q["mask_rejection"], dict(reason="area_cap", px=181, frame_px=600, cap=.3))
        self.assertFalse(masks((20, 30), [q]).any())
        self.assertEqual(load(self.manifest)["counts"], {})

    def test_full_frame_candidate_never_becomes_vehicle_vote(self):
        self.resized((64, 64), 4096)
        semantic.predict(self.root)
        q = json.loads(str(arrays(self.out)["dets"]))[0]
        self.assertFalse(masks((64, 64), [q]).any())
        self.assertEqual(q["mask_rejection"]["px"], 4096)
        self.assertEqual(len(json.loads(str(arrays(self.out)["candidates"]))), 1)

    def test_count_types_and_sidecar_consistency(self):
        self.resized((20, 30), 120)
        semantic.predict(self.root)
        body = self.manifest.read_bytes()
        for field in ("frames", "batch"):
            for value in (True, 1.0, "1"):
                summary = json.loads(body)
                target = summary[field][0] if field == "frames" else summary
                target["counts"]["7"] = value
                save(self.manifest, summary)
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    semantic.predict(self.root)
        self.manifest.write_bytes(body)
        side = self.out.with_suffix(".npz.receipt.json")
        good = load(side)
        for k in ("name", "sha256", "source", "input_sha"):
            save(side, {**good, k: "different"})
            with self.subTest(k=k), self.assertRaises(ValueError):
                semantic.predict(self.root)
        save(side, good)
        semantic.predict(self.root)

    def test_zero_based_or_nonfinite_area_cap_never_authorizes_prediction(self):
        self.resized((20, 30), 120)
        for bad in (True, 0, float("nan"), 1.01, -1):
            with self.subTest(cap=bad), patch.dict(self.t.VOCAB[-1], area_cap=bad):
                with self.assertRaises(ValueError):
                    semantic.predict(self.root)
                self.assertFalse(self.manifest.exists())

    def test_duplicate_plan_is_not_one_frame(self):
        save(self.root / "dense_plan.json", dict(images=[self.name, self.name]))
        with self.assertRaisesRegex(ValueError, "segmentation split"):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())
        self.t.detect.assert_not_called()

    def test_same_digest_across_all_receipts_does_not_bypass_payload_rules(self):
        semantic.predict(self.root)
        original = arrays(self.out)
        row = json.loads(str(original["dets"]))[0]
        side = self.out.with_suffix(".npz.receipt.json")
        for changes, reason in (
            (dict(dets=json.dumps([dict(row, cid=1)])), "class mismatch"),
            (dict(rgb_shape=[15, 16, 3]), "mask dimension"),
            (dict(p=np.zeros((6, 3, 4), np.uint8)), "ADE shape"),
            (dict(p=np.full((7, 3, 4), 255, np.uint8)), "ADE probabilities"),
            (dict(p=original["p"].astype(float)), "ADE shape"),
        ):
            np.savez_compressed(self.out, **dict(original, **changes))
            save(side, dict(load(side), sha256=sha(self.out)))
            batch = load(self.manifest)
            batch["frames"][0]["sha256"] = sha(self.out)
            save(self.manifest, batch)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.scene().packet(self.name)

    def test_rejected_mask_may_not_vote_even_with_matching_receipts(self):
        shape = (20, 30)
        self.resized(shape, 110)
        semantic.predict(self.root)
        original = arrays(self.out)
        row = json.loads(str(original["dets"]))[0]
        self.assertEqual(row["mask"]["px"], 110)
        semantic.validate_detections(shape, [row], self.name)
        self.assertEqual(np.count_nonzero(masks(shape, [row])), 110)
        row["mask_rejection"] = dict(reason="area_cap", px=110, frame_px=600, cap=.3)
        reason = "rejected mask still present"
        for name, consume in (
            ("named", lambda: semantic.validate_detections(shape, [row], self.name)),
            ("bitmap", lambda: masks(shape, [row])),
            ("bitmap without cap", lambda: masks(shape, [row], cap=False)),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, reason):
                consume()
        np.savez_compressed(self.out, **dict(original, dets=json.dumps([row])))
        side = self.out.with_suffix(".npz.receipt.json")
        save(side, dict(load(side), sha256=sha(self.out)))
        batch = load(self.manifest)
        batch["frames"][0]["sha256"] = sha(self.out)
        save(self.manifest, batch)
        paths = self.out, side, self.manifest
        before = [sha(p) for p in paths]
        for name, read in (
            ("packet", lambda: self.scene().packet(self.name)),
            ("resume", lambda: semantic.predict(self.root)),
            ("verify", lambda: semantic.verify_completed(self.root)),
        ):
            with self.subTest(reader=name), self.assertRaisesRegex(ValueError, reason):
                read()
            self.assertEqual([sha(p) for p in paths], before)

    def test_named_frame_cap_checks_the_encoded_area(self):
        shape = (20, 30)
        for count in (99, 100, 180, 181):
            pixels = np.zeros(shape, bool)
            pixels.flat[:count] = True
            row = detection(mask=dict(x=0, y=0, w=30, h=20, px=count,
                                      data=np.packbits(pixels).tobytes().hex()))
            self.assertEqual(np.count_nonzero(masks(shape, [row])), count)
            if 100 <= count <= 180:
                semantic.validate_detections(shape, [row], self.name)
            else:
                reason = "area_cap" if count > 180 else "minimum_pixels"
                with self.subTest(count=count), self.assertRaisesRegex(ValueError, reason):
                    semantic.validate_detections(shape, [row], self.name)

    def test_unknown_class_cannot_produce_a_mask(self):
        pixels = np.ones((20, 30), bool)
        for value in (0, 8, True, 7.0):
            det = dict(cid=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "unknown macro7 class"):
                semantic.attach_mask(det, pixels, .8, pixels.shape)
            self.assertEqual(det, dict(cid=value))

    def test_packet_must_recount_a_plausible_mask(self):
        self.resized((20, 30), 120)
        semantic.predict(self.root)
        for bad in (True, 1.0, 9999):
            batch = load(self.manifest)
            batch["frames"][0]["counts"] = batch["counts"] = {"7": bad}
            save(self.manifest, batch)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "counts"):
                self.scene().packet(self.name)

    def test_mask_boundary_and_buffer_contract(self):
        for count in (0, 99, 100, 180, 181):
            mask = np.zeros((20, 30), bool)
            mask.flat[:count] = True
            det = dict(cid=7, cls="vehicle")
            semantic.attach_mask(det, mask, .8, (20, 30))
            if 100 <= count <= 180:
                self.assertEqual(det["mask"]["px"], count)
            else:
                self.assertNotIn("mask", det)
                reason = "minimum_pixels" if count < 100 else "area_cap"
                self.assertEqual(det["mask_rejection"]["reason"], reason)
        for arr, shape in [(np.zeros((0, 2), bool), (0, 2)), (mask, (30, 20)),
                           (mask.astype("u1"), mask.shape)]:
            with self.subTest(shape=shape, dtype=arr.dtype), self.assertRaises(ValueError):
                semantic.attach_mask(dict(cid=7), arr, .8, shape)

    def test_inference_never_populates_a_linked_mask_directory(self):
        elsewhere = self.root/"other_masks"
        elsewhere.mkdir()
        self.out.parent.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "linked mask"):
            semantic.predict(self.root)
        self.assertFalse(list(elsewhere.iterdir()))

    def test_load_cannot_switch_back_to_original_before_signing(self):
        weights = Path(self.t.SAM_CKPT)
        original = weights.read_bytes()

        def transient(*args, **kwargs):
            # Both content checks see A, but the loader saw B at the same path.
            saved = weights.with_suffix(".saved")
            weights.rename(saved)
            weights.write_bytes(b"different")
            self.assertEqual(weights.read_bytes(), b"different")
            restored = weights.with_suffix(".restore")
            restored.write_bytes(saved.read_bytes())
            restored.replace(weights)
            return object()

        self.t.build_sam2.side_effect = transient
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())
        self.assertFalse(self.out.exists())
        self.assertEqual(weights.read_bytes(), original)
        self.t.build_sam2.side_effect = None
        semantic.predict(self.root)
        semantic.verify_completed(self.root)
        self.assertEqual(self.t.detect.call_count, 1)

    def test_model_swapped_on_load_cannot_succeed_after_retry(self):
        # A clean load has no detection. The other model would add one.
        self.resized((64, 64), 100)
        weights = Path(self.t.SAM_CKPT)
        original = weights.read_bytes()
        loaded = []

        def switch(*args, **kwargs):
            if not loaded:
                weights.write_bytes(b"model B")
            loaded.append(weights.read_bytes())
            self.t.detect.return_value = [] if loaded[-1] == original else [
                dict(cls="vehicle", cid=7, score=.99, box=[0, 0, 10, 10])]
            return object()

        self.t.build_sam2.side_effect = switch
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())
        weights.write_bytes(original)
        semantic.predict(self.root)
        semantic.verify_completed(self.root)
        self.assertEqual(load(self.manifest)["counts"], {})
        self.assertEqual(loaded, [b"model B", original])
        self.assertEqual(self.scene().packet(self.name)[0], [])

    def two_frame_scene(self):
        other = "later.jpg"
        f = self.root/"mvs/images"/other
        Image.new("RGB", (16, 16)).save(f)
        images = dict(self.images, **{other: sha(f)})
        save(self.root/"undistorted.json", dict(images=images))
        save(self.root/"source.json", dict(files=[dict(name=n, role="model") for n in images]))
        save(self.root/"dense_plan.json", dict(images=list(images)))
        return images

    def test_inference_drift_and_retry_keep_only_prior_valid_frame(self):
        images = self.two_frame_scene()
        weights = Path(self.t.SAM_CKPT)
        original = weights.read_bytes()

        def drift(*args):
            if self.t.detect.call_count == 2:
                weights.write_bytes(b"model B")
            return []

        self.t.detect.side_effect = drift
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())
        trusted = sha(self.out)
        weights.write_bytes(original)
        semantic.predict(self.root)
        semantic.verify_completed(self.root)
        self.assertEqual(self.t.detect.call_count, 3)
        self.assertEqual(sha(self.out), trusted)
        self.assertEqual([f["name"] for f in load(self.manifest)["frames"]], list(images))

    def test_ordinary_interruption_resumes_after_first_verified_frame(self):
        self.two_frame_scene()
        self.t.detect.side_effect = [[], InterruptedError(), []]
        with self.assertRaises(InterruptedError):
            semantic.predict(self.root)
        trusted = sha(self.out)
        semantic.predict(self.root)
        semantic.verify_completed(self.root)
        self.assertEqual(self.t.detect.call_count, 3)
        self.assertEqual(sha(self.out), trusted)

    def test_current_sam_package_and_config_required_for_reuse(self):
        semantic.predict(self.root)
        digest = sha(self.manifest)
        config = self.sam_config
        original = config.read_bytes()
        for change in ("yaml", "version"):
            with self.subTest(change=change):
                if change == "yaml":
                    config.write_bytes(b"different config")
                with patch.object(semantic.pkg, "version", side_effect=lambda name:
                                  "v2" if change == "version" and name == "SAM-2" else "standin"):
                    with self.assertRaisesRegex(ValueError, "cache mismatch"):
                        semantic.verify_completed(self.root)
                config.write_bytes(original)
                semantic.verify_completed(self.root)
                self.assertEqual(sha(self.manifest), digest)
        self.assertEqual(self.t.detect.call_count, 1)

    def test_changed_weights_during_inference_block_manifest(self):
        def replace(*args):
            Path(self.t.SAM_CKPT).write_bytes(b"changed model")
            return []
        self.t.detect.side_effect = replace
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.assertFalse(self.manifest.exists())

    def test_separate_segmentation_runtime_must_confirm_current_binding(self):
        semantic.predict(self.root)
        key = load(self.manifest)["source"]
        with patch.object(semantic, "GP", self.root/"seg-python"), patch("subprocess.run") as run:
            for code, text in ((1, key), (0, ""), (0, "f"*64)):
                run.return_value = SimpleNamespace(returncode=code, stdout=text)
                with self.subTest(code=code, length=len(text)), self.assertRaises(ValueError):
                    semantic.verify_completed(self.root)
            run.return_value = SimpleNamespace(returncode=0, stdout=key+"\n")
            semantic.verify_completed(self.root)
            self.assertEqual(run.call_count, 4)
            self.assertEqual(Path(run.call_args.args[0][0]), semantic.GP)
        self.assertEqual(self.t.detect.call_count, 1)

    def external_checkpoint(self, directory):
        outside = self.root / "external"
        a, b = outside / "a", outside / "b"
        for folder, content in ((a, b"model A"), (b, b"model B")):
            folder.mkdir(parents=True)
            (folder / "sam.pt").write_bytes(content)
        link = outside / "active"
        self.t.SAM_CKPT = str(link / "sam.pt" if directory else link)

        def point_at(folder):
            link.unlink(missing_ok=True)
            link.symlink_to(folder if directory else folder / "sam.pt")

        point_at(a)
        return point_at, a, b

    def check_transient_checkpoint(self, directory):
        self.resized((20, 30), 110)
        point_at, a, b = self.external_checkpoint(directory)
        seen = []

        def load_sam(config, checkpoint, **kwargs):
            if not seen:
                point_at(b)
            try:
                current = checkpoint.read() if hasattr(checkpoint, "read") else Path(checkpoint).read_bytes()
                seen.append(current)
                if current == b"model A":
                    self.t.detect.return_value = []
            finally:
                if len(seen) == 1:
                    point_at(a)
            return object()

        self.t.build_sam2.side_effect = load_sam
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.assertEqual(seen, [b"model A"])
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_suffix(".npz.receipt.json").exists())
        self.assertFalse(self.manifest.exists())
        self.t.detect.assert_not_called()
        semantic.predict(self.root)
        semantic.verify_completed(self.root)
        self.assertEqual(seen, [b"model A", b"model A"])
        self.assertEqual(load(self.manifest)["counts"], {})

    def test_external_sam_file_link_switch_and_retry(self):
        self.check_transient_checkpoint(False)

    def test_external_sam_parent_link_switch_and_retry(self):
        self.check_transient_checkpoint(True)

    def test_sam_loader_does_not_receive_a_different_checkpoint_after_binding(self):
        point_at, _, b = self.external_checkpoint(False)

        def drift(*args, **kwargs):
            point_at(b)
            return object()

        self.t.AutoProcessor.from_pretrained.side_effect = drift
        with self.assertRaisesRegex(ValueError, "changed"):
            semantic.predict(self.root)
        self.t.build_sam2.assert_not_called()
        self.assertFalse(self.manifest.exists())
        self.assertFalse(self.out.exists())

    def test_stable_readonly_checkpoint_stream_is_closed_after_load(self):
        path = Path(self.t.SAM_CKPT)
        path.chmod(0o400)
        observed = []

        def read(config, checkpoint, **kwargs):
            self.assertEqual(config, self.t.SAM_CFG)
            self.assertEqual(kwargs["device"], "cuda")
            self.assertEqual(checkpoint.tell(), 0)
            self.assertEqual(checkpoint.read(), path.read_bytes())
            observed.append(checkpoint)
            return object()

        self.t.build_sam2.side_effect = read
        semantic.predict(self.root)
        self.assertEqual(len(observed), 1)
        self.assertTrue(observed[0].closed)
        semantic.verify_completed(self.root)
        self.t.build_sam2.assert_called_once()
