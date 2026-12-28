"""Faults at the final recovery, staging, and prefetch boundaries."""

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fusion_storage as store
import prefetch_masks as prefetch
from scene_pipeline.calibration import calibration
import recover_mvs
from test_job_fixtures import depth_job
from coreio import fingerprint, load, save, sha


class WorkingSet(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.root = self.path / "site" / "batch"
        self.root.mkdir(parents=True)
        self.cache = self.path / "copy"
        env = patch.dict(os.environ, RECON_MVS_CACHE=str(self.cache))
        env.start()
        self.addCleanup(env.stop)
        self.names = getattr(self, "names", ["a.jpg", "b.jpg"])
        self.rows = []
        files = [dict(name=n, role="model") for n in self.names]
        self.model = self.root / "mvs"
        images = {}
        for name in self.names:
            images[name] = self.write("images/" + name)
            self.rows.append(dict(
                name=name,
                z_sha=self.write(f"stereo/depth_maps/{name}.geometric.bin"),
                n_sha=self.write(f"stereo/normal_maps/{name}.geometric.bin")))
        self.write("sparse/images.bin")
        self.write("sparse/cameras.bin")
        self.write("sparse/points3D.bin")
        self.cfg = self.model / "stereo/fusion.cfg"
        self.cfg.write_text("".join(n + "\n" for n in self.names))
        save(self.root / "undistorted.json", dict(images=images, calibration=calibration(self.model)))
        save(self.root / "source.json", dict(files=files, digest=fingerprint(files)))
        save(self.root / "dense_plan.json", dict(images=self.names, source=fingerprint(files)))
        save(self.root / "depth.json", dict(frames=self.rows, execution=depth_job(self.root)))
        self.old = self.root / "restart" / "tag"
        self.prior = dict(ok={r["name"]: dict(z=r["z_sha"], normal=r["n_sha"])
                              for r in self.rows}, invalid={}, absent=[])
        self.mark()

    def mark(self):
        save(self.old / "geometric.json", self.prior)
        save(self.old / "start.json", dict(input=sha(self.root / "dense_plan.json"),
                                             audit=sha(recover_mvs.__file__)))
        save(self.old / "verified.json", dict(start=sha(self.old / "start.json"), stages=dict(geometric=sha(self.old / "geometric.json"))))

    def write(self, rel):
        dest = self.model / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rel)
        return sha(dest)

    def finish(self, rows):
        save(self.root / "depth.json", dict(frames=rows, execution=depth_job(self.root)))
        recover_mvs.post(self.root, "tag")
        return load(self.old / "continuity.json")

    def test_reuse_counts_frame_identity_before_comparing_hashes(self):
        a, b = self.rows
        for rows, reason in (([a, a], "duplicate"), ([a], "missing"),
                             ([a, dict(b, name="c.jpg")], "foreign")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.finish(rows)
        self.assertFalse((self.old / "continuity.json").exists())
        self.assertEqual(self.finish([b, a])["reused"], 2)
        file = self.model / "stereo/normal_maps/b.jpg.geometric.bin"
        with self.assertRaises(ValueError):
            self.finish([a, dict(b, n_sha="changed")])
        file.write_bytes(b"changed")
        self.assertEqual(self.finish([a, dict(b, n_sha=sha(file))])["changed"], ["b.jpg"])

    def test_missing_and_invalid_sets_are_disjoint(self):
        self.prior["ok"].pop("b.jpg")
        self.prior["absent"] = ["a.jpg"]
        self.mark()
        with self.assertRaises(ValueError):
            self.finish(self.rows)
        self.prior["absent"] = ["b.jpg"]
        self.mark()
        self.assertEqual(self.finish(self.rows)["recomputed"], 1)
        self.prior.update(invalid={"b.jpg": {}}, absent=[])
        self.mark()
        self.assertEqual(self.finish(self.rows)["empty"], 1)

    def test_confirm_rechecks_ticket_and_physical_pairs_in_all_classes(self):
        first = self.old / "start.json"
        mark = load(first)
        save(first, dict(mark, audit="changed"))
        with self.assertRaises(ValueError):
            self.finish(self.rows)
        self.mark()
        spec = self.root / "dense_plan.json"
        data = spec.read_bytes()
        spec.write_bytes(data + b" ")
        with self.assertRaises(ValueError):
            self.finish(self.rows)
        spec.write_bytes(data)
        a, b = self.rows
        for state in ("ok", "invalid", "absent"):
            if state != "ok":
                self.prior["ok"].pop("b.jpg", None)
                self.prior["invalid"] = {"b.jpg": {}} if state == "invalid" else {}
                self.prior["absent"] = ["b.jpg"] if state == "absent" else []
                self.mark()
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    self.finish([a, {"name": "b.jpg"}])
                normal = self.model / "stereo/normal_maps/b.jpg.geometric.bin"
                original = normal.read_bytes()
                normal.unlink()
                with self.assertRaises(ValueError):
                    self.finish(self.rows)
                normal.write_bytes(original)
        self.assertFalse((self.old / "continuity.json").exists())

    def test_staging_uses_frame_identity_not_completion_order(self):
        before = store.manifest(self.root)
        save(self.root / "depth.json", dict(frames=self.rows[::-1], execution=depth_job(self.root)))
        self.assertEqual(store.manifest(self.root)["files"], before["files"])

    def staged(self):
        dst = store.staging(self.root, "cache")
        index = store.manifest(self.root)
        shutil.copytree(self.model, dst / "mvs")
        save(dst / "inputs.json", index)
        total = sum((self.model / k).stat().st_size for k in index["files"])
        save(dst / "ready.json", dict(index=sha(dst / "inputs.json"),
                                      n=len(index["files"]), size=total))
        return dst

    def test_recheck_each_staged_file_with_same_length(self):
        dst = self.staged()
        for rel in store.manifest(self.root)["files"]:
            p = dst / "mvs" / rel
            expected = p.read_bytes()
            p.write_bytes(bytes([expected[0] ^ 1]) + expected[1:])
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                store.ready(self.root, "cache")
            p.write_bytes(expected)
        self.assertEqual(store.ready(self.root, "cache"), dst)

    def test_missing_linked_and_extra_content(self):
        dst = self.staged()
        image = dst / "mvs/images/a.jpg"
        image.unlink()
        with self.assertRaises(ValueError):
            store.ready(self.root, "cache")
        image.symlink_to(self.model / "images/a.jpg")
        with self.assertRaises(ValueError):
            store.ready(self.root, "cache")
        image.unlink()
        shutil.copyfile(self.model / "images/a.jpg", image)
        (dst / "mvs/sparse/extra.bin").write_bytes(b"surprise")
        with self.assertRaises(ValueError):
            store.ready(self.root, "cache")

    def test_modified_ready_counters(self):
        dst = self.staged()
        ready = dst / "ready.json"
        actual = load(ready)
        for field, value in [("n", 1), ("size", 1), ("size", float(actual["size"]))]:
            save(ready, {**actual, field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                store.ready(self.root, "cache")


class PrefetchLog(unittest.TestCase):
    def setUp(self):
        import contextlib
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root = base / "site" / "batch"
        self.root.mkdir(parents=True)
        self.log = self.root / "mvs.log.steps"
        binary = base / "colmap"
        binary.write_text("synthetic driver")
        self.enterContext(patch.object(prefetch, "COL", binary))
        self.cmd = [str(binary), "patch_match_stereo", "--workspace_path", str(self.root / "mvs"),
                    "--PatchMatchStereo.gpu_index", "0", "--PatchMatchStereo.geom_consistency", "1",
                    "--PatchMatchStereo.cache_size", "4", "--PatchMatchStereo.num_iterations", "3",
                    "--PatchMatchStereo.num_samples", "12"]
        save(self.root / "dense_plan.json", dict(iterations=3, samples=12, binary=sha(binary)))
        self.ok = {"cmd": self.cmd, "exit": 0, "binding": {
            "plan": sha(self.root / "dense_plan.json"), "binary": sha(binary)}}
        self.fail = dict(self.ok, exit=1)
        self.publish = self.enterContext(patch.object(prefetch, "publish"))
        for obj, key, value in [
            (prefetch, "gpu", contextlib.nullcontext),
            (prefetch, "X", base),
            (prefetch, "path_for", lambda site, run: base / site / run),
            (prefetch, "prepare", lambda *args: {"frames": 2}),
            (prefetch.semantic, "predict", lambda *args: None),
        ]:
            self.enterContext(patch.object(obj, key, value))

    def write(self, *events):
        self.log.write_text("".join(json.dumps(e) + "\n" for e in events))

    def prepare(self):
        prefetch.main("prepare", "site", "batch", "cache")

    def test_single_and_failed_then_retried(self):
        self.write(self.ok)
        self.prepare()
        self.write(self.fail, self.ok)
        self.prepare()
        self.assertEqual(self.publish.call_count, 2)

    def test_terminal_failure_or_changed_command(self):
        for last in (self.fail, {}, dict(self.ok, exit=False), dict(self.ok, cmd=[]),
                     dict(self.ok, cmd=self.cmd[:-1] + ["99"]),
                     dict(self.ok, cmd=self.cmd[:3] + ["elsewhere"] + self.cmd[4:])):
            self.write(last)
            with self.subTest(last=last), self.assertRaises(ValueError):
                self.prepare()
        self.write(self.ok, self.fail)
        with self.assertRaises(ValueError):
            self.prepare()
        self.publish.assert_not_called()

    def test_partial_tail_and_append_during_inference(self):
        self.write(self.ok)
        with self.log.open("a") as f:
            f.write('{"exit":')
        with self.assertRaises(ValueError):
            self.prepare()
        self.write(self.ok)

        def appended(*args):
            with self.log.open("a") as f:
                f.write(json.dumps(self.fail) + "\n")

        with patch.object(prefetch.semantic, "predict", appended), self.assertRaises(ValueError):
            self.prepare()
        self.publish.assert_not_called()

    def test_plan_and_binary_are_bound_to_the_terminal_event(self):
        self.write(self.ok)
        plan = self.root / "dense_plan.json"
        before = load(plan)

        def change(*args):
            prefetch.COL.write_bytes(b"different engine")
            save(plan, dict(before, binary=sha(prefetch.COL)))

        with patch.object(prefetch.semantic, "predict", change), self.assertRaises(ValueError):
            self.prepare()
        with self.assertRaises(ValueError):
            self.prepare()
        self.publish.assert_not_called()

    def test_real_success_and_failed_process_keep_binding(self):
        import sys
        from coreio import safe_run
        log=self.root / "actual.log"
        binding=self.ok["binding"]
        safe_run([sys.executable,"-c","pass"],log,binding=binding)
        with self.assertRaises(RuntimeError):
            safe_run([sys.executable,"-c","raise SystemExit(17)"],log,binding=binding)
        rows=[json.loads(s) for s in (self.root/"actual.log.steps").read_text().splitlines()]
        self.assertEqual([r["exit"]for r in rows],[0,17])
        self.assertEqual([r["binding"]for r in rows],[binding,binding])
