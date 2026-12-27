"""Offline T04/T06/T07 regression tests with temporary data and stub executables only."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


SRC = Path(__file__).resolve().parents[1] / "src"
SPEC = importlib.util.spec_from_file_location("synthetic_entry", SRC / "entry.py")
entry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entry)


class PhotoIsolation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "photos"
        self.root.mkdir()
        self.data = b"x" * 1536
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.rows = []
        for i in range(100):
            path = f"flight/{i}.jpg"
            dest = self.root / path
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(self.data)
            self.rows.append(self.row(path, "modeling", f"m{i}"))
        self.rows[1]["group"] = "modeling_dev_check"

    def row(self, path, group, cycle):
        return dict(rel_path=path, cycle=cycle, group=group, sha256=self.digest)

    def check(self, *, sealed=(), fast=False, forbidden=()):
        freeze = self.base / "index.json"
        freeze.write_text(json.dumps({"photos": self.rows}))
        cfg = dict(freeze_path=freeze.name, photos_root=str(self.root))
        calls = []

        def guard(fn):
            def observed(p, *args, **kwargs):
                if not isinstance(p, int) and Path(p).name in forbidden:
                    calls.append(Path(p).name)
                return fn(p, *args, **kwargs)
            return observed

        with patch.object(entry, "PIPE", self.base), \
                patch.object(entry, "load_config", return_value=cfg), \
                patch.object(entry, "sealed_paths", return_value=set(sealed)), \
                patch.object(entry, "a_shared_paths", return_value=set()), \
                patch("builtins.open", guard(open)), patch.object(os, "open", guard(os.open)), \
                patch.object(os, "stat", guard(os.stat)), patch.object(os, "lstat", guard(os.lstat)), \
                contextlib.redirect_stdout(io.StringIO()):
            failures = entry.validate("synthetic", full_digest=not fast)
        self.assertEqual(calls, [], "excluded photo path reached file I/O")
        return [f["check"] for f in failures]

    def test_sealed_paths_are_never_probed(self):
        for prefix in ("", "./"):
            self.rows[0]["rel_path"] = prefix + "sealed.jpg"
            for fast in (False, True):
                with self.subTest(prefix=prefix, fast=fast):
                    self.assertEqual(self.check(sealed=["sealed.jpg"], fast=fast,
                                                forbidden={"sealed.jpg"}), ["sealed_excluded"])

    def test_holdout_backup_metadata_only(self):
        for i in range(11):
            group = "holdout" if i < 10 else "backup"
            self.rows.append(self.row(f"excluded-{i}.jpg", group, f"h{i}"))
        blocked = {p["rel_path"] for p in self.rows[100:]}
        self.assertEqual(self.check(forbidden=blocked), [])
        self.rows[-1].update(dev_check=True, trial=True, dev_seen_thumb=True)
        self.assertCountEqual(self.check(forbidden=blocked, fast=True), [
            "dev_check_in_holdout", "dev_seen_in_holdout", "trial_in_holdout"])

    def test_overlap_with_later_backup(self):
        self.rows.append(self.row("flight/./0.jpg", "backup", "other"))
        self.assertIn("excluded_overlap", self.check(forbidden={"0.jpg"}))
        self.rows[-1]["rel_path"] = str(self.root / "flight/0.jpg")
        self.assertIn("excluded_overlap", self.check(forbidden={"0.jpg"}))

    def test_invalid_identifiers(self):
        cfg = dict(output_root="runs", _path="synthetic.json", _sha=self.digest)
        with patch.object(entry, "PIPE", self.base):
            with self.assertRaisesRegex(SystemExit, "invalid site"):
                entry.load_config("nested/site")
            with patch.object(entry, "load_config", return_value=cfg):
                with self.assertRaisesRegex(SystemExit, "invalid run"):
                    entry.prepare("synthetic", "../unexpected")
        self.assertFalse((self.base / "unexpected").exists())

    def test_cycle_and_denominator_checks_still_apply(self):
        self.rows[0]["group"] = "holdout"
        self.rows[2]["cycle"] = self.rows[0]["cycle"]
        self.assertCountEqual(self.check(forbidden={"0.jpg", "2.jpg"}), [
            "cycle_integrity", "modeling_min_100", "holdout_min_10"])

    def test_unknown_group_cannot_read_photos(self):
        self.rows.append(self.row("other.jpg", "other", "extra"))
        self.assertIn("unknown_group", self.check(forbidden={"other.jpg"}))

    def test_invalid_relative_paths(self):
        for path in (str(self.base / "elsewhere.jpg"), "../elsewhere.jpg",
                     "a/../elsewhere.jpg", r"..\elsewhere.jpg", ""):
            with self.subTest(path=path):
                self.rows[0]["rel_path"] = path
                self.assertIn("photo_path", self.check(forbidden={"elsewhere.jpg"}))

    def test_symlink_root(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.root = alias
        self.assertEqual(self.check(forbidden={"0.jpg"}), ["photo_path"] * len(self.rows))

    def test_symlink_components(self):
        other = self.base / "elsewhere.jpg"
        other.write_bytes(self.data)
        (self.root / "leaf").symlink_to(other)
        (self.root / "directory").symlink_to(self.base, target_is_directory=True)
        for path in ("leaf", "directory/elsewhere.jpg"):
            with self.subTest(path=path):
                self.rows[0]["rel_path"] = path
                self.assertIn("photo_path", self.check())

    def test_missing_size_and_digest(self):
        self.assertEqual(self.check(), [])
        (self.root / "flight/0.jpg").unlink()
        (self.root / "flight/1.jpg").write_bytes(b"small")
        self.rows[20]["sha256"] = "0" * 64
        self.assertCountEqual(self.check(), ["file_exists", "size", "digest", "digest"])
        self.assertCountEqual(self.check(fast=True), ["file_exists", "size", "digest"])


class BatchFailures(unittest.TestCase):
    def run_batch(self, name, fail_at, site="synthetic", overrides=False):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "logs").mkdir()
            calls = home / "calls"
            stub = home / "stub"
            stub.write_text("""#!/bin/bash
if [[ "$EXPECT_OVERRIDES" = 1 ]]; then
    [[ "$PWD" == "$RECON_PIPELINE" && "$HF_HOME" == "$EXPECTED_CACHE" ]] || exit 28
    [[ "$0" == "$RECON_SEG_PYTHON" && "$HF_HUB_OFFLINE" == 1 && "$TRANSFORMERS_OFFLINE" == 1 ]] || exit 29
fi
echo called >> "$HOME/calls"
if [[ $(wc -l < "$HOME/calls") -eq "$FAIL_AT" ]]; then exit 27; fi
echo success
""")
            stub.chmod(0o700)
            (home / "nvidia-smi").symlink_to(stub)
            # Replace host bindings in memory. Preserve the control flow and pipes.
            script = (SRC / name).read_text().splitlines()
            replacements = {"PIPE=": 'PIPE="$HOME"', "COLMAP=": "COLMAP=stub",
                            "cd /": 'cd "$HOME"', "GP=/": "GP=stub",
                            "export HF_HOME=/": 'export HF_HOME="$HOME"'}
            for prefix, fake in replacements.items():
                for i, line in enumerate(script):
                    if line.startswith(prefix):
                        script[i] = fake
            source = "\n".join(script)
            self.assertNotIn("/home/", source)
            env = dict(HOME=tmp, PATH=tmp + os.pathsep + os.defpath, FAIL_AT=str(fail_at))
            pipeline = home / "new pipeline"
            pipeline.mkdir()
            python = home / "mock python"
            python.symlink_to(stub)
            env.update(RECON_PIPELINE=str(pipeline), RECON_SEG_PYTHON=str(python),
                       HF_HOME=str(home / "cache"), EXPECTED_CACHE=str(home / "cache"),
                       EXPECT_OVERRIDES=str(int(overrides)))
            result = subprocess.run(["bash", "-c", source, name, site], cwd=tmp, env=env,
                                    text=True, capture_output=True, timeout=10)
            return result, len(calls.read_text().splitlines()) if calls.exists() else 0

    def test_fail_fast(self):
        for name, total in (("t06_linux.sh", 4), ("t07_v4_all.sh", 3)):
            for at in range(1, total + 1):
                with self.subTest(name=name, at=at):
                    result, n = self.run_batch(name, at)
                    self.assertEqual(result.returncode, 27)
                    self.assertEqual(n, at)
                    self.assertNotIn("ALL_DONE", result.stdout)

    def test_segmentation_environment(self):
        result, n = self.run_batch("t07_v4_all.sh", 0, overrides=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(n, 3)

    def test_invalid_site(self):
        for name in ("", ".", "..", "nested/site"):
            with self.subTest(name=name):
                result, n = self.run_batch("t06_linux.sh", 0, site=name)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(n, 0)

    def test_success(self):
        for name, total in (("t06_linux.sh", 4), ("t07_v4_all.sh", 3)):
            with self.subTest(name=name):
                result, n = self.run_batch(name, 0)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(n, total)


if __name__ == "__main__":
    unittest.main()
