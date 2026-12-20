"""Exercise the real Bash -> Python chain on generated EXIF data, without GPU inference."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest

import test_surveys
from coreio import X, sha


class EntryPoint(unittest.TestCase):
    def test_non_ascii_input_and_receipt_reuse(self):
        fixture = test_surveys.SurveyTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        for i in range(24):
            fixture.jpg(i)
        (X / "jobs").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="smoke_", dir=X / "jobs") as work:
            key = Path(work).name
            cmd = ["bash", str(X / "run_outdoor.sh"), "--id", key, "--images",
                   str(fixture.source), "--batch", "demo01", "--through", "inspect"]
            subprocess.run(cmd, cwd=fixture.source.parent, check=True, timeout=90)
            files = list(Path(work).glob("*/source.json"))
            self.assertEqual(len(files), 1)
            source = json.loads(files[0].read_text())
            self.assertEqual(source["resolutions"], {"128x96": 24})
            self.assertEqual(len(source["files"]), 24)
            self.assertEqual(set(source["counts"]), {"model", "check"})
            self.assertEqual(sum(source["counts"].values()), 24)
            self.assertNotIn(0, source["counts"].values())
            before = (sha(files[0]), files[0].stat().st_mtime_ns)
            subprocess.run(cmd, cwd=fixture.source.parent, check=True, timeout=90)
            self.assertEqual(before, (sha(files[0]), files[0].stat().st_mtime_ns))
