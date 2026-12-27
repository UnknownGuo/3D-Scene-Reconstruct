"""Keep image inspection independent of the geometry toolchain."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import integrated
from coreio import X, save, sha


class InspectionRuntime(unittest.TestCase):
    def test_no_geometry_import(self):
        script = """
import sys
for key in ('builders', 'pycolmap', 'plyfile', 'cv2'):
    sys.modules[key] = None
import runner, preflight, dense
"""
        subprocess.run([sys.executable, '-B', '-c', script], cwd=X, check=True, timeout=30)

    def test_finish_selects_only_the_supplied_execution_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot, raw = root / 'pilot', root / 'raw'
            source = dict(root=str(raw), key='demo')
            for folder in (root, pilot):
                save(folder / 'source.json', source)
            (root / 'assembly').mkdir()
            coarse = root / 'assembly/Scene.blend'
            coarse.write_bytes(b'synthetic')
            save(root / 'review_version.json', dict(
                code={'rev': 'test'}, source=sha(root / 'source.json'),
                coarse=sha(coarse), images=str(raw), trial=pilot.name))
            save(root / 'freeze.json', {})
            step = Mock()
            with patch.object(integrated, 'verify') as verify, \
                    patch.object(integrated, 'step', side_effect=AssertionError), \
                    patch.object(integrated, 'revision', side_effect=AssertionError):
                integrated.finish(root, 'demo', raw, pilot, None, 'audit',
                                  revision_fn=lambda: {'rev': 'test'}, step_fn=step)
            self.assertEqual(verify.call_count, 2)
            self.assertEqual([c.args[1] for c in step.call_args_list], ['query', 'projection'])
