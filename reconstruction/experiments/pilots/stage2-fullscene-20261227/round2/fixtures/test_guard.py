import unittest, json, os, importlib.util
from pathlib import Path

class Guard(unittest.TestCase):
    def test_budget(self):
        self.assertIsNotNone(importlib.util.find_spec('detect'),'no guarded producer')
        import detect as d
        self.assertLessEqual(d.budget(18226,0,[]),7680)
        self.assertEqual(d.budget(18226,30,[]),0)
        self.assertEqual(d.budget(12288,0,[]),0)
        self.assertEqual(d.budget(18226,0,['python.exe']),0)
        self.assertGreaterEqual(18226-d.budget(18226,0,[]),10240)

    def test_real_reserve_includes_docker(self):
        import detect as d
        self.assertTrue(hasattr(d,'headroom'),'WDDM free ignores Docker')
        self.assertEqual(d.headroom(24983,12130),12130)
        with self.assertRaises(RuntimeError):d.headroom(24983,9000)

    def test_busy_lock(self):
        import detect as d,tempfile
        self.assertTrue(hasattr(d,'exclusive'),'no exclusive lock')
        with tempfile.TemporaryDirectory(dir='.') as loc:
            path=Path(loc)/'lock'
            with d.exclusive(path):
                with self.assertRaises(FileExistsError):
                    with d.exclusive(path):pass
            self.assertFalse(path.exists())
