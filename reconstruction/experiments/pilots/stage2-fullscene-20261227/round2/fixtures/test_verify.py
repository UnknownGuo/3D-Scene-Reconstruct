import unittest,importlib.util,json
from pathlib import Path

class Verification(unittest.TestCase):
    def test_checksum_policy(self):
        self.assertIsNotNone(importlib.util.find_spec('verify_fx'),'no reload check')
        from verify_fx import inspect, compare
        trial=Path('pilot2c');a=inspect(trial)
        self.assertEqual(len(a['sites']),7)
        self.assertEqual(a['frames'],sum(json.loads(p.read_bytes())['frames'] for p in [Path('pred/part00.ok'),Path('pred/part01.ok')]))
        self.assertEqual(a['counts']['objects'],sum(sum(k['kinds'].values()) for k in a['sites']))
        self.assertGreater(a['counts']['visual_faces'],a['counts']['rt_faces'])
        self.assertEqual(a['counts']['rt_open_edges'],0)
        self.assertEqual(a['counts']['visual_nonmanifold'],0)
        self.assertEqual(a['counts']['rt_nonmanifold'],0)
        self.assertEqual(a['counts']['visual_degenerate'],0)
        self.assertGreater(a['counts']['visual_open_edges'],0)
        self.assertGreater(a['counts']['feet'],0)
        self.assertTrue(compare(a,a))
        with self.assertRaises(ValueError):compare(a,dict(a,files={}))
