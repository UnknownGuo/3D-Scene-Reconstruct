from core import *
import unittest
class Geometry(unittest.TestCase):
 def test_absolute_zero(self):
  for s in sites:
   with self.subTest(site=s):
    self.assertEqual(load(Path('assembled_d5',s,'cold.json'))['max_unchanged_drift'],0,'world-coordinate readback vs RT')
 def test_edit_roundtrip(self):
  for s in sites:
   with self.subTest(site=s):
    d=Path('assembled_d5',s);a=load(d/'cold.json');self.assertTrue(a['motion_roundtrip']and a['copy_labels_verified']and not a['provenance_cache_mismatch']);self.assertEqual(a['first_digest'],a['copy_digest']);self.assertEqual(a['log_sha'],sha(d/'blender-open.log'));self.assertEqual(a['sha'],sha(d/'model.blend'))
if __name__=='__main__':unittest.main()
