from core import *
import unittest
class Replay(unittest.TestCase):
 def test_dense(self):
  folder=Path(os.environ['DENSE']);self.assertTrue((folder/'dense-comparison.json').exists(),'no fused-cloud comparison');q=load(folder/'dense-comparison.json');self.assertTrue(q['input_match']);self.assertFalse(q['lost'] or q['added']);self.assertEqual(q['modeling'],q['verified_maps']);self.assertEqual(q['modeling'],q['registered']);self.assertGreater(q['new_points'],0);self.assertEqual(q['pose_delta_m']['n'],q['registered']);self.assertEqual(q['nn_new_to_old_m']['n'],q['new_points']);self.assertEqual(q['nn_old_to_new_m']['n'],q['old_points'])
if __name__=='__main__':unittest.main()
