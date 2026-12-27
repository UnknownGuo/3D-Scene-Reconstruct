from core import *
from pathlib import Path
import unittest
X=Path(__file__).resolve().parents[1];Z=X/'review11'
class Direct(unittest.TestCase):
 def test_matched(self):
  for k in ['car','natural','shore','riser','shoal']:
   with self.subTest(k=k):
    f=Z/(k+'_direct.json');self.assertTrue(f.exists(),'missing R3 and slope comparison');p=load(f);lhs=load(X/'private/joint_view/line'/(k+'.json'));rhs=load(X/'private/slope10/line'/(k+'.json'));self.assertEqual(p['old'],lhs['new']);self.assertEqual(p['new'],rhs['new']);self.assertEqual(p['pose'],lhs['pose']);self.assertEqual(p['pose'],rhs['pose']);self.assertEqual(p['self_q90_before'],lhs['self_q90_after']);self.assertEqual(p['self_q90_after'],rhs['self_q90_after']);self.assertEqual(p['seams_old'],lhs['seams_after']);self.assertEqual(p['seams_after'],rhs['seams_after']);self.assertEqual(p['calc'],sha(X/'checks/direct11.py'));self.assertTrue(len(p['pairs'])>0);self.assertEqual(p['old_map'],lhs['new_map']);self.assertEqual(p['new_map'],rhs['new_map'])
if __name__=='__main__':unittest.main()
