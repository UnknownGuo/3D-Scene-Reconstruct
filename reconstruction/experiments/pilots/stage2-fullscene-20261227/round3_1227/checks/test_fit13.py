from core import *
import numpy as np,unittest,sys
from pathlib import Path
X=Path(__file__).resolve().parents[1];R=X/'stemstudy12';Y=X/'native11';p=R/'fit13.json'
class Fit(unittest.TestCase):
 def test_tops(self):
  self.assertTrue(p.exists(),'missing constrained trunk fit');q=load(p);self.assertEqual(q['script'],sha(X/'checks/fit13.py'));self.assertEqual(q['baseline'],sha(R/'direct.json'));self.assertEqual(q['display'],sha(R/'display'/('a_full.npz')));self.assertEqual(len(q['rows']),75);self.assertEqual(q['pairs_before'],12);self.assertEqual(q['display_before'],65);old=load(R/'direct.json')['rows'];self.assertEqual(set(q['rows']),set(old))
  for k,t in q['rows'].items():
   with self.subTest(stem=k):
    self.assertEqual(t['parent'],old[k]['parent']);self.assertTrue(t['contact']);self.assertLess(t['bottom'],.00001);self.assertTrue(t['watertight']);self.assertTrue(0<=t['extend']<.3);self.assertLessEqual(t['xy'],.15);self.assertEqual(t['extend']==0,old[k]['display']);self.assertEqual(t['blocked'],[]);self.assertEqual(t['rays'],[])
if __name__=='__main__':unittest.main()
