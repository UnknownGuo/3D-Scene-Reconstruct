from core import *
import unittest
from pathlib import Path
from collections import Counter
X=Path(__file__).resolve().parents[1];s='a_full';D=X/'stem13'/s;Z=D/'physical.json'
class Check(unittest.TestCase):
 def test_proof(self):
  self.assertTrue(Z.exists(),'missing obstruction recheck');a=load(Z);b=load(X/'review11'/(s+'-physical.json'));self.assertEqual(a['maps'],b['maps']);self.assertEqual(a['display'],sha(D/'model.blend'));self.assertEqual(a['recheck'],sha(X/'checks/physical13.py'));self.assertEqual(a['inputs'],sha(D/'verdict.json'));self.assertEqual(len(a['maps']),73)
  for side in ('rt','welded/rt'):
   v=a['scope'][side];before=b['scope'][side];self.assertEqual(v['manifest'],sha(D/side/'manifest.json'));self.assertEqual(v['events'],before['events']);self.assertEqual(len(v['events']),365);self.assertEqual(v['contains']+v['disagreements']+v['empty_meshes'],[]);self.assertEqual(sorted(v['clashes']),sorted(before['clashes']));self.assertEqual(len(set(tuple(sorted(r))for r in v['clashes'])),11);self.assertEqual(len(v['stem_hits']),75);self.assertEqual(set(t[1] for t in v['stem_hits']),set(load(D/'verdict.json')['samples']));self.assertEqual(len(before['stem_hits']),12);print('STEMS',side,len(v['stem_hits']),len(v['clashes']),len(v['events']))
 def test_no_overlap(self):
  self.assertTrue(Z.exists());a=load(Z)
  for side,v in a['scope'].items():
   with self.subTest(side=side):self.assertEqual(v['clashes'],[])
if __name__=='__main__':unittest.main()
