from core import *
from pathlib import Path
import unittest,collections
X=Path(__file__).resolve().parents[1];R=X/'review11'
class Test(unittest.TestCase):
 def test_compared(self):
  n=files=objects=paired=0;checked=[]
  for s in sites:
   with self.subTest(s=s):
    f=R/(s+'-replay.json');self.assertTrue(f.exists(),'missing decoded replay');a=load(f);self.assertEqual(a['source'],sha(X/'checks/replay11.py'));self.assertEqual(len(a['links']),3);self.assertEqual(len(a['layers']),3);self.assertTrue(a['tamper']>=12);self.assertFalse(a['routing_changes']);self.assertEqual(a['max_turn'],0);self.assertEqual(a['max_offset'],0);self.assertEqual(a['checked_layers'],3);objects+=a['objects'];paired+=a['paired'];n+=a['n'];files+=a['files']
    for k,v in a['links'].items():
     d=X/k/s;self.assertEqual(v['geometry'],sha(d/'geometry.json'));self.assertEqual(v['blend'],sha(d/'model.blend'));self.assertEqual(v['witness'],sha(X/'attested/three11'/s/(k+'.json')))
     for scope in ('rt','welded/rt'):
      m=d/scope/'manifest.json';self.assertEqual(v[scope]['manifest'],sha(m));self.assertEqual(v[scope]['bundle'],load(m)['bundle']);checked.append(sha(m))
  self.assertEqual(len(checked),42);self.assertEqual((files,objects,n,paired),(17061,8378,251,152));print('REPLAY',len(checked),files,objects,n,paired)
if __name__=='__main__':unittest.main()
