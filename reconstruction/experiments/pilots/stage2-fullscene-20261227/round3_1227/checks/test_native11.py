from core import *
from pathlib import Path
import sys,unittest
X=Path(__file__).resolve().parents[1];f=sys.argv[1];sys.argv=sys.argv[:1]
class Wiring(unittest.TestCase):
 def test_link(self):
  n=0
  for s in sites:
   p=X/f/s;q=X/'matched9'/s
   with self.subTest(s=s):
    self.assertTrue((p/'verified.json').exists(),'not assembled');z=load(p/'delta.json');v=load(p/'verified.json');self.assertEqual(v['model'],sha(p/'model.blend'));self.assertEqual(v['changes'],sha(p/'delta.json'));self.assertEqual(z['n'],load(q/'delta.json')['n']);self.assertIn('join/roads10.py',z['scripts']);self.assertEqual(z['scripts']['join/assemble11.py'],sha(X/'join/assemble11.py'));self.assertEqual(z['scripts']['join/roads10.py'],sha(X/'join/roads10.py'));n+=len(z['lamp']['records'])
  self.assertEqual(n,251)
 def test_control(self):
  n=0
  for s in sites:
   d=X/f/s;key=d/'rt/manifest.json'
   for kind in ('rt','welded/rt'):
    with self.subTest(s=s,kind=kind):
     p=d/kind/'manifest.json';self.assertTrue(p.is_file(),'no native manifest');a=load(p);b=a['bundle'];base=X/'joined8'/s;self.assertEqual(b['patch'],sha(base/'patches'/('uniform.json' if '/'in kind else 'plan.json')));self.assertIn('welded reference' if '/'in kind else 'native split',a['acceptance']);self.assertEqual(b['display'],sha(d/'model.blend'));self.assertEqual(b['delta'],sha(d/'delta.json'));self.assertEqual(b['producer'],sha(X/'join/pack11.py'));self.assertEqual(sha(p),load(p.parent.parent/'load_options.json')['manifest_sha256']);self.assertEqual(sha(p),load(p.parent.parent/'rt_check.json')['file_sha256']['manifest.json']);self.assertEqual(a['objects'],load(X/'matched9'/s/kind/'manifest.json')['objects']);n+=1
  self.assertEqual(n,14)
if __name__=='__main__':unittest.main()
