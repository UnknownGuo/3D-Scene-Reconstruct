from core import *
from pathlib import Path
import sys,unittest
X=Path(__file__).resolve().parents[1];D=X/'private'/sys.argv[1]
class Detail(unittest.TestCase):
 def test_focus(self):
  self.assertTrue((D/'registry.json').exists(),'no joined near-view evidence');rows=load(D/'registry.json');self.assertEqual(len(rows),len(load(D.parent/'focus8.json')));self.assertEqual({r['family']for r in rows},{'water','tree','lamp','glass','finish'})
  for r in rows:
   k=r['key'];self.assertGreater(r['photo_ncc'],.50);self.assertEqual(sha(D/'photo'/(k+'.png')),r['photo_sha']);self.assertEqual(r['role'],'modeling');self.assertEqual(r['issue'],sha(X/'joined8'/r['site']/'verified.json'))
   for name,folder in [('before',Path('assembled_d5')),('after',X/'joined8')]:
    p=D/name/(k+'.json');self.assertTrue(p.exists(),k);q=load(p);self.assertEqual(q['model_sha'],sha(folder/r['site']/'model.blend'));self.assertEqual(q['pose_hash'],r['pose_hash']);self.assertEqual(q['sha256'],sha(p.with_suffix('.png')));self.assertLess(q['max_KRT_px'],.05);self.assertEqual(q['registry_sha'],sha(D/'registry.json'));self.assertEqual(q['samples'],64)
  print('CHECKED',len(rows))
if __name__=='__main__':unittest.main(argv=['focus'])
