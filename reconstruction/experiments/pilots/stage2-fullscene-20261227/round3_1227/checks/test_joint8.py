from core import *
import unittest
from pathlib import Path
import sys,hashlib
X=Path(__file__).resolve().parents[1];D=X/'private'/sys.argv[1];keys=sys.argv[2:]
class Photo(unittest.TestCase):
 def test_pairs(self):
  q=D/'aligned.json';self.assertTrue(q.is_file(),'no photo comparison');r=load(q);self.assertEqual(set(keys),set(r));self.assertEqual(len(r),25);self.assertEqual(set(t['site']for t in r.values()),set(sites))
  for k,v in r.items():
   self.assertEqual(sha(D/'photo'/(k+'.png')),v['raw']);self.assertEqual(v['after']['model'],sha(X/'joined8'/v['site']/'model.blend'));self.assertEqual(v['before']['model'],sha(Path('assembled_d5',v['site'],'model.blend')))
   for label in ['before','after']:
    t=v[label];self.assertEqual(sha(D/'line'/(k+'_'+label+'.npz')),t['first']);self.assertEqual(sum(r['n']for r in t['classes'].values()),t['samples']);self.assertLessEqual(t['dry'],1280*800)
   self.assertTrue(0<=v['common_dry']<=min(v['before']['dry'],v['after']['dry']))
if __name__=='__main__':unittest.main(argv=sys.argv[:1])
