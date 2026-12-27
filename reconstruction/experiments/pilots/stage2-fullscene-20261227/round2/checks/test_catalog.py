from core import *
import unittest
from curate import cgal
class Library(unittest.TestCase):
 def test_safe(self):
  for k in ('lamp','pole','low_bench','fence','post'):
   p=Path(os.environ['CAT'])/(k+'.npz');self.assertTrue(p.exists(),'no clean variant '+k);a=np.load(p);q=load(p.with_suffix('.json'));self.assertTrue(q.get('parent_sha'));self.assertEqual(q['sha256'],sha(p));self.assertEqual(q['license'],'CC0-1.0');z=cgal(a['v'].astype('f4'),a['f']);self.assertTrue(z['valid'] and z['closed'] and not z['intersect'],k);self.assertLess(np.max(abs(a['v'].min(0)+[q['dimensions'][0]/2,q['dimensions'][1]/2,0.])),.0005)
if __name__=='__main__':unittest.main()
