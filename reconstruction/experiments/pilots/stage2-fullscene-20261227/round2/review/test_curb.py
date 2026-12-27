from core import *
import unittest
class Glass(unittest.TestCase):
 def test_projection(self):
  roof=[a for a in load('arch/welded_skylights.json') if len(a['views']) and {v['role'] for v in a['views']}=={'modeling'} and load(Path('arch/out',a['site'],'buildings',a['id']+'.json'))['prior']['category']=='roof_metal'];self.assertGreaterEqual(len(roof),2)
  for t in roof:
   d=Path(os.environ['BOX'])/t['site']/(t['id']+'.json');self.assertTrue(d.exists(),'missing rectified boundary');f=load(d);self.assertEqual(set(f['frames']),{i['camera'] for i in t['views']});self.assertFalse(f['intersect']);self.assertTrue(f['seated']);self.assertLess(f['corners'],f['original']);self.assertGreaterEqual(f['min_votes'],2);self.assertGreater(f['covered'],0);self.assertGreater(f['agreement'],f['prior_agreement'])
if __name__=='__main__':unittest.main()
