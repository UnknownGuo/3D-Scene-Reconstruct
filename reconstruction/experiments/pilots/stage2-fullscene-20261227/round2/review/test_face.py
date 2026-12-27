from core import *
import unittest
class Witness(unittest.TestCase):
 def test_continuous(self):
  d=Path('assembled_g2/industrial');p=Path(os.environ['RF_FACE']);self.assertTrue(p.is_file(),'missing per-face proof for unbroken topology');a=load(p);self.assertEqual(a['rt'],sha(d/'rt/manifest.json'));self.assertEqual(a['weld'],sha(d/'welded/rt/manifest.json'));self.assertEqual(set(load(d/'rt/manifest.json')['split_entities']),set(a['materials']));s=load(d/'rf.json')['specular'];n=sum(t['split']['pass_physics'] for row in s for t in row['trials']);self.assertTrue(n);self.assertEqual(len(a['specular']),n)
  for r in a['specular']:
   self.assertTrue(r['current']['pass_physics']);self.assertAlmostEqual(r['delta_gain_db'],0,delta=.001)
  self.assertTrue(a['edge']);self.assertTrue(all(t['current']['pass_physics'] for t in a['edge']))
if __name__=='__main__':unittest.main()
