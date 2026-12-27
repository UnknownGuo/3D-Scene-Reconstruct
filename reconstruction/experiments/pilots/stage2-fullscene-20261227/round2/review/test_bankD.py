from core import *
import unittest
class Denoise(unittest.TestCase):
 def test_semantic(self):
  for s in sites:
   p=Path('ground_d/evidence')/(s+'.npz');self.assertTrue(p.exists(),str(p));a=np.load(p);u=a['relabel'];self.assertTrue(np.all(a['blue'][u]>=3));self.assertTrue(np.all(a['separation'][u]>.13));self.assertFalse((u&a['locked']).any());self.assertTrue(np.all(a['blue'][u]>=a['valid'][u]*.7))
  self.assertGreater(int(np.load('ground_d/evidence/reservoir.npz')['relabel'].sum()),0,'no verifiable banks')
 def test_mesh(self):
  for s in os.getenv('AUDIT','reservoir b_block').split():
   with self.subTest(site=s):
    b=Path('ground_b/candidate')/s;c=Path(os.environ.get('DRY','ground_b/candidate'))/s;m=load(b/'audit.json');z=load(c/'audit.json');self.assertLess(z['materials']['corners_ge75_after'],m['materials']['corners_ge75_after'],'inner dry saw unchanged');self.assertLess(z['green']['turn_after_rad'],m['green']['turn_after_rad']);self.assertEqual(z['terrain_qa'],'pass');self.assertLessEqual(z['shoreline']['corners_ge75_after'],m['shoreline']['corners_ge75_after']);self.assertEqual(z['risers']['lost'],0);self.assertEqual(z['risers']['height_changes'],0);self.assertLessEqual(z['specks']['after'],m['specks']['after']);self.assertTrue(z['contact_gate']['no_new_early']);u,v=np.load(b/'review.npz'),np.load(c/'review.npz');self.assertTrue(np.array_equal(v['after']==6,u['after']==6));self.assertTrue(np.array_equal(v['after'][u['locked']],u['after'][u['locked']]))
if __name__=='__main__':unittest.main()
