from core import *
import unittest
class Reopen(unittest.TestCase):
 def test_seal(self):
  scene=Path(os.environ['SCENE']);path=scene/'proof.json';self.assertTrue(path.exists(),'no content-bound receipt');p=load(path);self.assertEqual(p['scene'],scene.name);self.assertEqual(p['scope'],'scene');self.assertEqual(p['missing'],[]);self.assertEqual(p['new_positive_5mm'],0);self.assertLess(p['geo_max_m'],.001);self.assertEqual(p['roof_mixed'],0);self.assertEqual(p['major_shape_errors'],[]);self.assertEqual(p['split_errors'],[]);self.assertEqual(p['objects'],load(scene/'cold.json')['entities']);self.assertEqual(p['sha']['blend'],sha(scene/'model.blend'));self.assertEqual(p['sha']['radio'],sha(scene/'rt/manifest.json'));self.assertEqual(p['building_count'],len(p['buildings']));self.assertEqual(p['open'],0);self.assertEqual(p['nonmanifold'],0);self.assertEqual(p['self_intersecting'],0)
if __name__=='__main__':unittest.main()
