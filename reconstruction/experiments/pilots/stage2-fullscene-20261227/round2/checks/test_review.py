import unittest,sys,os
from core import *
class Review(unittest.TestCase):
 def test_spectral_lock(self):
  from aqua import bind
  import aqua
  self.assertTrue(hasattr(aqua,'allowed'),'missing explicit permit list for chromatic decals')
  self.assertFalse(aqua.allowed({'state':'decision','answer':'unknown'}));self.assertFalse(aqua.allowed({'state':'pending_exact_model','answer':'shoal'}));self.assertFalse(aqua.allowed({'state':'decision','answer':'reflection'}));self.assertTrue(aqua.allowed({'state':'decision','answer':'shoal'}))
 def test_main_and_copy(self):
  path=Path(os.environ['SCENE']);m=load(path/'rt/manifest.json');a=load(path/'cold.json');self.assertTrue(a.get('copy_labels_verified'),'post-edit labels untested');self.assertEqual(set(a['switch_probe_ids']),set(a['counts']));self.assertEqual(a['first_open_log_errors'],[]);self.assertEqual(a['provenance_cache_mismatch'],[]);self.assertEqual(a['copy_digest'],a['first_digest']);self.assertTrue(a['active_terrain_unique']);self.assertEqual(a['crown_meshes'],len(load(path/'trees.json')['summary']['usage']))
  for e in load(path/'display.json')['extras']:
   self.assertEqual(m['entities'][e['id']]['meta']['evidence'],e['evidence']);self.assertIn('topology',m['entities'][e['id']]['meta'])
 def test_connected(self):
  import seal
  self.assertTrue(hasattr(seal,'components'),'no independent island test');f=np.array([[0,1,2],[1,3,2],[2,3,4],[4,3,5],[6,7,8]]);roles=np.array([1]*5);areas=np.array([2.,2.,2.,2.,.5]);m=np.array([1,1,2,2,1]);q=seal.components(f,roles,m,areas);self.assertEqual(q['components'],3);self.assertEqual(q['single_triangles'],1);self.assertAlmostEqual(q['single_area_m2'],.5)
if __name__=='__main__':unittest.main()
