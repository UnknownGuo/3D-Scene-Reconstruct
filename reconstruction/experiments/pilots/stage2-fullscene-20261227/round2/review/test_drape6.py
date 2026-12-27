from core import *
import unittest
from pathlib import Path
class Surface(unittest.TestCase):
 def test_dry(self):
  for s in os.getenv('PILOT','reservoir b_block').split():
   with self.subTest(site=s):
    src=Path('ground_d/out')/s;p=Path(os.getenv('DRY6','dry6'))/s;self.assertTrue((p/'Terrain.npz').exists(),'need cut geometry, not normals');self.assertTrue((p/'stats.json').exists(),'no geometric certificate');a=load(p/'stats.json');self.assertEqual(a['source'],sha(src/'Terrain.npz'));self.assertEqual(a['mesh'],sha(p/'Terrain.npz'));self.assertEqual(a['method'],sha('review/drape6.py'));self.assertGreater(a['cut'],0);self.assertLess(a['new_kink_energy'],a['old_kink_energy']);self.assertLess(a['new_sharp'],a['old_sharp']);self.assertEqual(a['boundary_change'],0);self.assertEqual(a['bad_top'],0);self.assertEqual(a['locked_split'],0);self.assertEqual(a['water_step_split'],0);self.assertLess(a['max_plane_m'],.0001);self.assertEqual(a['uncovered'],0);self.assertEqual(a['wrong_class'],0);self.assertEqual(a['changed_centres'],0);self.assertGreater(a['new_faces'],a['old_faces']);self.assertLess(a['new_faces'],load(Path('ground_d/audit_final',s+'.json'))['faces']['round1']);self.assertEqual(a['overfull'],0);self.assertGreater(a['changed_area'],0);self.assertLess(a['overlap_m2'],.00005)
    x=np.load(src/'Terrain.npz');y=np.load(p/'Terrain.npz');r=y['parent'];m=x['mat'][r]!=y['mat'];self.assertTrue(m.any());self.assertTrue((y['evidence'][m]==1).all());self.assertEqual(len(y['v']),int(y['f'].max())+1);self.assertTrue(np.array_equal(y['v'][:len(x['v'])],x['v']));self.assertEqual(len(np.unique(r)),len(x['f']));self.assertTrue(np.array_equal(x['mat'][r][~m],y['mat'][~m]));self.assertFalse((x['mat'][r][m]==6).any());self.assertFalse((y['mat'][m]==6).any());self.assertEqual(np.count_nonzero(m),a['changed_faces'])
    if p.name in ['reservoir','b_block']:
     for key in (['shore','riser'] if s=='reservoir' else ['car']):
      w=a['views'][key];self.assertGreater(w['treated'],0);self.assertLess(w['energy_after'],w['energy_before'])
if __name__=='__main__':unittest.main()
