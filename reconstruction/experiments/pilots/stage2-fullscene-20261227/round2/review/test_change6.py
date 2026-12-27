from core import *
import unittest
class Curve(unittest.TestCase):
 def test_contact_decomp(self):
  p=Path('audit/change6.json');self.assertTrue(p.is_file(),'no matched dual ray diagnosis');z=load(p);self.assertEqual(set(z['cases']),set(sites));self.assertEqual(z['code'],sha('review/change6.py'))
  for s,a in z['cases'].items():
   with self.subTest(site=s):
    v=load(Path('ground_d/audit_final',s+'.json'));m=v['background'];y=v['background_diff']['round1'];self.assertEqual(m['round1']['rays'],m['round2']['rays']);self.assertEqual(a['fresh'],y['new_early']);self.assertEqual(a['oldonly'],y['lost_early']);self.assertEqual(a['fresh']-a['oldonly'],m['round2']['early']-m['round1']['early']);self.assertEqual(a['common']+a['lost'],m['round1']['dual_view']);self.assertEqual(a['common']+a['new']+a['downgrade']+a['regroup'],m['round2']['dual_view']);self.assertEqual(a['newHigh'],len(y['fresh_above2_ids']));self.assertEqual(a['new']+a['downgrade']+a['regroup']-a['lost'],m['round2']['dual_view']-m['round1']['dual_view']);self.assertEqual(a['digest'],sha(Path('ground_d/out',s,'rays/hits.npz')))
 def test_render(self):
  for k in ['shore','riser','car']:
   with self.subTest(key=k):
    path=Path('private/clean5/cut6')/(k+'.json');self.assertTrue(path.exists(),'unrendered cut');a=load(path);b=load(path.parents[1]/'after'/path.name);s=b['site'];self.assertEqual(a['terrain'],sha(Path('dry6b',s,'Terrain.npz')));self.assertEqual(a['sha256'],sha(path.with_suffix('.png')));self.assertEqual(a['script'],sha('review/optix6.py'));self.assertNotEqual(a['sha256'],b['sha256']);self.assertLess(a['max_KRT_px'],.05);self.assertTrue(a['experimental']);self.assertFalse(a['denoise']);self.assertEqual(a['samples'],64)
    for j in ['pose_hash','registry_sha','model_sha','K','matrix_world','seed','site','exposure','backend','rt_sha']:self.assertEqual(a[j],b[j],j)
if __name__=='__main__':unittest.main()
