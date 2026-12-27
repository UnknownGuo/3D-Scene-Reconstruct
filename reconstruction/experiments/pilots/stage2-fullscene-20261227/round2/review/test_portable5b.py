"""The additional RT carrier must never overwrite the split XML receipts."""
from core import *
import unittest
class Kit(unittest.TestCase):
 def test_binding(self):
  for s in os.environ.get('CHECK', ' '.join(sites)).split():
   with self.subTest(site=s):
    d=Path('bridge_5b')/s;f=d/'binding.json';self.assertTrue(f.is_file(),'missing portable ITU loader');a=load(f);v=Path('assembled_d5',s);bound=load(Path('review/ct5',s,'bound.json'));self.assertEqual(a['tables'],bound['materials']);self.assertEqual(a['split'],sha(v/'rt/manifest.json'));self.assertEqual(a['parent'],sha(v/'welded/rt/manifest.json'));self.assertEqual(a['blend'],sha(v/'model.blend'));self.assertEqual(a['seed_plan'],sha(v/'eaves/plan.json'));self.assertEqual(sha(d/'rt/scene.xml'),sha(v/'welded/rt/scene.xml'));self.assertEqual(a['loader'],sha(d/'load_itu.py'));self.assertEqual(a['loader'],sha('review/portable_itu.py'));self.assertEqual(set(a['tables']),set(load(v/'rt/manifest.json')['split_entities']));self.assertEqual(a['hz'],3500000000)
    c=load(d/'cold.json');self.assertEqual(c['binding'],sha(f));self.assertEqual(c['cold_ids'],len(load(v/'welded/rt/manifest.json')['objects']));self.assertTrue(c['negative']);self.assertEqual(c['code'],sha('review/validate_itu_b.py'));self.assertEqual(c['version'],'2.2.0')
 def test_points(self):
  for s in os.environ.get('CHECK', ' '.join(sites)).split():
   with self.subTest(site=s):
    p=Path('assembled_d5',s);plan=load(p/'eaves/plan.json');d=Path('bridge_5b')/s;f=d/'binding.json';cases={r['name']:r for r in plan['edges'] if 'probe'in r};self.assertTrue(f.is_file(),'no binding');h=sha(f);self.assertEqual({k.stem for k in (d/'reports').glob('B*.json')},set(cases));
    for key,row in cases.items():
     a=load(d/'reports'/(key+'.json'));self.assertEqual(a['binding'],h);self.assertEqual(a['query'],row['probe']);self.assertEqual(a['code'],sha('review/validate_itu_b.py'));self.assertEqual(a['samples'],plan['samples']);self.assertEqual(a['seeds'],[plan['seed'],73]);prior=load(Path('review/ct5',s,key+'.json'))['trials']['joined_on'];self.assertEqual(prior['pass_physics'],a['repeat']['pass_physics']);
     if prior['pass_physics']:self.assertAlmostEqual(prior['best']['gain_db'],a['repeat']['best']['gain_db'],places=4)
     early=load(Path('bridge_5',s,'reports',key+'.json'))
     for tag in ('repeat','other','other_parent'):
      self.assertEqual(early[tag]['pass_physics'],a[tag]['pass_physics']);self.assertEqual(early[tag]['paths'],a[tag]['paths'])
      if early[tag]['pass_physics']:self.assertAlmostEqual(early[tag]['best']['gain_db'],a[tag]['best']['gain_db'],places=4)
      z=a[tag];self.assertEqual(z['seed'],plan['seed'] if tag=='repeat' else 73);self.assertEqual(z['samples'],plan['samples']);self.assertEqual(z['free_edges'],tag!='other_parent');
      if z['pass_physics']:
       y=z['best'];self.assertTrue(np.isfinite(y['gain_db']));self.assertLess(y['length_error_m'],.02);self.assertLess(np.linalg.norm(np.subtract(y['point'],row['probe']['target'])),.02);self.assertIn(y['primitive'],[row['probe']['primitive'],row['probe']['wall_primitive']]);self.assertEqual(y['id'],row['object'])
    self.assertEqual(sum(load(d/'reports'/(key+'.json'))['other_parent']['pass_physics']and not load(d/'reports'/(key+'.json'))['other']['pass_physics'] for key in cases),0,'loss on second seed')
if __name__=='__main__':unittest.main()
