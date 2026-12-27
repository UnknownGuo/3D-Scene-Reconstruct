from core import *
import unittest, os
class ColdPair(unittest.TestCase):
 def test_frozen(self):
  total=0
  for s in sites:
   with self.subTest(site=s):
    p=Path('assembled_d5',s,'eaves/plan.json');plan=load(p);g=Path('bridge_5b',s);c=load(g/'binding.json');self.assertEqual(sha(p),c['seed_plan']);cases={r['name']:r for r in plan['edges'] if 'probe'in r};self.assertEqual(plan['samples'],262144);self.assertEqual(c['seeds'],[42,73]);total+=len(cases)
    def test(a):
     self.assertEqual(a['plan'],sha(p));self.assertEqual(a['site'],s);self.assertEqual(a['probe'],row['probe']);self.assertEqual(a['binding'],sha(g/'binding.json'));self.assertEqual(a['script'],sha('review/repeat6.py'));self.assertEqual(a['threads'],1);self.assertEqual(a['n'],plan['samples']);self.assertEqual(a['seeds'],[42,73]);self.assertEqual(set(a['points']),{'parent42','parent73','on42','on73'});
     for k,y in a['points'].items():
      self.assertEqual(y['seed'],int(k[-2:]));self.assertEqual(y['samples'],a['n']);self.assertEqual(y['free_edges'],k.startswith('on'))
      if not y['pass_physics']:continue
      z=y['best'];self.assertTrue(np.isfinite(z['gain_db']));self.assertLess(z['length_error_m'],.02);self.assertLess(np.linalg.norm(np.subtract(z['point'],row['probe']['target'])),.02);self.assertIn(z['primitive'],[row['probe']['primitive'],row['probe']['wall_primitive']]);self.assertEqual(z['id'],row['object'])
    for k in ['a','b']:
     src=Path('serial6',k,s);self.assertTrue((src/'cold.json').is_file(),'missing reloaded control');self.assertEqual({x.stem for x in src.glob('B*.json')},set(cases))
    for key,row in cases.items():
     a,b=(load(Path('serial6',k,s,key+'.json')) for k in ['a','b']);test(a);test(b);self.assertEqual(a,b,'diverged '+key)
     for z in ['42','73']:self.assertFalse(a['points']['parent'+z]['pass_physics']and not a['points']['on'+z]['pass_physics'],'missing reference '+key)
  self.assertEqual(total,939)
if __name__=='__main__':unittest.main()
