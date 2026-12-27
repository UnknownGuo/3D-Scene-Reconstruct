from core import *
from collections import Counter
import unittest
class SameSwitch(unittest.TestCase):
 def test_identical_exposures(self):
  n=0
  for s in sites:
   with self.subTest(site=s):
    src=Path('assembled_d5',s);target=Path('control7',s);p=src/'eaves/plan.json';plan=load(p);rows={a['name']:a for a in plan['edges'] if 'probe'in a};self.assertTrue((target/'cold.json').is_file(),'no same-flag test');cold=load(target/'cold.json');self.assertEqual(cold['plan'],sha(p));self.assertEqual(cold['producer'],sha('review/control7.py'));self.assertEqual(cold['script'],sha(P/'src/rtlinks.py'));self.assertEqual(cold['bridge'],sha(Path('bridge_5b',s,'binding.json')));self.assertEqual(cold['threads'],1);self.assertEqual(cold['native'],sha(src/'rt/scene.xml'));self.assertEqual(cold['map'],sha(src/'rt/topology/split_membership.npz'));self.assertEqual(cold['reference'],sha(src/'welded/rt/scene.xml'));self.assertEqual(cold['freq'],[3500000000,3500000000]);self.assertEqual(cold['n'],262144);self.assertEqual(cold['seeds'],[42,73]);self.assertEqual(set(x.stem for x in target.glob('B*.json')),set(rows));n+=len(rows)
    for k,row in rows.items():
     f=target/(k+'.json');packet=load(f);self.assertEqual(packet['binding'],sha(target/'cold.json'));self.assertEqual(packet['probe'],row['probe']);self.assertEqual(packet['serial'],sha(Path('serial6/a',s,f.name)));self.assertEqual(packet['serial'],sha(Path('serial6/b',s,f.name)));self.assertEqual(set(packet['trials']),{'42','73'});
     for seed,tests in packet['trials'].items():
      self.assertEqual(set(tests),{'parent','split','joined'});self.assertEqual(tests['joined'],load(Path('serial6/a',s,f.name))['points']['on'+seed]);
      for name,t in tests.items():
       self.assertTrue(t['free_edges']);self.assertEqual(t['seed'],int(seed));self.assertEqual(t['samples'],262144)
       if t['pass_physics']:
        z=t['best'];self.assertEqual(z['type_code'],8);self.assertTrue(np.isfinite(z['gain_db']) and np.isfinite(z['delay_ns']));self.assertLess(z['length_error_m'],.02);self.assertLess(np.linalg.norm(np.subtract(z['point'],row['probe']['target'])),.02)
        if name!='split':self.assertEqual(z['id'],row['object']);self.assertIn(z['primitive'],[row['probe']['primitive'],row['probe']['wall_primitive']])
        if name=='split':self.assertIn(z['parent_primitive'],[row['probe']['primitive'],row['probe']['wall_primitive']])
  self.assertEqual(n,939)
 def test_paths_preserved(self):
  for s in sites:
   for mode in ['split','joined']:
    with self.subTest(site=s,mode=mode):
     d=Path('control7',s);self.assertTrue((d/'cold.json').exists());hits=[]
     for p in sorted(d.glob('B*.json')):
      for k,t in load(p)['trials'].items():
       if t['parent']['pass_physics'] and not t[mode]['pass_physics']:hits.append((p.stem,k))
     self.assertEqual(len(hits),0,'lost reference: '+str(hits[:5]))
if __name__=='__main__':unittest.main()
