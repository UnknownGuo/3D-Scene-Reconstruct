from core import *
import unittest,sys,json,hashlib
from pathlib import Path
X=Path(__file__).resolve().parents[1]; A=X/'review10'; B=X/'matched9'
class Checks(unittest.TestCase):
 def test_aim(self):
  t=A/'route.json';self.assertTrue(t.exists(),'missing gate perturbation');q=load(t);self.assertEqual(q['legs'],251);self.assertEqual(q['different'],[]);self.assertEqual(q['new_conflicts'],[]);self.assertEqual(q['reversed'],'multi_view_conflict');self.assertEqual(q['code'],sha(X/'join/roads10.py'))
 def test_transfer(self):
  entries=[]
  for s in sites:
   f=A/(s+'.json');self.assertTrue(f.exists(),'no independent end-point check '+s);d=B/s;a=load(f);self.assertEqual(a['delta'],sha(d/'delta.json'));self.assertEqual(a['display'],sha(d/'model.blend'));self.assertEqual(a['recheck'],sha(X/'checks/independent10.py'));r=load(d/'delta.json')['lamp']['records'];target={t['id']:t for t in r if t['changed']};self.assertEqual(set(a['maps']),set(target));
   for k,v in a['maps'].items():
    self.assertGreater(len(v['map']),15);self.assertTrue(all(len(z)==len(v['map']) for z in v['map']));self.assertEqual(v['map_hash'],sha(Path('ground_d/out',s,'review.npz')));self.assertEqual(v['test'],[x['clear']for x in target[k]['rays']]);self.assertLess(v['origin_error'],.0001);self.assertLess(v['zerror'],.0005)
   for name in ('rt','welded/rt'):
    t=a['scope'][name];side=d/name;self.assertEqual(t['manifest'],sha(side/'manifest.json'));self.assertEqual(t['before'],sha(X/'joined8'/s/name/'manifest.json'));self.assertEqual(t['linked_patch'],sha(X/'joined8'/s/'patches'/('uniform.json'if '/'in name else 'plan.json')));self.assertEqual(t['hits'],len(target)*5);self.assertEqual(t['disagreements'],[]);self.assertEqual(t['clashes'],[]);self.assertEqual(t['contains'],[]);self.assertEqual(t['empty'],0);self.assertTrue(t['control']);self.assertEqual(len(t['rays']),len(target));entries.extend(list(t['rays'].values()))
  self.assertEqual(len(entries),212);self.assertEqual(sum(sum(k)for k in entries),1048);print('DUAL',len(entries),sum(sum(k)for k in entries))
 def test_triage(self):
  f=A/'paired_readings.json';self.assertTrue(f.exists(),'no joint photo identity');d=load(f);self.assertEqual(len(d['rows']),7);self.assertEqual(len(set(z['key']for z in d['rows'])),7);self.assertTrue(d['second_swap_rejected']);self.assertTrue(d['first_swap_rejected']);self.assertEqual(d['input'],sha(X/'archlab/evidence/votes.json'));self.assertEqual(d['used'],3)
if __name__=='__main__':unittest.main()
