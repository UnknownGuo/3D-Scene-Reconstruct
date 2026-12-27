from core import *
from pathlib import Path
import sys,unittest
from collections import Counter
X=Path(__file__).resolve().parents[1];D=X/'archlab/evidence';q=load(D/'votes.json')
class Additional(unittest.TestCase):
 def test_adhoc(self):
  results={k:Counter()for k in ['42','73']};cases=[]
  for s in sorted({t['site']for t in q.values()if t['use']}):
   d=D/s;plan=d/'eaves/plan.json';self.assertTrue(plan.exists(),'no third-party material eave plan');m=load(plan);self.assertEqual(m['radio'],sha(d/'rt/manifest.json'));self.assertEqual(m['welded'],sha(d/'welded/rt/manifest.json'));prior=load(X/'matched9'/s/'eaves/plan.json');ids={v['name']for v in prior['edges'] if 'probe'in v};new={v['name']for v in m['edges'] if 'probe'in v};self.assertTrue(ids<=new);self.assertTrue(len(new)>len(ids));
   for v in m['edges']:
    if not 'probe'in v or v['name']in ids:continue
    record=d/'sweep'/(v['name']+'.json');self.assertTrue(record.is_file(),'untested roof edge');a=load(record);self.assertEqual(a['plan'],sha(plan));self.assertEqual(a['probe'],v['probe']);self.assertEqual(a['samples'],262144);self.assertTrue(q[s+'/'+v['object']]['use']);self.assertEqual(a['code'],sha(X/'archlab/sweep9.py'));cases.append([v['object'],v['name'],sha(record)])
    for k,c in results.items():
     t=a['trials'][k];w,z=t['welded']['pass_physics'],t['split']['pass_physics'];c.update(n=1,welded=int(w),split=int(z),lost=int(w and not z),gain=int(z and not w))
  save(D/'additional.json',dict(results=results,cases=cases));print('ROOF SWEEP',results,flush=True)
  for k,c in results.items():
   with self.subTest(seed=k):self.assertEqual(c['lost'],0)
if __name__=='__main__':unittest.main()
