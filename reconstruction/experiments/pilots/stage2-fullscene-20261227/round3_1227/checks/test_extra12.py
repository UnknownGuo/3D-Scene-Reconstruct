from core import *
from pathlib import Path
import sys,unittest
from collections import Counter
X=Path(__file__).resolve().parents[1];D=X/'native11';c={str(seed):Counter()for seed in (42,73)};rows=[]
class Extra(unittest.TestCase):
 def test_probes(self):
  oldset=set();newset=set()
  for s in sites:
   d=D/s;q=load(X/'eaves12'/s/'plan.json');p=load(Path('assembled_d5',s,'eaves/plan.json'));old={v['name']:v for v in p['edges'] if 'probe'in v};oldset.update((s,k)for k in old)
   for v in q['edges']:
    if not 'probe'in v:continue
    newset.add((s,v['name']))
    if v['name']in old:continue
    path=X/'extra_native11'/s/(v['name']+'.json');self.assertTrue(path.exists(),'new untested edge: '+v['name']);row=load(path);self.assertEqual(row['plan'],sha(X/'eaves12'/s/'plan.json'));self.assertEqual(row['probe'],v['probe']);self.assertEqual(row['code'],sha(X/'checks/extra_native11.py'));self.assertEqual(row['samples'],262144);rows.append(row)
    for k in c:
     w=row['trials'][k];a,b=[w[t]['pass_physics']for t in ('welded','split')];c[k].update(n=1,welded=int(a),split=int(b),lost=int(a and not b),gained=int(b and not a))
  self.assertEqual(len(rows),42);self.assertEqual(len(oldset),939);self.assertTrue(oldset<=newset);print('EXTRA',c);save(X/'extra_native11/summary.json',dict(count=len(rows),results=c))
  for k in c:
   with self.subTest(seed=k):self.assertEqual(c[k]['lost'],0)
if __name__=='__main__':unittest.main()