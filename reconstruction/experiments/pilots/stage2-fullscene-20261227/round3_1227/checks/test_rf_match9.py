from core import *
from pathlib import Path
from collections import Counter
import sys,unittest
X=Path(__file__).resolve().parents[1];d=X/'rf_matched9';score={}
class All(unittest.TestCase):
 def test_complete(self):
  summary={42:Counter(),73:Counter()};count=0;lost={};bind={}
  for s in sites:
   source=Path('assembled_d5',s,'eaves/plan.json');rows=[t for t in load(source)['edges'] if 'probe'in t];cold=Path('control7',s,'cold.json');r=X/'matched9'/s;failed=[];bind[s]=dict(plan=sha(source),old=sha(cold),new=sha(r/'rt/manifest.json'),checks=sha(r/'rt_check.json'))
   for q in rows:
    name=q['name']+'.json';f=d/s/name;ref=cold.parent/name;self.assertTrue(f.is_file(),'missing probe '+name);obj=load(f);base=load(ref);self.assertEqual(base['binding'],sha(cold));self.assertEqual(q['probe'],obj['probe']);self.assertEqual(obj['probe'],base['probe']);self.assertEqual(obj['inputs'],bind[s]);self.assertEqual(obj['old'],sha(ref));self.assertEqual(obj['runner'],sha(X/'checks/rf_match9.py'));count+=1
    for seed in summary:
     old=base['trials'][str(seed)]['split'];p=base['trials'][str(seed)]['parent'];new=obj['trials'][str(seed)];self.assertEqual(obj['conditions'],[1,3500000000,262144,'2.2.0']);a=old['pass_physics'];b=new['pass_physics'];c=p['pass_physics'];summary[seed].update(dict(n=1,d5=int(a),r3=int(b),parent=int(c),loss_vs_parent=int(c and not b),gain_vs_parent=int(b and not c),loss_vs_d5=int(a and not b),gain_vs_d5=int(b and not a),no_paths=int(new['paths']==0)))
     if (c or a) and not b:failed.append([q['name'],seed,a,c]);
   lost[s]=failed
  print('RESULTS',count,summary,flush=True);self.assertEqual(count,939);save(d/'checked.json',dict(stats={str(k):dict(q) for k,q in summary.items()},lost=lost,inputs=bind,solver=sha(P/'src/rtlinks.py'),adapter=sha('src/rf.py')))
  for seed,t in summary.items():
   with self.subTest(seed=seed):self.assertEqual(t['loss_vs_d5'],0);self.assertEqual(t['loss_vs_parent'],0)
if __name__=='__main__':unittest.main()