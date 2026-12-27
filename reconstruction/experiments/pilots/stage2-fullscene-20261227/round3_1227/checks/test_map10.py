from core import *
from pathlib import Path
import copy,sys,unittest,collections
X=Path(__file__).resolve().parents[1];Q=X/'review10';correct=sys.argv[1]=='resolved';sys.argv=sys.argv[:1]
class Metadata(unittest.TestCase):
 def test_pointer(self):
  sels=[];count=0;different=0
  for s in sites:
   for k in ('rt','welded/rt'):
    with self.subTest(scene=s,layer=k):
     ident=s+('-welded' if k.startswith('welded')else '-split');d=X/'matched9'/s;mp=d/k/'manifest.json';base=load(mp);patch=X/'joined8'/s/'patches'/('uniform.json'if '/'in k else 'plan.json');dec=load(Q/'resolved'/(ident+'.json'))if correct else dict(bundle=base['bundle']);self.assertEqual(dec['bundle']['patch'],sha(patch),'plan must correspond to actual layer')
     if not correct:continue
     mp2=X/'matched_replay9'/s/k/'manifest.json';self.assertEqual(dec['manifests'],[sha(mp),sha(mp2)]);self.assertEqual(dec['bundle']['paired'],sha(d/'geometry.json'));self.assertEqual(dec['original'],base['bundle']);self.assertEqual(dec['mismatch'],[]);self.assertTrue(dec['tamper_rejected']);self.assertEqual(dec['comparison'],sha(X/'checks/map10.py'));self.assertEqual(dec['status'],'HOLD');count+=1;different+=dec['correction'];sels.append(dec['aligned'])
  if correct:self.assertEqual(count,14);self.assertEqual(sum(sels),304);self.assertEqual(different,6);print('SEMANTIC',count,sum(sels),different)
if __name__=='__main__':unittest.main()
