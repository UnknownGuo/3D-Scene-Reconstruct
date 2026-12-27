from core import *
from pathlib import Path
import sys,unittest
X=Path(__file__).resolve().parents[1];D=X/'joined8'
class Plus(unittest.TestCase):
 def test_welded(self):
  orig=delta=0
  for s in sites:
   d=D/s;p=d/'eaves/plan.json';self.assertTrue(p.exists(),'no complete new eave census');q=load(p);rt=d/'rt';w=d/'welded/rt';r=load(rt/'manifest.json');c=load(w/'manifest.json');self.assertEqual(q['radio'],sha(rt/'manifest.json'));self.assertEqual(q['welded'],sha(w/'manifest.json'));self.assertEqual(c['mode'],'welded');self.assertEqual(q['ids'],sorted(r['split_entities']));self.assertEqual(r['face_count'],c['face_count']);self.assertEqual(r['entity_count'],c['entity_count']);self.assertEqual(r['terrain']['xyz_sha256'],c['terrain']['xyz_sha256']);self.assertTrue(load(d/'welded/rt_check.json')['all_indices_bitwise']);prior=load(Path('assembled_d5',s,'eaves/plan.json'));ids={x['name']for x in prior['edges'] if 'probe'in x};more=[t for t in q['edges']if 'probe' in t and t['name']not in ids];orig+=len(ids);delta+=len(more);print('PLUS',s,len(ids),len(more))
  self.assertEqual(orig,939);self.assertGreater(delta,0)
if __name__=='__main__':unittest.main()
