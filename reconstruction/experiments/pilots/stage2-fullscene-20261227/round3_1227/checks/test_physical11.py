from core import *
from pathlib import Path
from collections import Counter
import sys,unittest,math
X=Path(__file__).resolve().parents[1];R=X/'review11'
class Measure(unittest.TestCase):
 def test_actual(self):
  count=Counter()
  for s in sites:
   with self.subTest(s=s):
    f=R/(s+'-physical.json');self.assertTrue(f.is_file(),'missing per-event crosscheck');a=load(f);d=X/'native11'/s;self.assertEqual(a['delta'],sha(d/'delta.json'));self.assertEqual(a['display'],sha(d/'model.blend'));self.assertEqual(a['recheck'],sha(X/'checks/physical11.py'));self.assertEqual(a['solid'],sha(X/'checks/inside11.so'));self.assertEqual(a['control'],{'nested':True,'separate':True,'empty_rejected':True,'intersect':True,'reverse':True});sel=load(d/'geometry.json')['selected']
    for label in ['rt','welded/rt']:
     t=a['scope'][label];self.assertEqual(t['manifest'],sha(d/label/'manifest.json'));self.assertEqual(t['original_pointer'],t['linked_patch']);self.assertEqual(set(t['checked']),set(sel));self.assertEqual(t['empty_meshes'],[]);self.assertEqual(len(t['mesh_inventory']),load(d/label/'manifest.json')['object_count']);self.assertEqual(t['disagreements'],[]);self.assertTrue(t['control']);self.assertTrue(all(z['origin_error']<.0001 for z in t['grounding']));self.assertEqual(len(t['events']),t['hits']);count.update(sel.values());count['entries']+=len(t['events']);count['clear']+=sum(q['clear'] for q in t['events']);count['sources']+=sum(q['different_source']for q in t['events']);count['obs_center']+=t['observed_center'];count['others']+=len(t['clashes'])+len(t['contains']);count['stem']+=len(t['stem_hits'])
     for e in t['events']:
      self.assertTrue(e['same_triangle']);self.assertTrue(e['same_blocker']);self.assertLess(e['xy_error'],.0001)
  print('TOTAL',count);self.assertEqual((count['entries'],count['clear'],count['lamp'],count['canopy']),(1060,1048,212,92));self.assertEqual(count['sources'],62);self.assertEqual(count['obs_center'],8)
 def test_collision(self):
  for s in sites:
   f=R/(s+'-physical.json');self.assertTrue(f.is_file(),'missing contact ledger');a=load(f)
   for k,t in a['scope'].items():
    with self.subTest(site=s,scope=k):self.assertEqual(t['clashes']+t['contains'],[])
if __name__=='__main__':unittest.main()
