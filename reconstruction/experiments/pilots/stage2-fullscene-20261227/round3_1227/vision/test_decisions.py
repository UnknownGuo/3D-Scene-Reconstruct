from pathlib import Path
import unittest,sys,hashlib,json
from collections import Counter
root=Path(__file__).resolve().parents[1];d=root/'private/initial';load=lambda f:json.loads(f.read_text());p=root/'vision/water.json'
class Gate(unittest.TestCase):
 def test_all(self):
  self.assertTrue(p.is_file(),'no water position decisions');out=load(p);v=load(d/'survey/bound.json');self.assertEqual(len(out['rows']),len(v));self.assertEqual(len(v),35);self.assertEqual(set(out['rows']),{q['id']for q in load(d/'survey/records.json')});self.assertEqual(len(out['historic']),29);self.assertEqual(out['floor_changed'],0)
  for tag,q in out['rows'].items():
   if tag.startswith('H'):self.assertFalse(q['place_layer'])
   elif q['place_layer']:
    self.assertEqual(q['group'],q['single']);self.assertGreaterEqual(q['views'],3);self.assertTrue(q['inferred']);self.assertEqual(q['group'],'floating_vegetation');self.assertGreaterEqual(q['depth'],2)
   elif q['group']!=q['single']:self.assertEqual(q['decision'],'unknown')
 def test_anchors(self):
  self.assertTrue(p.is_file());out=load(p)
  for key,v in out['rows'].items():
   if key.startswith('G') and v['place_layer']:self.assertGreaterEqual(v['wet_area_fraction'],.9999)
if __name__=='__main__':unittest.main()
