from core import *
import unittest,sys,numpy as np
from collections import Counter
from pathlib import Path
X=Path(__file__).resolve().parents[1];D=X/'joined8';T=X/'assess8'
class Output(unittest.TestCase):
 def test_elements(self):
  self.assertTrue((T/'placed.json').exists(),'missing linked assessment');a=load(T/'placed.json');self.assertEqual(set(a['by']),set(sites));self.assertEqual(a['totals']['lamp'],205);self.assertEqual(a['totals']['pole'],46);self.assertEqual(a['totals']['tree'],2190);self.assertEqual(a['totals']['oldshape'],723);self.assertEqual(a['totals']['replaced'],575);self.assertEqual(a['totals']['recovered'],106);self.assertEqual(a['totals']['chair'],2);self.assertEqual(a['totals']['bench'],2);self.assertEqual(a['totals']['gate'],0);self.assertEqual(a['totals']['picnic_table'],0);self.assertEqual(len(a['sandbox']),4);self.assertIn('fire_hydrant',a['sandbox'])
  for s,r in a['by'].items():
   d=D/s;self.assertEqual(sha(d/'model.blend'),r['display']);self.assertEqual(sha(d/'rt/manifest.json'),r['radio']);self.assertEqual(r['lamps'],r['asserted']+sum(r['rejected'].values()));self.assertEqual(r['new']+r['old_left'],r['old_fallback']);self.assertEqual(r['visible'],load(d/'verified.json')['n']['ids']);self.assertEqual(r['asserted'],r['rt_aimed']);self.assertTrue(all(z['middle'] and z['clear']>=4 and z['tested']==5 for z in r['beam']))
 def test_cache(self):
  self.assertTrue((T/'rerun.json').is_file(),'no joined 80 receipt trace');d=load(T/'rerun.json');self.assertEqual(d['tickets'],80);self.assertEqual(len(d['files']),80);self.assertEqual(d['counts'],{'water':49,'building':31});self.assertEqual(sum(d['per_scene'].values()),693);self.assertEqual(set(d['per_scene']),set(sites));self.assertEqual(len(d['outputs']),9)
if __name__=='__main__':unittest.main()
