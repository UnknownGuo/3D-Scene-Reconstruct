from core import *
from pathlib import Path
import unittest,sys,numpy as np
X=Path(__file__).resolve().parents[1];Q=X/'review10/heading';folder=sys.argv[1];sys.argv=sys.argv[:1]
class Check(unittest.TestCase):
 def test_pairs(self):
  found=0;changed=[]
  for site in sites:
   p=Q/folder/(site+'.json');self.assertTrue(p.is_file(),'no matched geometry comparison');a=load(p);d=X/'matched9'/site;self.assertEqual(a['from'],sha(Path('assembled_d5')/site/'model.blend'));self.assertEqual(a['to'],sha(d/'model.blend'));self.assertEqual(a['source'],sha(X/'checks/angle10.py'));q={t['id']:t for t in load(d/'delta.json')['lamp']['records']};self.assertEqual(set(a['rows']),set(q));found+=len(q)
   for k,v in a['rows'].items():
    with self.subTest(site=site,k=k):
     self.assertTrue(v['base_equal']and v['z_equal']and v['faces_equal']);self.assertEqual(v['same'],not q[k]['changed']);
     if not q[k]['changed']:continue
     self.assertLess(v['angle_after'],.1);self.assertLess(v['axis_error'],2);self.assertLess(v['angle_after'],v['angle_before']);self.assertLess(abs(v['angle_after']-q[k]['after']['bar_error_deg']),.01);self.assertLess(abs(v['angle_before']-q[k]['old_bar_error_deg']),.01);self.assertGreater(v['roadward'],0.);self.assertTrue(v['rt_verified']);self.assertTrue(v['turned_veto']);changed.append([v['angle_before'],v['angle_after'],v['axis_error']])
  self.assertEqual(found,251);self.assertEqual(len(changed),106);print('ANGLES',found,len(changed),np.quantile(changed,[.5,.9,1.],axis=0))
if __name__=='__main__':unittest.main()
