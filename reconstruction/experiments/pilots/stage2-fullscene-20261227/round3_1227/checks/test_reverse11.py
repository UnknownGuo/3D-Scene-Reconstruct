from core import *
from pathlib import Path
import unittest,sys
X=Path(__file__).resolve().parents[1];D=X/'review11'
class Flip(unittest.TestCase):
 def test_veto(self):
  found=[];bads=[];strong=[]
  for s in sites:
   q=X/'built11'/s;baseline=X/'matched9'/s;z=load(baseline/'delta.json');todo=[a['id']for a in z['lamp']['records']if a['prior']['strong']and a['changed']];
   if not todo:continue
   p=D/(s+'-flipped.json');self.assertTrue(p.is_file(),'missing reversed apply on full cohort');f=load(p);self.assertEqual(f['init'],sha(X/'shore7'/s/'model.blend'));self.assertEqual(f['module'],sha(X/'join/roads10.py'));self.assertEqual(f['test'],sha(X/'checks/reverse11.py'));self.assertEqual(f['model'],sha(q/'model.blend'));self.assertEqual(f['control'],sha(q/'delta.json'));self.assertEqual(f['else_different'],[]);self.assertEqual(set(todo),set(f['decisions']));
   for k in todo:
    row=f['decisions'][k];self.assertTrue(row['strong']);self.assertFalse(row['changed']);self.assertTrue(row['unmodified']);self.assertEqual(row['reason'],'multi_view_conflict');self.assertGreater(row['angle'],70);found.append((s,k))
  self.assertEqual(len(found),6);print('REVERSED',len(found),found)
if __name__=='__main__':unittest.main()
