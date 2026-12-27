from core import *
from pathlib import Path
import unittest,sys,numpy as np
X=Path(__file__).resolve().parents[1];Z=X/'landexp/fillet12b'
class Maps(unittest.TestCase):
 def test_split(self):
  for s in ['b_block','reservoir']:
   old=np.load(X/'motion'/s/'interp.npz')['v'];new=np.load(Z/s/'surface.npz')['v'];seen={}
   for mode in ('shape','coat','both'):
    d=Z/s/mode
    with self.subTest(site=s,mode=mode):
     self.assertTrue((d/'map.json').is_file(),'missing isolated ablation model');a=load(d/'map.json');self.assertEqual(a['from'],sha(X/'native11'/s/'model.blend'));self.assertEqual(a['output'],sha(d/'model.blend'));self.assertEqual(a['input'],sha(Z/s/'surface.npz'));self.assertEqual(a['script'],sha(X/'land/bindFillet12b.py'));self.assertTrue(a['dry_unchanged']);self.assertTrue(a['faces_equal']);self.assertEqual(a['geometry'],mode!='coat');self.assertEqual(a['newcover']>0,mode!='shape');self.assertTrue(a['physical_equal']);self.assertEqual(a['drift'],0);seen[mode]=a
   if len(seen)==3:
    self.assertEqual(seen['coat']['newcover'],seen['both']['newcover']);self.assertEqual(seen['both']['newgeometry'],seen['shape']['newgeometry']);self.assertGreater(seen['shape']['newgeometry'],0);self.assertEqual(seen['coat']['newgeometry'],0)
if __name__=='__main__':unittest.main()
