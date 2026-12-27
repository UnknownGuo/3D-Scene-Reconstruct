from core import *
from pathlib import Path
import unittest,sys
X=Path(__file__).resolve().parents[1];dest=X/'checks/trace';root=X/'rebuild';orig=X/'terrace3'
class R(unittest.TestCase):
 def test_model(self):
  for s in sites:
   with self.subTest(site=s):
    a,b=[dest/s/(k+'.json') for k in ('primary','replay')];self.assertTrue(b.is_file() and a.is_file(),'cold digest missing');self.assertTrue(sha(a)==sha(b),'cold model arrays, materials or transforms differ');self.assertGreater(len(load(a)),1)
 def test_cached(self):
  self.assertTrue((root/'vision/water.json').is_file(),'empty cache replay missing');self.assertEqual(sha(root/'vision/water.json'),sha(X/'vision/water.json'))
  for s in sites:
   p=root/'safe'/s;a=X/'safe'/s
   for f in ['field.png','Terrain.npz','interp.npz']:self.assertEqual(sha(p/f),sha(a/f))
if __name__=='__main__':unittest.main()
