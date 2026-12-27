from core import *
from pathlib import Path
import unittest,sys,json
X=Path(__file__).resolve().parents[1];root=X/'freeze7';copy=root/'motion';groups=['vision/zones.json','vision/guardrails.json','vision/water.json','private/slabs/bound.json','private/initial/complement/morphology.json','private/initial/survey/confirmation.json','private/initial/survey/bound.json','private/initial/bound_gpt-6.2-sol.json']
class Offline(unittest.TestCase):
 def test_ready(self):
  self.assertTrue((root/'land/bind7.py').is_file(),'empty directory freeze missing')
  for f in groups+['land/motion.py','land/bind7.py','vision/guardrails.py','vision/decisions.py','vision/zones.py']:
   with self.subTest(file=f): self.assertEqual(sha(root/f),sha(X/f))
  self.assertEqual(len(list((root/'private').rglob('receipt.json'))),52)
  for s in sites:
   with self.subTest(site=s):
    for f in ['interp.npz','Terrain.npz','field.png']:self.assertEqual(sha(copy/s/f),sha(X/'motion'/s/f))
if __name__=='__main__':unittest.main()
