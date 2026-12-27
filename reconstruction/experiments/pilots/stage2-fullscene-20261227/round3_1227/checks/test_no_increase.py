from core import *
from pathlib import Path
root=Path(__file__).resolve().parents[1];import sys,numpy as np,unittest
class Real(unittest.TestCase):
 def test_protection(self):
  d=load(root/sys.argv[1]/'changes.json');self.assertEqual(d['total']['rays'],19685050)
  for s,r in d['sites'].items():
   with self.subTest(s=s):
    t=r['stats'];self.assertLessEqual(t['early_after'],t['early_before']);self.assertLessEqual(t['dual_after'],t['dual_before']);self.assertLessEqual(t['two_after'],t['two_before']);self.assertEqual(t['two_added'],0)
if __name__=='__main__':unittest.main(argv=[sys.argv[0]])
