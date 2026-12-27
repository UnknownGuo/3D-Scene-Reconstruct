from core import *
from pathlib import Path
from collections import Counter
import unittest
X=Path(__file__).resolve().parents[1];p=X/'private/facades';dest=X/'vision/secondary.json'
class Nomination(unittest.TestCase):
 def test_kept(self):
  self.assertTrue(dest.is_file(),'no building-level VLM receipts');z=load(dest);roster=load(p/'manifest.json');self.assertEqual(set(z['buildings']),set(roster));self.assertEqual(z['manifest'],sha(p/'manifest.json'));self.assertEqual(z['answers'],sha(p/'bound.json'))
  for k,t in z['buildings'].items():
   self.assertEqual(len(t['labels']),len(roster[k]['pairs']));self.assertEqual(len(t['tokens']),len(t['labels']))
   if t['supported']:
    self.assertEqual(len(t['labels']),2);self.assertEqual(len(set(t['labels'])),1);self.assertEqual(len(set(t['tokens'])),2);self.assertEqual(len({f for row in roster[k]['pairs']for f in row['names']}),4);self.assertNotIn(t['labels'][0],('unknown','concrete'));self.assertTrue(t['still_default'])
  print(z['classes'],z['evidence'])
if __name__=='__main__':unittest.main()
