from core import *
from pathlib import Path
import unittest,sys
from collections import Counter
X=Path(__file__).resolve().parents[1];p=X/'private/facades';ledger=p/'manifest.json'
class Shots(unittest.TestCase):
 def test_ledger(self):
  self.assertTrue(ledger.is_file(),'no new two-angle support inventory');q=load(ledger);self.assertEqual(len(q),258);self.assertEqual(sum(t['was_default']for t in q.values()),212);self.assertEqual(sum(t['still_default']for t in q.values()),208);covered=0;two=0
  for k,r in q.items():
   if not r['pairs']:continue
   self.assertTrue(r['still_default'] or r['requery']);covered+=1;two+=len(r['pairs'])>1;used=set()
   for a in r['pairs']:
    self.assertGreaterEqual(a['deg'],10.);self.assertGreaterEqual(a['n'],80);self.assertGreaterEqual(a['common_ratio'],.55);self.assertEqual(set(a['roles']),{'modeling'});self.assertEqual(sha(p/a['file']),a['sha']);self.assertTrue(not set(a['names'])&used);used.update(a['names']);self.assertEqual(len(set(a['names'])),2);self.assertTrue(min(a['px'])>=32.)
  print('SUPPORT',covered,two)
if __name__=='__main__':unittest.main()
