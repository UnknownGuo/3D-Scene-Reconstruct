from pathlib import Path
from collections import Counter
import hashlib,json,unittest,sys,math
X=Path(__file__).resolve().parents[1];P=X/'private';D=P/'slabs';load=lambda p:json.loads(p.read_text());H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Accept(unittest.TestCase):
 def test_scope(self):
  dst=X/'vision/zones.json';self.assertTrue(dst.is_file(),'missing per-cell ledger');q=load(dst);core=load(X/'vision/water.json')['rows'];self.assertEqual(len(q['items']),182);self.assertEqual(len({tuple(t['rc'])for t in q['items']}),182);self.assertEqual(q['bound'],H(D/'bound.json'));self.assertEqual(q['registry'],H(D/'records.json'));self.assertTrue(all(t['rt']==False for t in q['items']));self.assertEqual(sum(t['out']=='inadequate'for t in q['items']),12)
  for t in q['items']:
   self.assertTrue(not t['draw'] or (t['view_distinct']==6 and t['a']==t['b'] and t['a'] in ('leaf','tuft','plant') and t['valid'] and t['covered']>.9999 and t['count_support']>=2 and not t['old_conflict']));self.assertTrue(not t['old_conflict'] or not t['draw']);self.assertGreaterEqual(t['covered'],0);self.assertLessEqual(t['covered'],1.00000001)
   if t['center'] and core[t['patch']]['decision']=='unknown':self.assertTrue(t['old_conflict']);self.assertFalse(t['draw'])
  self.assertEqual(len([1 for t in q['items']if t['center']]),6);self.assertEqual(q['drawn'],sum(t['draw'] for t in q['items']));self.assertGreater(q['drawn'],0);self.assertTrue(all(h['decision']=='unknown'for k,h in core.items() if k=='H27'))
if __name__=='__main__':unittest.main()
