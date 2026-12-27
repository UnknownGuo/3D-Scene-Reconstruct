import unittest,hashlib,json,sys
from pathlib import Path
from collections import Counter
D=Path('slabs');load=lambda p:json.loads(p.read_text());H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Label(unittest.TestCase):
 def test_bound(self):
  self.assertTrue((D/'bound.json').exists(),'no sealed pages');src=load(D/'records.json');mv=load(D/'bound.json');self.assertEqual(len(src),364);self.assertEqual(len(mv),len(src));self.assertEqual(set(v['id'] for v in mv),set(v['id']for v in src));self.assertTrue(all(v['choice'] in ('leaf','tuft','plant','water','glint','solid','unknown')for v in mv));self.assertTrue(all(v['nviews']==3 for v in mv))
  for t,m in zip(src,mv):
   self.assertEqual(t['sha256'],H(D/t['file']));self.assertEqual(m['id'],t['id']);p=D/m['key']/'receipt.json';self.assertEqual(m['receipt'],H(p));j=load(p);self.assertEqual(j['model_line'],'gpt-6.2-sol');self.assertEqual(j['answers'][m['row']-1],m['choice']);self.assertEqual(j['job']['rows'][m['row']-1]['hash'],t['sha256']);self.assertEqual(j['job']['source'],H(D/'records.json'));self.assertEqual(j['job']['panel'],H(D/('page%02i.png'%m['page'])));self.assertEqual(j['exit'],0);self.assertEqual(j['response'],H(p.parent/'answer.txt'))
  self.assertTrue(all(len({x['id'][0]for x in mv if x['page']==p})==1 for p in set(t['page']for t in mv)))
if __name__=='__main__':unittest.main()
