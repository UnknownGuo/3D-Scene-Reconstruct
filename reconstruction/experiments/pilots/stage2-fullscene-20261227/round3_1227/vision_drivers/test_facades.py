from pathlib import Path
import hashlib,json,unittest
from collections import Counter
p=Path('facades');load=lambda f:json.loads(f.read_text());h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
class F(unittest.TestCase):
 def test_survey(self):
  self.assertTrue((p/'bound.json').is_file(),'no sealed architectural review');raw=load(p/'manifest.json');q=load(p/'bound.json');self.assertEqual(len(q),sum(len(t['pairs'])for t in raw.values()));self.assertEqual(len({t['id']for t in q}),len(q));tally=Counter();batches=set()
  for t in q:
   x=p/t['key'];self.assertEqual(t['receipt'],h(x/'receipt.json'));j=load(x/'receipt.json');self.assertEqual(j['job']['source'],h(p/'manifest.json'));r=j['job']['rows'][t['row']-1];self.assertEqual(t['id'],r['id']);k,i=t['id'].split(':');self.assertEqual(raw[k]['pairs'][int(i)]['sha'],r['hash']);self.assertEqual(t['choice'],j['answers'][t['row']-1]);self.assertEqual(j['response'],h(x/'answer.txt'));self.assertEqual(j['job']['model'],j['model_line']);tally[t['choice']]+=1;batches.add(t['key'])
  print('SEALED',len(q),len(batches),tally)
if __name__=='__main__':unittest.main()
