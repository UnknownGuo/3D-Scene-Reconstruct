import json,unittest,os,hashlib
from pathlib import Path
from core import sites,sha
class Test(unittest.TestCase):
 def test_qualitative(self):
  idx=Path('private/decisions/ledger.json');self.assertTrue(idx.exists(),'no frozen decision ledger')
  d=json.loads(idx.read_text());self.assertEqual(d['required_model'],'gpt6.2sol'); self.assertEqual(set(d['sites']),set(sites))
  for q in d['queue']:
   self.assertGreaterEqual(len(q['photos']),2);self.assertEqual([sha(x['path']) for x in q['photos']],[x['sha256'] for x in q['photos']]);self.assertTrue(q['model']=='gpt6.2sol')
   if q['state']=='decision':self.assertIn(q['answer'],q['choices']);self.assertTrue(q['receipt_sha256'])
   else:self.assertNotIn('answer',q)
if __name__=='__main__':unittest.main()
