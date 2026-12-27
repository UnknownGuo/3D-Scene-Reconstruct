from pathlib import Path
import json,hashlib,unittest,sys
P=Path(__file__).resolve().parents[1]/'private'/'water'
class Inputs(unittest.TestCase):
 def test_multiview(self):
  self.assertTrue((P/'records.json').is_file(),'no bound GPT water views')
  rec=json.loads((P/'records.json').read_text());self.assertEqual(len(rec),35);self.assertEqual(len(set(x['id']for x in rec)),35)
  self.assertEqual(sum(len(x['cells'])for x in rec if x['id'].startswith('H')),57)
  for q in rec:
   self.assertEqual(len(set(x['name']for x in q['images'])),3,q['id']);self.assertTrue(all(x['role']=='modeling' for x in q['images']));self.assertGreaterEqual(q['min_deg'],10)
   self.assertTrue(all(x['ncc']>.50 and len(x['mvs'])==len(x['sensor'])==64 for x in q['images']))
   self.assertEqual(hashlib.sha256((P/q['file']).read_bytes()).hexdigest(),q['sha256'])
if __name__=='__main__':unittest.main()
