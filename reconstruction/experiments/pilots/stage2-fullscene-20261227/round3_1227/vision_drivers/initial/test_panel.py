from pathlib import Path
import hashlib,unittest,json,importlib.util
class Sheet(unittest.TestCase):
 def test_batches(self):
  self.assertIsNotNone(importlib.util.find_spec('panel'), 'no panel reader')
  import panel as m
  batch=m.batches();self.assertEqual([t['id']for b in batch for t in b], [q['id']for q in json.loads(Path('survey/records.json').read_text())]);self.assertEqual(len(batch),7)
  self.assertRaises(ValueError,m.parse,'open_water,solid',batch[0]);self.assertRaises(ValueError,m.parse,'["unknown"]',batch[0]);self.assertRaises(ValueError,m.parse,'["solid","solid","solid","solid","madeup"]',batch[0])
  for b in batch:
   s=m.sheet(b);self.assertEqual(s.size,(1628,2560));self.assertEqual(s.crop((92,0,1628,512)).tobytes(),m.Image.open(Path('survey')/b[0]['file']).convert('RGB').tobytes())
if __name__=='__main__':unittest.main()
