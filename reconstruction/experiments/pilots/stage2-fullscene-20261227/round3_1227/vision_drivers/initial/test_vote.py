from pathlib import Path
import hashlib,json,unittest
from importlib.util import find_spec
class Cache(unittest.TestCase):
 def test_ledger(self):
  self.assertIsNotNone(find_spec('receipt'),'missing vision receipts workflow')
  import receipt as m
  rows=json.loads(Path('ledger.json').read_text())['queue'];self.assertEqual(len(rows),7)
  for q in rows:
   task=m.request(q,'gpt-6.2-sol');self.assertNotEqual(m.key(task), m.key(m.request(q,'gpt-6.3-astra')))
   self.assertNotEqual(m.key(task), m.key(dict(task,prompt=task['prompt']+'!')))
   with self.assertRaises(ValueError):m.to_choice(q,'reflection and solid')
   self.assertEqual(m.to_choice(q,'unknown'),'unknown')
   with self.assertRaises((AssertionError,ValueError)):m.request(dict(q,photos=[dict(q['photos'][0],sha256='broken')]),'gpt-6.2-sol')
if __name__=='__main__':unittest.main()
