import unittest, json, hashlib
from pathlib import Path
import detect as d

class Producer(unittest.TestCase):
    def test_real_frame(self):
        self.assertTrue(hasattr(d,'produce'),'missing SAM segmentation')
        receipt=d.produce('part00',Path('smoke'),limit=2)
        self.assertEqual(receipt['frames'],2)
        self.assertLessEqual(receipt['peak_reserved_MiB'],receipt['limit_MiB'])
        self.assertGreater(receipt['min_free_MiB'],9216)
        self.assertTrue(receipt['crops']>2)
        self.assertEqual(len(receipt['prompts']),6)
        output=Path('smoke/part00.jsonl')
        rows=[json.loads(x) for x in output.read_bytes().splitlines()]
        self.assertEqual([r['role'] for r in rows],['modeling']*2)
        self.assertEqual(d.sha(output),receipt['sha256'])
        for row in rows:
            self.assertIn('instances',row)
            for m in row['instances']:
                self.assertEqual(len(m['box']),4)
                self.assertTrue(m['bits'] and m['pixels']>=8)
