import unittest,json,os
from pathlib import Path
class Raw(unittest.TestCase):
 def test_registered(self):
  folder=Path(os.getenv('RAW','raw/vineyard'));fn=folder/'proof.json';self.assertTrue(fn.is_file(),'no original photo replay')
  p=json.loads(fn.read_text());self.assertEqual(p['model'],p['hashes']);self.assertEqual(p['opened_check'],0);self.assertGreater(p['registered'],0);self.assertFalse(p['lost']);self.assertEqual(p['features_n'],p['model'])
if __name__=='__main__':unittest.main()
