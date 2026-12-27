import json,unittest,sys
from pathlib import Path
X=Path(__file__).resolve().parents[1];root=X/'attested'/sys.argv[1];sites=sys.argv[2:];load=lambda p:json.loads(p.read_text())
class Trace(unittest.TestCase):
 def test_actual(self):
  self.assertEqual(len(sites),7)
  for s in sites:
   with self.subTest(site=s):
    x=root/s/'primary.json';y=root/s/'replay.json';self.assertTrue(x.exists()and y.exists(),'no frozen full-layer replay');a,b=map(load,[x,y]);self.assertEqual(len(a['layer_hashes']),3);self.assertEqual(a['layer_hashes'],b['layer_hashes']);self.assertEqual(a['objects'],b['objects']);self.assertEqual(a['graphs'],b['graphs']);self.assertEqual(a['layers'],b['layers']);self.assertEqual(a['tags'],b['tags']);self.assertEqual(a['objects'],len(a['ids']));self.assertEqual(a['ids'],b['ids']);self.assertGreater(a['graphs'],1);self.assertGreater(a['tags'],0)
if __name__=='__main__':unittest.main(argv=sys.argv[:1])
