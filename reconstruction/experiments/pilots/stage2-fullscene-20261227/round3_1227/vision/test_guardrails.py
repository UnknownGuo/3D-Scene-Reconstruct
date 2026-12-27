from core import *
from pathlib import Path
import sys,unittest,hashlib
from collections import Counter
X=Path(__file__).resolve().parents[1];D=X/'private/initial';h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class WaterGuard(unittest.TestCase):
 def test_fence(self):
  path=X/'vision/guardrails.json';self.assertTrue(path.is_file(),'no lock');q=load(path);self.assertEqual(len(q['checks']),7);self.assertEqual(len(q['prior']),29);self.assertEqual(sum(len(t['cells'])for t in q['prior']),57);self.assertEqual({t['id']for t in q['prior']if t['n']<3},{'H27'});self.assertEqual(q['previous'],h(X/'vision/water.json'));self.assertTrue(all(not t['confirmed'] for t in q['prior'] if t['valid_depth']<2));self.assertEqual(set(q['checks']),set(sites));self.assertTrue(all(h(X/k)==v for k,v in q['links'].items()));self.assertEqual(h(D/'complement/morphology.json'),q['links']['private/initial/complement/morphology.json']);self.assertTrue(all(t['disposition']!='remove' for t in q['prior']))
if __name__=='__main__':unittest.main()
