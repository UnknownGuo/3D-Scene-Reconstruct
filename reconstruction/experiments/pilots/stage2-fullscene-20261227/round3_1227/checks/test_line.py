from pathlib import Path
import sys,json,unittest,numpy as np,hashlib
X=Path(__file__).resolve().parents[1];folder=X/'private'/sys.argv[1];keys=sys.argv[2:];load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Visible(unittest.TestCase):
 def test_pair(self):
  self.assertTrue(keys)
  for k in keys:
   with self.subTest(key=k):
    p=folder/'line'/(k+'.json');self.assertTrue(p.exists(),'missing visible ground pairing');t=load(p);self.assertEqual(t['key'],k);self.assertTrue(t['old']!=t['new']);self.assertGreater(t['seams_old'],0);self.assertGreater(t['seams_after'],0);self.assertGreater(t['common_dry'],0);self.assertEqual(t['old_map'],sha(folder/'line'/(k+'_before.npz')));self.assertEqual(t['new_map'],sha(folder/'line'/(k+'_after.npz')));self.assertLess(t['q90_peak_after'],t['q90_peak_before'],'old material boundaries still as high-contrast');self.assertLess(t['self_q90_after'],t['self_q90_before'],'new material boundary contrast not reduced')
if __name__=='__main__':unittest.main(argv=[sys.argv[0]])
