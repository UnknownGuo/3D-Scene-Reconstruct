from core import *
from pathlib import Path
import sys,json,unittest
X=Path(__file__).resolve().parents[1];D=X/'delivery'/sys.argv[1];A=X/'review10';q=json.loads((D/'index.html').read_text().split('<script id="payload" type="application/json">')[1].split('</script>')[0]);sys.argv=sys.argv[:1]
class Site(unittest.TestCase):
 def test_trial(self):
  for t in q['cases']:
   if not t.get('exp'):continue
   with self.subTest(key=t['k']):
    self.assertIn('taper',t,'no independent geometry view');g=X/'private/slope10';r=load(g/'model'/(t['k']+'.json'));self.assertTrue(r['pose_hash']==t['pose']);self.assertEqual(sha(g/'model'/(t['k']+'.png')),r['sha256']);self.assertEqual(t['hashes']['taper'],r['sha256']);self.assertEqual(r['model_sha'],sha(X/'landexp/slope'/t['site']/'model.blend'));self.assertEqual(t['cut'],load(X/'landexp/slope'/t['site']/'metrics.json')['roi'][t['k']]);self.assertEqual(t['tapergrad'],load(g/'line'/(t['k']+'.json')));self.assertLess(r['max_KRT_px'],.05)
 def test_evidence(self):
  self.assertTrue(q.get('photoReview'),'no linked wet evidence');self.assertEqual(set(q['photoReview']),{'G00','G01','AQ_0000','AQ_0001','AQ_0002','AQ_0003','H27'});self.assertEqual(len(q['attempts']),7);self.assertEqual(q['h27']['eligible'],['reservoir_0081.JPG','reservoir_0103.JPG']);self.assertEqual(q['h27']['cameras'],110);self.assertEqual(q['h27']['triplets'],0);self.assertEqual(q['h27'],load(A/'h27.json'));self.assertEqual(q['totalMapped'],14)
if __name__=='__main__':unittest.main()
