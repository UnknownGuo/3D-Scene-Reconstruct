from core import *
import unittest
class Accuracy(unittest.TestCase):
 def test_evidence(self):
  h=Path('book5/inspect7/index.html').read_text();q=json.loads(h.split('<script id="packet" type="application/json">')[1].split('</script>')[0])['contrast7'];self.assertIn('readout',q.keys());a=q['readout'];self.assertEqual(a['code'],sha('review/detail7.py'));self.assertEqual(a['split_hits'],sum(t['split']['active']for t in q['tests']));self.assertEqual(a['claim_checks'],939*2*3);self.assertEqual(len(a['extremes']),8);self.assertEqual(sum(v['disagree']for v in a['visibility'].values()),224);self.assertEqual(a['glint'],sha('audit/glint5.json'));self.assertEqual(len(a['per_station']),939);self.assertTrue(all(len(v['sha'])==64 for v in a['per_station']));self.assertNotIn('首个不透明面',h);self.assertIn('3,000 m',h);self.assertIn('不检查透明度',h);self.assertIn('极值',h);self.assertIn('完整路径',h)
if __name__=='__main__':unittest.main()
