from core import *
from pathlib import Path
import json,sys,unittest
X=Path(__file__).resolve().parents[1];doc=X/'delivery'/sys.argv[1]/'index.html';sys.argv=sys.argv[:1]
class Support(unittest.TestCase):
 def test_link(self):
  self.assertTrue(doc.exists(),'missing private HTML with two distinct support versions');t=doc.read_text();q=json.loads(t.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertIn('supportCheck',q);self.assertIn('id="stemStudy"',t);self.assertIn('未并入七景',t);self.assertNotIn('@@STEM@@',t);k=q['supportCheck'];self.assertEqual(k['ledger'],load(X/'stem13/a_full/verdict.json'));self.assertEqual(k['ledger']['base'],q['sites']['a_full']['hash']);self.assertNotEqual(k['ledger']['base'],k['ledger']['blend']);self.assertEqual(k['split'],sha(X/'stem13/a_full/rt/manifest.json'));self.assertEqual(k['entries'],365);self.assertEqual(k['beam'],359);self.assertEqual(len(k['fit']),75);self.assertTrue(all(z['contact']for z in k['fit'].values()));self.assertEqual(sum(v['display']for v in k['base'].values()),65);self.assertEqual(sum(v['rt']for v in k['base'].values()),12);self.assertEqual(load(X/'stem13/a_full/verified.json')['model'],k['ledger']['blend']);self.assertEqual(len(q['probes']),981);self.assertEqual(len(q['lights']),251);self.assertTrue(all(u['priorDeg'] is not None for u in q['lights'] if u['changed']));self.assertIn('75',t);self.assertIn('65',t);self.assertIn('12',t)
if __name__=='__main__':unittest.main()
