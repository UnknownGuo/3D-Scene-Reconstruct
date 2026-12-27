from core import *
from pathlib import Path
from collections import Counter
import sys,unittest,html.parser,json,hashlib,base64
X=Path(__file__).resolve().parents[1];target=X/'delivery'/sys.argv[1];Y=X/'matched9'
class Delivery(unittest.TestCase):
 def test_contents(self):
  f=target/'index.html';self.assertTrue(f.exists(),'missing private review');html=f.read_text();self.assertIn('HOLD',html);q=json.loads(html.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertEqual(len(q['cases']),47);self.assertEqual(set(t['k'] for t in q['cases']),set(z['key']for group in ['joint_view','detail8']for z in load(X/'private'/group/'registry.json')));self.assertEqual(set(q['sites']),set(sites));self.assertEqual(len(q['buildings']),258);self.assertEqual(len(q['lights']),251);self.assertEqual(len(q['water']),182);self.assertEqual(len(q['probes']),981);self.assertEqual(len(set((z['site'],z['id'])for z in q['probes'])),981);self.assertEqual(len([z for z in q['probes'] if z['extra']]),42);self.assertEqual(sum(z['changed']for z in q['lights']),106);self.assertEqual(sum(z['simple']for z in q['buildings']),208);self.assertEqual(q['cache']['tickets'],80);self.assertEqual(len(q['trial']),7);self.assertEqual(sum(x['use']for x in q['trial']),3);self.assertEqual(sum(x['hits']for x in q['lights']if x['changed']),524);self.assertTrue(all(t['hits']==t['rt_hits']and not t['overlap'] for t in q['lights'] if t['changed']));self.assertEqual(sum('exp' in r for r in q['cases']),5);self.assertEqual(sum(z['draw']for z in q['water']),70)
  for s,t in q['sites'].items():
   p=target/t['file'];self.assertEqual(sha(p),sha(Y/s/'model.blend'));self.assertEqual(sha(p),t['hash']);self.assertEqual(t['rtsha'],sha(Y/s/'rt/manifest.json'))
  for t in q['cases']:
   for k in ['photo','before','after']:
    url=t[k];self.assertTrue(url.startswith('data:image/jpeg;base64,'));self.assertGreater(len(base64.b64decode(url.split(',')[1],validate=True)),1000);self.assertEqual(sha(target/'views'/k/(t['k']+'.png')),t['hashes'][k])
  n=sum(f.is_file()for f in target.rglob('*'));self.assertEqual(n,149);print('PACKAGE',n,sha(f),f.stat().st_size)
if __name__=='__main__':unittest.main(argv=['delivery'])
