from core import *
import unittest
class Audit(unittest.TestCase):
 def test_closed_inputs(self):
  path=Path('audit/cross6.json');self.assertTrue(path.exists(),'no independent readback of D5');e=load(path);self.assertEqual(e['code'],sha('review/cross6.py'));self.assertTrue(e['frozen']);self.assertEqual(set(e['results']),set(sites));self.assertEqual(sum(x['outputs']for x in e['results'].values()),8635);self.assertEqual(sum(x['decisions']for x in e['results'].values()),7);self.assertEqual(sum(x['kept']for x in e['results'].values()),301);self.assertEqual(sum(x['candidates']for x in e['results'].values()),307);self.assertGreater(len(e['issues']),0)
  for s,v in e['results'].items():
   with self.subTest(site=s):
    f=Path('locks/d5',s,'freeze.json');self.assertEqual(v['inputs'],len(load(f)['files']));self.assertEqual(v['lock'],sha(f));self.assertEqual(v['left'],v['right']);self.assertEqual(v['blend'],sha(Path('assembled_d5',s,'model.blend')));self.assertEqual(v['change'],[]);self.assertEqual(v['errors'],[]);self.assertEqual(v['overlap_count'],0)
 def test_doc(self):
  out=Path('book5/final6/index.html');self.assertTrue(out.exists(),'no complete report');a=out.read_text();self.assertFalse(any(k in a for k in ['@@','/home/','/Users/','http://','https://','Bearer ','api_key=','fetch(']));d=json.loads(a.split('<script id="packet" type="application/json">')[1].split('</script>')[0]);self.assertTrue('HOLD' in a and 'B054_1008_1066' in a and '14,582' not in a);self.assertEqual(len(d['cards']),25);self.assertEqual(set(d['x6']['serial']),set(sites));self.assertEqual(d['x6']['strict'],False);self.assertEqual(d['x6']['audit'],sha('audit/cross6.json'));self.assertEqual(d['x6']['rays'],sha('audit/change6.json'));self.assertEqual(sum(y['n']for y in d['x6']['serial'].values()),939);self.assertEqual(sum(y['revised']for y in d['x6']['serial'].values()),1);self.assertEqual(d['x6']['old_bridge_pass'],False);self.assertFalse(d['accept'] or d['transfer']);self.assertTrue('仅作几何试验'in a);self.assertEqual(len(d['x6']['cuts']),3)
  for i in d['x6']['cuts']:self.assertEqual(i['digest'],sha(Path('private/clean5/cut6',i['id']+'.png')))
  for rec in d['scenes']:
   info=d['x6']['serial'][rec['id']];self.assertEqual(info['n'],rec['edge']['eligible']);self.assertEqual(info['registered'],rec['edge']['all']);self.assertEqual(len(info['cases']),info['n']);self.assertEqual({x['name'] for x in info['cases']},{x['name']for x in rec['rows']});self.assertTrue(rec['holds']);self.assertEqual(rec['hash'],sha(Path('assembled_d5',rec['id'],'model.blend')))
if __name__=='__main__':unittest.main()
