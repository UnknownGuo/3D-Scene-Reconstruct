from pathlib import Path
from core import *
import unittest,json,sys,hashlib
X=Path(__file__).resolve().parents[1];root=X/'delivery'/sys.argv[1];sys.argv=sys.argv[:1]
class Link(unittest.TestCase):
 def test_natural(self):
  doc=(root/'index.html').read_text();p=json.loads(doc.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);self.assertIn('rerender',p.keys(),'missing full registered rerender');self.assertIn('native11/',doc);self.assertIn('id="priorDetail"',doc);self.assertEqual(len(p['rerender']),47);self.assertEqual(sum(a['pixels']for a in p['rerender'].values()),703);self.assertEqual(max(a['max']for a in p['rerender'].values()),1);self.assertEqual(p['rerender'],load(X/'review11/imagecheck12.json'))
  for t in p['cases']:
   k=t['k'];s=t['site'];self.assertEqual(t['hashes']['after'],p['rerender'][k]['new']);self.assertEqual(p['sites'][s]['hash'],p['rerender'][k]['model']);self.assertEqual(t['pose'],p['rerender'][k]['pose']);self.assertEqual(t['first']['R3'],load(X/'review11/locator12'/(s+'_R3.json'))['rows'][k]);
   if 'exp' in t:
    r=t['nativeGrad'];self.assertEqual(r['new'],p['sites'][s]['hash']);self.assertEqual(r,load(X/'private/wall12_original/line'/(k+'.json')));self.assertEqual(t['pairs'],load(X/'private/wall12_original/line'/(k+'_by_pair.json')));self.assertEqual(r['old'],p['sites'][s]['old']);self.assertEqual(r['pose'],t['pose'])
  for u in p['probes']:
   f=X/('extra_native11'if u['extra']else 'rf_native11')/u['site']/(u['id']+'.json');self.assertEqual(u['digest'],sha(f));rec=load(f);self.assertEqual([z[1]for z in u['scores']],[int((rec['trials'][seed]['split']if u['extra']else rec['trials'][seed])['pass_physics'])for seed in ['42','73']]);
  self.assertEqual(p['rf'],load(X/'rf_native11/checked.json')['stats']);self.assertEqual(p['plus'],load(X/'extra_native11/summary.json')['results']);self.assertEqual(len(p['probes']),981)
if __name__=='__main__':unittest.main()
