from core import *
import unittest
from pathlib import Path
X=Path(__file__).resolve().parents[1];y=X/'joined8';z=X/'join_rebuilt8'
class Same(unittest.TestCase):
 def test_output(self):
  total=0;by={}
  for s in sites:
   a=y/s;b=z/s;self.assertTrue((b/'rt_summary.json').is_file()or(z/'rt_summary.json').is_file(),'RT replay not built');self.assertEqual(sha(a/'delta.json'),sha(b/'delta.json'));self.assertEqual(sha(X/'attested/joined8'/s/'primary.json'),sha(X/'attested/joined8'/s/'replay.json'))
   def inputs(d):return {str(p.relative_to(d)):sha(p)for p in (d/'rt').rglob('*') if p.is_file()and '__pycache__'not in p.parts and p.name!='manifest.json'}
   aa=inputs(a);bb=inputs(b);self.assertEqual(aa.keys(),bb.keys());self.assertTrue(len(aa)>10);self.assertEqual([k for k,v in aa.items()if v!=bb[k]],[]);total+=len(aa);ma,mb=[load(t/'rt/manifest.json')for t in (a,b)]
   for k in ['display_receipt_sha','bundle']:
    if k=='bundle':
     for m,d in [(ma,a),(mb,b)]:self.assertEqual(m[k]['display'],sha(d/'model.blend'));del m[k]['display']
    else:
     for m,d in [(ma,a),(mb,b)]:self.assertEqual(m.pop(k),sha(d/'display.json'))
   self.assertTrue(ma==mb,[k for k in ma if ma[k]!=mb[k]]);self.assertEqual(sha(a/'proxy.json'),sha(b/'proxy.json'));by[s]=dict(files=len(aa),body=sha(X/'attested/joined8'/s/'primary.json'),sameDelta=sha(a/'delta.json'),base=sha(a/'model.blend'),rebuild=sha(b/'model.blend'),codes={str(t.relative_to(X)):sha(t)for t in (X/'join').glob('*.py')})
  save(X/'checks/double8.json',dict(by=by,total=total,scope='All RT payloads byte-for-byte except linked manifest; geometry, sources, material graph, tags and identifiers. Not raw to scene.'));print('DUAL',total)
if __name__=='__main__':unittest.main()
