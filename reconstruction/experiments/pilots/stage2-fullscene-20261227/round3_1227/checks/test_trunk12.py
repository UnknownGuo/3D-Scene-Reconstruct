from pathlib import Path
import sys,unittest
from core import *
X=Path(__file__).resolve().parents[1];Y=X/sys.argv[1];sys.argv=sys.argv[:1]
class Stem(unittest.TestCase):
 def test_pairs(self):
  n=0;zz=0
  for site in sites:
   geo=X/'native11'/site/'geometry.json';keys={k for k,v in load(geo)['selected'].items() if v=='canopy'};zz+=len(keys)
   for layer in ['rt','welded/rt']:
    man=Y/site/layer/'manifest.json';m=load(man);trunks={k:v['meta']['parent']for k,v in m['entities'].items()if v['kind']=='trunk' and v['meta']['parent'] in keys};n+=len(trunks);self.assertEqual(set(trunks.values()),keys);tag=site+('-w'if '/' in layer else '-s');f=X/'stemcheck12'/Y.name/(tag+'.json');
    with self.subTest(site=site,layer=layer):
     self.assertTrue(f.exists(),'missing direct crown-to-stem coverage');d=load(f);self.assertEqual(d['script'],sha(X/'checks/testcontact12.py'));self.assertEqual(sha(man),d['manifest']);self.assertEqual(d['input'],sha(geo));self.assertEqual(trunks,{k:r['parent']for k,r in d['rows'].items()});self.assertTrue(all(v['contact'] for v in d['rows'].values()), [(k,round(v['top_gap'],3)) for k,v in d['rows'].items() if not v['contact']]);
  print('PAIRED CROWNS',zz,n);self.assertEqual(zz,46)
if __name__=='__main__':unittest.main()
