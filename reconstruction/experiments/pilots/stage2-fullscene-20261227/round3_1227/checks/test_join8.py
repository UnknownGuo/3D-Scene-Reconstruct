from core import *
from pathlib import Path
from collections import Counter
import os,sys,unittest,json
X=Path(__file__).resolve().parents[1];D=X/sys.argv[1];names=sys.argv[2:]
class Release(unittest.TestCase):
 def test_combined(self):
  totals=Counter();summ={}
  for s in names:
   path=D/s;self.assertTrue((path/'verified.json').is_file(),s+' no combined readback');a=load(path/'verified.json');src=load(path/'delta.json');self.assertEqual(src['baseline'],sha(Path('assembled_d5',s,'model.blend')));self.assertEqual(sha(path/'delta.json'),a['changes']);self.assertEqual(sha(path/'model.blend'),a['model']);self.assertEqual(a['site'],s);self.assertEqual(a['n'],src['n']);totals.update(a['n']);summ[s]=a['n'];self.assertEqual(a['n']['tree'],a['n']['natural']+a['n']['fallback']);self.assertEqual(a['n']['lamps'],a['n']['changed']+a['n']['unresolved']);self.assertEqual(a['n']['touch'],0);self.assertEqual(a['n']['badbeam'],0);self.assertEqual(a['n']['contradict'],0)
  print('SUMMARY',dict(totals),flush=True)
  if len(names)==7:
   self.assertEqual(set(names),set(sites))
   for key,n in dict(tree=2190,lamps=205,poles=46,buildings=258,visual_islands=0,physical_role_single=24).items():self.assertEqual(totals[key],n,key)
   self.assertGreater(totals['natural'],1467);self.assertGreater(totals['changed'],0);self.assertGreater(totals['nondefault'],46);save(D/'summary.json',dict(total=dict(totals),sites=summ,hashes={s:sha(D/s/'verified.json')for s in names}))
if __name__=='__main__':unittest.main(argv=['join'])
