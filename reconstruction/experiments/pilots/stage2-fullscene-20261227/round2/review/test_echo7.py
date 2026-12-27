from core import *
import unittest,json,hashlib
from collections import Counter
class Independent(unittest.TestCase):
 def test_proof(self):
  calls=0;edges=0;stats=Counter()
  for s in sites:
   with self.subTest(site=s):
    root=Path('audit/echo7')/s;ref=Path('control7')/s;me=root/'trace.json';self.assertTrue(me.is_file(),'no invocation ledger');d=load(me);self.assertEqual(d['producer'],sha('review/echo7.py'));self.assertEqual(d['controller'],sha('review/control7.py'));self.assertEqual(d['cold'],sha(ref/'cold.json'));self.assertEqual(d['cold'],sha(root/'cold.json'));names={p.stem for p in ref.glob('B*.json')};self.assertEqual(names,set(d['receipts']));self.assertEqual(names,{p.stem for p in root.glob('B*.json')});edges+=len(names)
    for k,r in d['receipts'].items():
     src=ref/(k+'.json');dst=root/src.name;self.assertEqual(r['first'],sha(src));self.assertEqual(r['second'],sha(dst));self.assertEqual(load(src)['probe'],load(dst)['probe']);self.assertEqual(len(r['args']),4);calls+=4
     for tag,arg in zip(['parent','split','parent','split'],r['args']):
      self.assertEqual(arg['mode'],tag);self.assertTrue(arg['diffraction'] and arg['edge_diffraction']);self.assertEqual(arg['max_depth'],1);self.assertEqual(arg['samples_per_src'],262144);self.assertEqual(arg['freq_hz'],3500000000);self.assertEqual(arg['nthreads'],1);self.assertEqual(arg['empty'],load(dst)['trials'][str(arg['seed'])][tag].get('reason')=='no_path');stats['empty']+=arg['empty']
     self.assertEqual([v['seed']for v in r['args']],[42,42,73,73]);self.assertEqual(r['first'],r['second'],'different payload '+k)
  self.assertEqual((edges,calls),(939,3756));print('fresh parent/split',edges,calls,stats)
if __name__=='__main__':unittest.main()
