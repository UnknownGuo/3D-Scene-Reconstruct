from core import *
from pathlib import Path
import sys,unittest
X=Path(__file__).resolve().parents[1];D=X/'assess8';Q=load(X/'private/facades/manifest.json')
class First(unittest.TestCase):
 def test_targets(self):
  f=D/'ownership.json';self.assertTrue(f.exists(),'no full-scene occlusion crosscheck');o=load(f);self.assertEqual(len(o['pairs']),275);self.assertEqual({(z['k'],z['j'])for z in o['pairs']},{(k,j)for k,t in Q.items()for j in range(len(t['pairs']))})
  for x in o['pairs']:
   a=Q[x['k']];q=a['pairs'][x['j']];self.assertEqual(x['source'],q['sha']);self.assertEqual(x['model'],sha(X/'joined8'/a['site']/'model.blend'));self.assertEqual(x['tested'],q['n']);self.assertEqual(x['angles'],q['names']);self.assertTrue(x['common']<=min(x['each'])<=x['tested']);self.assertEqual(x['sufficient'],x['common']>=80 and x['common']/q['tested']>=.55)
  print('FULL VIEW',o['totals'],o['review'])
if __name__=='__main__':unittest.main()
