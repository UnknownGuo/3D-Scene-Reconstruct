from core import *
from pathlib import Path
import numpy as np,sys,unittest
X=Path(__file__).resolve().parents[1]
class Trees(unittest.TestCase):
 def test_display(self):
  seen=0
  for site in sites:
   ref=X/'native11'/site;mp=ref/'rt/manifest.json';geo=ref/'geometry.json';want={k for k,v in load(geo)['selected'].items()if v=='canopy'}
   if not want:continue
   st={k:v['meta']['parent']for k,v in load(mp)['entities'].items() if v['kind']=='trunk' and v['meta']['parent']in want};target=X/'stemstudy12/display'/(site+'.npz');self.assertTrue(target.exists(),'missing final stem triangles from cold read');z=np.load(target);self.assertEqual(str(z['model']),sha(ref/'model.blend'));self.assertEqual(str(z['code']),sha(X/'checks/displaystem12.py'));self.assertEqual(str(z['manifest']),sha(mp));self.assertEqual(str(z['plan']),sha(geo));self.assertEqual(set(st),{k[1:]for k in z.keys()if k.startswith('vT')});seen+=len(st)
   for k in st:
    v=z['v'+k];tri=z['f'+k];self.assertEqual(v.shape[1],3);self.assertEqual(tri.shape[1],3);self.assertTrue(np.isfinite(v).all()and len(tri)>0 and tri.min()>=0 and tri.max()<len(v))
  print('STEMS',seen);self.assertEqual(seen,75)
if __name__=='__main__':unittest.main()
