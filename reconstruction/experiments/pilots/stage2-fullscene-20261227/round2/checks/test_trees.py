from pathlib import Path
import json,numpy as np,trimesh,unittest,os,hashlib
class Test(unittest.TestCase):
 def test_library(self):
  lib=Path(os.getenv('TREES','trees/library'));forms={}
  for p in sorted(lib.glob('*.crown.npz')):
   z=np.load(p);m=json.loads(str(z['meta']));v=z['v'];f=z['f'];self.assertEqual(m['license'],'CC0-1.0');self.assertEqual(m['unit'],'m');self.assertTrue(np.allclose((v.max(0)+v.min(0))[:2],0,atol=.0001) and abs(v[:,2].min())<1e-5);self.assertTrue(trimesh.Trimesh(v,f,process=False).is_volume);forms[m['source_sha256']]=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
  self.assertGreaterEqual(len(set(forms.values())),3);self.assertLessEqual(len(forms),5)
if __name__=='__main__': unittest.main()
