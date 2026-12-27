from pathlib import Path
import sys,numpy as np,json,unittest
X=Path(__file__).resolve().parents[1];B=X.parent/'round2';sites=sys.argv[2:];mode=sys.argv[1]
class Envelope(unittest.TestCase):
 def test_limits(self):
  for s in sites:
   with self.subTest(site=s):
    original=np.load(B/'ground_d/out'/s/'Terrain.npz');f=original['f'];v=original['v'].astype('f4');x=np.load(X/mode/s/'interp.npz');p=x['v'];self.assertTrue(np.array_equal(v[f[original['evidence']==0]],p[f[original['evidence']==0]]),'direct support altered');self.assertTrue(np.all(p[:,2]<=v[:,2]),'surface raised');side=f[x['vertical']];n=np.cross(*np.diff(v[side].astype('f8'),axis=1).transpose(1,0,2))[:,:2];offset=(p[side,:2]-v[side,:2]);self.assertTrue((np.sum(offset*n[:,None],axis=2)<=1.e-10).all(),'high side encroachment');self.assertTrue(np.any(p[:,2]!=v[:,2]));self.assertTrue(np.any(p[:,:2]!=v[:,:2]))
if __name__=='__main__':unittest.main(argv=[sys.argv[0]])
