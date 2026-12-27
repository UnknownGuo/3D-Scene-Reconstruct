from core import *
from pathlib import Path
import unittest,sys,numpy as np
X=Path(__file__).resolve().parents[1];src=Path('ground_d/out')
class Upper(unittest.TestCase):
 def test_velocity(self):
  for s in sys.argv[2:]:
   with self.subTest(site=s):
    p=np.load(src/s/'Terrain.npz');x=p['v'].astype('f4');f=p['f'];q=np.load(X/sys.argv[1]/s/'interp.npz');y=q['v'];idx=np.unique(np.flatnonzero(((x!=y)[:,:2].any(1))[f].any(axis=1)));self.assertGreater(len(idx),0);tri=f[idx];a=x[tri].astype('f8');b=y[tri].astype('f8');d=b-a
    def sweep(t):
     z=a+t*d;N=np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]);return (N[:,None]*d).sum(2)
    lower=sweep(0);upper=sweep(1);middle=2*sweep(.5)-(lower+upper)/2;raised=np.maximum.reduce([lower,upper,middle]);bad=int((raised>1.e-12).any(1).sum());print(s,len(tri),bad);self.assertEqual(bad,0,'outward motion at moving triangle')
if __name__=='__main__':unittest.main(argv=sys.argv[:1])
