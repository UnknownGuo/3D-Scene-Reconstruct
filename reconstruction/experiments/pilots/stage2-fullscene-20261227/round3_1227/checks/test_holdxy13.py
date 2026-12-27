from core import *
from pathlib import Path
from rtmodel import readmesh,digest
import numpy as np,sys,unittest
X=Path(__file__).resolve().parents[1];s=sys.argv[1];sys.argv=sys.argv[:1];D=X/'stem13'/s;B=X/'native11'/s
class Bench(unittest.TestCase):
 def test_frozen(self):
  n=[];j=load(D/'verdict.json');z=np.load(D/'cold.npz');self.assertEqual(sha(D/'cold.npz'),j['export']);self.assertEqual(sha(D/'model.blend'),j['blend']);self.assertEqual(sha(B/'model.blend'),j['base']);self.assertEqual(sha(X/'checks/apply13.py'),j['code']);self.assertEqual(j['before_after_errors'],[]);self.assertEqual(len(j['changed']),10);self.assertEqual(len(j['samples']),75)
  for side in ('rt','welded/rt'):
   d=D/side;p=d/'manifest.json';self.assertTrue(p.exists(),'missing paired model with frozen RT coordinates');a=load(p);b=load(B/side/'manifest.json');q=load(d.parent/'rt_check.json');self.assertEqual(sha(p),q['file_sha256']['manifest.json']);self.assertTrue(q['all_indices_bitwise']);self.assertEqual(a['bundle']['display'],sha(D/'model.blend'));self.assertEqual(a['bundle']['producer'],sha(X/'join/holdxy13.py'));self.assertEqual(a['bundle']['stem_map'],sha(D/'verdict.json'));self.assertEqual(a['face_hash'],b['face_hash']);self.assertEqual(a['face_hash'],sha(d/'faces.bin'));count=0;mx=[]
   for x,y in zip(a['objects'],b['objects'],strict=True):
    k=x['id']
    if k not in j['samples']:self.assertEqual(x,y);self.assertEqual(sha(d/x['mesh']),sha(B/side/y['mesh']));continue
    u,f=readmesh(d/x['mesh']);v,g=readmesh(B/side/y['mesh']);w=z['v'+k];self.assertTrue(np.array_equal(g,f)and np.array_equal(f,z['f'+k]));self.assertTrue(np.array_equal(v[:,:2],u[:,:2]));low=v[:,2]==v[:,2].min();self.assertTrue(np.array_equal(v[low],u[low]));self.assertTrue(np.array_equal(u[~low,2],w[~low,2]));self.assertEqual(x['xyz_sha256'],digest(u));self.assertTrue(np.array_equal(w[:,:2],np.load(X/'stemstudy12/display'/('a_full.npz'))['v'+k][:,:2]));count+=1;mx.append(float(abs(w-u).max()))
   self.assertEqual(count,75);n.append(max(mx));print('EXACT RT XY AND BASE, DISPLAY TOP',side,count,max(mx))
  self.assertEqual(n[0],n[1])
if __name__=='__main__':unittest.main()
