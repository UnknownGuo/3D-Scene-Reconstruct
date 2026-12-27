from core import *
from pathlib import Path
from rtmodel import readmesh,digest
import numpy as np,unittest,sys
X=Path(__file__).resolve().parents[1];B=X/'native11';R=X/'stemstudy12';data=load(R/'fit13.json');s=sys.argv[1];sys.argv=sys.argv[:1];D=X/'stem13'/s
class Fit(unittest.TestCase):
 def test_dual(self):
  self.assertTrue((D/'verdict.json').exists(),'no cold support repair');v=load(D/'verdict.json');self.assertEqual(v['code'],sha(X/'checks/apply13.py'));self.assertEqual(v['blend'],sha(D/'model.blend'));self.assertEqual(v['base'],sha(B/s/'model.blend'));self.assertEqual(v['plan'],sha(R/'fit13.json'));self.assertEqual(v['before_after_errors'],[]);self.assertEqual(len(v['changed']),10);self.assertEqual(len(v['samples']),75);self.assertEqual(set(v['samples']),set(data['rows']));self.assertEqual(v['export'],sha(D/'cold.npz'));self.assertTrue(v['neighbors']>5000);z=np.load(D/'cold.npz');self.assertLess(v['maxworld'],.00001)
  for scope in ('rt','welded/rt'):
   d=D/scope;p=d/'manifest.json';self.assertTrue(p.exists(),'missing actual RT layer');m=load(p);old=load(B/s/scope/'manifest.json');self.assertEqual(m['face_hash'],old['face_hash']);self.assertEqual(m['face_count'],old['face_count']);self.assertEqual(m['bundle']['display'],v['blend']);self.assertEqual(m['bundle']['stem_map'],sha(D/'verdict.json'));self.assertEqual(m['bundle']['producer'],sha(X/'join/stem13.py'));self.assertEqual(sha(d/'faces.bin'),old['face_hash']);self.assertEqual(sha(p),load(d.parent/'rt_check.json')['file_sha256']['manifest.json']);self.assertTrue(load(d.parent/'rt_check.json')['all_indices_bitwise']);count=0
   for a,b in zip(m['objects'],old['objects'],strict=True):
    if a['id']not in v['samples']:self.assertEqual(a,b);continue
    k=a['id'];x,f=readmesh(d/a['mesh']);self.assertTrue(np.array_equal(x,z['v'+k]));self.assertTrue(np.array_equal(f,z['f'+k]));self.assertEqual(digest(x),a['xyz_sha256']);count+=1
   self.assertEqual(count,75);print('COLD DUAL',scope,count)
if __name__=='__main__':unittest.main()
