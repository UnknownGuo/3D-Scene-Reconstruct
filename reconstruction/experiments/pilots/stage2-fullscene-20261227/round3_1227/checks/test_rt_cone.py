from core import *
from rtmodel import readmesh,validate_xml,digest
from pathlib import Path
import numpy as np,sys,unittest
X=Path(__file__).resolve().parents[1];root=X/sys.argv[1];namesites=sys.argv[2:];sys.argv[1:]=[]
class Radio(unittest.TestCase):
 def test_parts(self):
  self.assertTrue(namesites)
  for s in namesites:
   with self.subTest(site=s):
    trial=root/s/'rt';source=Path('assembled_d5',s,'rt');self.assertTrue((trial/'scene.xml').is_file(),'no trial export');info=load(trial/'manifest.json');validate_xml(trial,info['objects']);tt=info['terrain'];v,f=readmesh(trial/tt['file']);self.assertEqual(digest(v),tt['xyz_sha256']);self.assertEqual(digest(f),tt['tri_sha256']);t=np.load(X/'motion'/s/'interp.npz');self.assertTrue(np.array_equal(t['v'],v));index=np.load(trial/'topology/surface.npz');seen=np.zeros(len(f),int);self.assertEqual(sha(trial/'materials.json'),sha(source/'materials.json'));self.assertEqual(sha(trial/'faces.bin'),sha(source/'faces.bin'));self.assertEqual(info['acceptance']['verdict'],'HOLD')
    for o in info['objects']:
     fn=trial/o['mesh']
     if o['kind']!='terrain':self.assertEqual(sha(fn),sha(source/o['mesh']));continue
     a,b=readmesh(fn);self.assertEqual(digest(a),o['xyz_sha256']);self.assertEqual(digest(b),o['tri_sha256']);fid=index[o['id']+'_faces'];seen[fid]+=1;self.assertTrue(np.array_equal(index[o['id']+'_index'][b],f[fid]));self.assertTrue(np.array_equal(a,v[index[o['id']+'_index']]));self.assertTrue((index['material'][fid]==info['material_names'].index(o['material'])).all())
     if o['material']=='water':self.assertEqual(sha(fn),sha(source/o['mesh']))
    self.assertTrue((seen==1).all());self.assertFalse(any(z['id'].startswith(('plant_','AQ_'))for z in info['objects']))
if __name__=='__main__':unittest.main()