from core import *
from pathlib import Path
import sys,unittest,numpy as np
from rtmodel import FACETS,readmesh,digest,validate_xml
X=Path(__file__).resolve().parents[1];D=X/sys.argv[1];anchor=X/'joined8'
class Match(unittest.TestCase):
 def test_export(self):
  tally=0
  for s in sites:
   a=D/s;b=anchor/s;self.assertTrue((a/'rt/manifest.json').exists(),s+' no aligned RT');maps=load(a/'geometry.json');plan=load(b/'delta.json');new={r['id'] for r in plan['lamp']['records']if r['changed']};self.assertEqual(new,{k for k,r in maps['selected'].items()if r=='lamp'});tally+=len(new);self.assertEqual(sha(b/'model.blend'),sha(a/'model.blend'));self.assertEqual(sha(a/'model.blend'),maps['display'])
   for scope in ('rt','welded/rt'):
    t=a/scope;q=b/scope;n=load(t/'manifest.json');m=load(q/'manifest.json');self.assertEqual(sha(t/'faces.bin'),n['face_hash']);self.assertEqual(n['object_count'],m['object_count']);self.assertEqual(n['terrain'],m['terrain']);self.assertEqual(n.get('split_entities'),m.get('split_entities'));self.assertEqual(n['material_names'],m['material_names']);validate_xml(t,n['objects']);self.assertTrue(load(t.parent/'rt_check.json')['all_indices_bitwise']);self.assertTrue(load(t.parent/'rt_check.json')['all_positions_bitwise']);N=np.memmap(t/'faces.bin',dtype=FACETS,mode='r');self.assertEqual(len(N),n['face_count']);i=0
    for z,o in zip(m['objects'],n['objects'],strict=True):
     k=o['id'];self.assertEqual(o['face_start'],i);i+=o['faces'];self.assertEqual(z['id'],k);self.assertEqual(z['material'],o['material']);se=N[o['face_start']:i];self.assertEqual(digest(np.array(se)),o['face_labels_sha256'])
     if k not in maps['selected']:
      for key in ['xyz_sha256','tri_sha256','face_labels_sha256','material','faces']:self.assertEqual(z[key],o[key])
      continue
     u,f=readmesh(t/o['mesh']);up=np.load(a/'pair'/(k+'.npz'));self.assertTrue(np.array_equal(u,up['v'])and np.array_equal(f,up['f']));self.assertTrue(np.all(se['evidence']==1));self.assertEqual(n['entities'][k]['source_hash'],sha(a/'pair'/(k+'.npz')))
    self.assertEqual(i,n['face_count'])
  self.assertEqual(tally,106)
if __name__=='__main__':unittest.main(argv=['pair'])
