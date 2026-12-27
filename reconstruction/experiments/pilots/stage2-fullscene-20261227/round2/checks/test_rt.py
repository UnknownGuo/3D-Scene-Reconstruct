import os,unittest,json,sys
from pathlib import Path
import numpy as np
from core import load,sha
from rtmodel import readmesh,FACETS,digest,validate_xml
class Split(unittest.TestCase):
 def test_material(self):
  rt=Path(os.environ['CASE']);src=Path('../candidate_v2')/rt.parent.name/'rt';md=load(rt/'manifest.json');m=load(src/'manifest.json');mats=load(rt/'materials.json');self.assertIn('glass',md['material_names']);self.assertEqual(mats['materials']['metal']['parameters']['conductivity'],1e7)
  validate_xml(rt,md['objects']);self.assertEqual(md['face_hash'],sha(rt/'faces.bin'));self.assertEqual(md['object_count'],len(md['objects']));self.assertEqual(md['entity_count'],len(md['entities']))
  by={x['id']:x for x in md['objects']};bank=np.memmap(rt/'faces.bin',dtype=FACETS,mode='r');old=np.memmap(src/'faces.bin',dtype=FACETS,mode='r');ids=np.load(rt/'topology/split_membership.npz')
  for ob in m['objects']:
   if ob['kind']!='building':continue
   key=ob['id'];v,f=readmesh(src/ob['mesh']);t=old[ob['face_start']:ob['face_start']+len(f)];tags=t.copy();visited=[]
   for k in md['entities'][key]['children']:
    row=by[k];w,g=readmesh(rt/row['mesh']);take=ids[k+'_face'] if k!=key else np.arange(len(f));visited.extend(take.tolist());self.assertTrue(np.array_equal(w[g],v[f[take]]));b=bank[row['face_start']:row['face_start']+len(g)];self.assertTrue(np.all(b['material']==md['material_names'].index(row['material'])));tags['material'][take]=b['material'];self.assertTrue(np.array_equal(tags[take],b));self.assertEqual(digest(b),row['face_labels_sha256'])
   self.assertTrue(np.array_equal(sorted(visited),np.arange(len(f))))
   group=tags['group'].astype(np.int64)*256+tags['role'];mixed=np.unique(group*256+tags['material']).size-np.unique(group).size;self.assertEqual(mixed,0,(key,'mixed semantic groups'))
if __name__=='__main__':unittest.main()
