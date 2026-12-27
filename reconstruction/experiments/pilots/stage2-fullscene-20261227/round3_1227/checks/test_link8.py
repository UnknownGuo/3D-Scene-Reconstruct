from core import *
from pathlib import Path
import numpy as np,sys,unittest
from rtmodel import FACETS,digest,readmesh
X=Path(__file__).resolve().parents[1];out=X/sys.argv[1];names=sys.argv[2:];summary={}
class RT(unittest.TestCase):
 def test_sync(self):
  for site in names:
   path=out/site;rt=path/'rt';self.assertTrue((rt/'manifest.json').is_file(),'no merged radio package '+site);a=load(rt/'manifest.json');r=load(path/'delta.json');d=load(path/'verified.json');m=a['material_names'];self.assertEqual(a['bundle']['display'],d['model']);self.assertEqual(a['bundle']['delta'],sha(path/'delta.json'));self.assertEqual(sha(rt/'faces.bin'),a['face_hash']);self.assertEqual(load(path/'load_options.json')['manifest_sha256'],sha(rt/'manifest.json'));self.assertEqual(a['face_count'],sum(t['faces']for t in a['objects']));self.assertEqual(a['object_count'],len(a['objects']));mem=np.load(rt/'topology/split_membership.npz');bank=np.memmap(rt/'faces.bin',mode='r',dtype=FACETS);lookup={o['id']:o for o in a['objects']};q=load(Path('assembled_d5',site,'carrier/rt/manifest.json'));count=0
   for h in q['objects']:
    if h['kind']!='building':continue
    oid=h['id'];count+=1;N=h['faces'];z=np.zeros(N,FACETS);flag=np.zeros(N,'i4');v,f=readmesh(Path('assembled_d5',site,'carrier/rt',h['mesh']))
    for k in a['entities'][oid]['children']:
     ob=lookup[k];ix=mem[k+'_face']if k!=oid else np.arange(N);u,g=readmesh(rt/ob['mesh']);self.assertTrue(np.array_equal(u[g],v[f[ix]]));i=ob['face_start'];z[ix]=bank[i:i+len(ix)];flag[ix]+=1;self.assertTrue(np.all(z['material'][ix]==m.index(ob['material'])))
    self.assertTrue((flag==1).all());self.assertEqual(d['shells'][oid],digest(z),oid)
   self.assertEqual(count,d['n']['buildings']);self.assertEqual(len(a['split_entities']),d['n']['nondefault']);self.assertTrue(np.array_equal(readmesh(rt/a['terrain']['file'])[0],np.load(X/'motion'/site/'interp.npz')['v']))
   for w in r['arch']['extras']:
    self.assertEqual(lookup[w['id']]['material'],'glass');self.assertEqual(a['entities'][w['id']]['meta']['topology'],'open_surface')
   for row in r['lamp']['records']:
    if row['changed']:self.assertEqual(a['entities'][row['id']]['meta']['evidence']['r3_offset_m'],row['offset_m'])
   summary[site]=dict(sha=sha(rt/'manifest.json'),parts=len(a['split_entities']),n=count,objects=a['object_count'],faces=a['face_count']);print('BOUND',site,summary[site]['parts'],flush=True)
  if len(names)==7:self.assertEqual(set(names),set(sites));save(out/'rt_summary.json',summary)
if __name__=='__main__':unittest.main(argv=['rtmerge'])
