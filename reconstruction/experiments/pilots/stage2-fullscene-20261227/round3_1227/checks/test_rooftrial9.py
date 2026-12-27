from core import *
from pathlib import Path
from rtmodel import FACETS,readmesh,digest
import sys,unittest,numpy as np
X=Path(__file__).resolve().parents[1];D=X/'archlab'/sys.argv[1];M=load(X/'private/facades/manifest.json')
class Material(unittest.TestCase):
 def test_change(self):
  self.assertTrue((D/'votes.json').exists(),'missing photo triage');plan=load(D/'votes.json');self.assertEqual(len(plan),7);self.assertEqual(sum(bool(row['use']) for row in plan.values()),3);total=0
  for s in sorted({q['site']for q in plan.values() if q['use']}):
   d=D/s;before=X/'matched9'/s;self.assertTrue((d/'reopen.json').is_file(),'missing mesh readback');p=load(d/'reopen.json');self.assertEqual(p['model'],sha(d/'model.blend'));self.assertEqual(p['base'],sha(before/'model.blend'));self.assertEqual(p['votes'],sha(D/'votes.json'));self.assertEqual(p['neighbors_changed'],0);self.assertTrue((d/'rt_check.json').exists());rt=d/'rt';c=load(d/'rt_check.json');self.assertTrue(c['all_indices_bitwise']and c['all_positions_bitwise']);h=load(rt/'manifest.json');old=load(before/'rt/manifest.json');self.assertEqual(h['bundle']['display'],p['model']);self.assertEqual(h['face_count'],old['face_count']);self.assertEqual(sha(rt/'faces.bin'),h['face_hash']);z=np.memmap(rt/'faces.bin',dtype=FACETS,mode='r');by={i['id']:i for i in h['objects']};prior={i['id']:i for i in old['objects']};members=np.load(rt/'topology/split_membership.npz');ids=set(p['changed']);self.assertEqual(ids,set(h['split_entities'])-set(old['split_entities']));
   for k in ids:
    tag=s+'/'+k;q=plan[tag];a=M[tag];self.assertEqual(q['faces'],a['faces']);self.assertTrue(q['use']);self.assertEqual(q['grade'],'inferred');self.assertEqual(len(set(n for pair in a['pairs']for n in pair['names'])),4);v,f=readmesh(before/'rt'/prior[k]['mesh']);out=np.empty(len(f),FACETS);seen=np.zeros(len(f),'i4')
    for name in h['entities'][k]['children']:
     j=members[name+'_face'];g=by[name];u,t=readmesh(rt/g['mesh']);self.assertTrue(np.array_equal(u[t],v[f[j]]));seen[j]+=1;out[j]=z[g['face_start']:g['face_start']+len(j)]
    self.assertTrue(np.all(seen==1));self.assertEqual(digest(out),p['changed'][k]);self.assertEqual(np.flatnonzero(out['material']==h['material_names'].index(q['material'])).tolist(),q['faces']);total+=len(q['faces'])
   for k,o in prior.items():
    if k not in ids:self.assertTrue(all(o[t]==by[k][t]for t in ['xyz_sha256','tri_sha256','face_labels_sha256','material']))
  self.assertEqual(total,33)
if __name__=='__main__':unittest.main(argv=['arm'])
