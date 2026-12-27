from core import *
import sys,numpy as np,unittest
from pathlib import Path
X=Path(__file__).resolve().parents[1]; Q=X/'landexp'/sys.argv[1]
class Shape(unittest.TestCase):
 def test_upper(self):
  for s in ['b_block','reservoir']:
   with self.subTest(site=s):
    d=Q/s;self.assertTrue((d/'surface.npz').exists(),'no regraded face trial');t=np.load(X/'motion'/s/'interp.npz');g=np.load(Path('ground_d/out')/s/'Terrain.npz');base=g['v'].astype('f4');old=t['v'];p=np.load(d/'surface.npz');w=p['v'];a=load(d/'metrics.json');self.assertEqual(a['out'],sha(d/'surface.npz'));self.assertEqual(a['source'],sha(X/'motion'/s/'interp.npz'));self.assertEqual(a['script'],sha(X/'land/grade10.py'));self.assertTrue(np.array_equal(w[t['fixed']],base[t['fixed']]));self.assertTrue((w[:,2]<=old[:,2]).all());self.assertLess(float(np.linalg.norm(w[:,:2]-base[:,:2],axis=1).max()),.1851);self.assertLess(float(abs(w[:,2]-base[:,2]).max()),.0951);self.assertTrue(a['topology']['single_sheet']);self.assertFalse(any(a['topology'][q]for q in ['degenerate_faces','nonmanifold_vertices','self_intersections']));f=g['f'];sel=np.any(w!=old,1)[f].any(1);self.assertTrue(np.array_equal(sel,p['changed']));self.assertFalse((sel&(g['evidence']==0)).any());self.assertGreater(int(sel.sum()),0);v=f[t['vertical']];
    def normals(u,r):
     x=u[r].astype('f8');return np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
    n=normals(w,v);orig=normals(old,v);self.assertTrue((n[:,2]>=0).all());self.assertTrue((normals(w,f[~t['vertical']])[:,2]>0).all());self.assertLess(float(np.linalg.norm(n[n[:,2]==0],axis=1).sum()),float(np.linalg.norm(orig,axis=1).sum()));
    for start in [base,old]:
     ids=f[np.any(w!=start,1)[f].any(1)];delta=(w[ids].astype('f8')-start[ids]);a0=normals(start,ids);a1=normals(w,ids);a2=normals((w.astype('f8')+start)*.5,ids)*2-(a0+a1)*.5;self.assertLessEqual(max(float(np.sum(u[:,None,:]*delta,2).max())for u in (a0,a1,a2)),1.e-12)
    print('REAL TAPER',s,sel.sum(),(n[:,2]>0).sum(),len(v))
 def test_focus(self):
  for r in load(X/'private/robust9/registry.json'):
   with self.subTest(key=r['key']):
    d=Q/r['site'];self.assertTrue((d/'metrics.json').exists(),'no focus ledger');q=load(d/'metrics.json')['roi'][r['key']];self.assertLess(q['vertical_after_m2'],q['vertical_before_m2'])
if __name__=='__main__':unittest.main(argv=sys.argv[:1])
