from core import *
from pathlib import Path
import unittest,numpy as np,sys
X=Path(__file__).resolve().parents[1];Z=X/'landexp/fillet12b'
class Fillet(unittest.TestCase):
 def test_shape(self):
  for s in ('b_block','reservoir'):
   with self.subTest(s=s):
    p=Z/s;self.assertTrue((p/'metrics.json').is_file(),'missing cliff ablation');t=load(p/'metrics.json');g=np.load(Path('ground_d/out')/s/'Terrain.npz');b=np.load(X/'motion'/s/'interp.npz');o=b['v'];base=g['v'].astype('f4');a=np.load(p/'surface.npz');v=a['v'];self.assertEqual(t['out'],sha(p/'surface.npz'));self.assertEqual(t['script'],sha(X/'land/fillet12b.py'));f=g['f'];self.assertTrue(np.array_equal(o[:,:2],v[:,:2]));self.assertTrue(np.array_equal(o[b['fixed']],v[b['fixed']]));self.assertTrue(np.array_equal(o[f[g['evidence']==0]],v[f[g['evidence']==0]]));self.assertTrue((v[:,2]<=o[:,2]).all());self.assertLessEqual(float(np.max(base[:,2]-v[:,2])),.0951);self.assertGreater(np.sum(v[:,2]<o[:,2]),0);self.assertTrue(t['topology']['single_sheet']);self.assertFalse(any(t['topology'][k] for k in ['degenerate_faces','nonmanifold_vertices','self_intersections']));self.assertTrue((a['changed']==(v[f]!=o[f]).any((1,2))).all());self.assertTrue((~a['blend']|b['vertical']).all());self.assertFalse(a['blend'][a['rigid']].any());self.assertGreater(a['blend'].sum(),0);self.assertTrue(np.array_equal(v[f[a['rigid']]],o[f[a['rigid']]]));self.assertLess(t['whole']['area_after'],t['whole']['area_before']);print(s,t['whole'])
if __name__=='__main__':unittest.main()
