from core import *
import os,unittest
class Fair(unittest.TestCase):
 def test_tangent(self):
  a=Path('ground/out');b=Path(os.environ['G2']);
  for s in os.getenv('R2_CHECK','reservoir').split():
   with self.subTest(site=s):
    src=load(a/s/'audit.json');dst=load(b/s/'audit.json');u=src['measure']['curves']['round2'];v=dst['measure']['curves']['round2'];self.assertEqual(dst['source_sha256'],src['source_sha256']);self.assertEqual(dst['terrain_qa'],'pass');self.assertTrue(dst['contact_gate']);self.assertEqual((dst['self_intersections'],dst['internal_open_edges'],dst['non_manifold_edges']),(0,0,0));
    for k in ('shoreline','steps','road','green'):
     self.assertLessEqual(v[k]['corners_ge75'],u[k]['corners_ge75'],k);self.assertLessEqual(v[k]['turn_rad'],u[k]['turn_rad']+1e-6,k)
    self.assertLess(v['steps']['turn_rad'],u['steps']['turn_rad'],'residual crease unchanged');
    if u['shoreline']['segments']>0:self.assertLess(v['shoreline']['turn_rad'],u['shoreline']['turn_rad'],'waterline unchanged')
    x=np.load(a/s/'review.npz');y=np.load(b/s/'review.npz');self.assertTrue(np.array_equal(x['after'],y['after']));self.assertTrue(np.array_equal(x['cliff'],y['cliff']));self.assertTrue(np.all(y['locked'][x['locked']]))
if __name__=='__main__':unittest.main()
