from core import *
from pathlib import Path
import numpy as np,unittest,sys
X=Path(__file__).resolve().parents[1];D=X/'landexp'/sys.argv[1];F=X/'private/joint_view';names=('car','shore','natural','riser','shoal')
class Local(unittest.TestCase):
 def test_shape(self):
  for r in load(F/'registry.json'):
   if r['key']not in names:continue
   s=r['site'];d=D/s;self.assertTrue((d/'metrics.json').is_file(),'missing gradient reconstruction');a=load(d/'metrics.json');self.assertTrue(a['fixed_ok'] and a['terrain_pinned'] and a['bounded'] and a['no_inversion']);self.assertEqual(a['topology']['self_intersections'],0);self.assertEqual(a['source'],sha(X/'motion'/s/'Terrain.npz'));self.assertEqual(a['out'],sha(d/'surface.npz'));g=a['targets'][r['key']];print(r['key'],g)
   with self.subTest(key=r['key']):self.assertLess(g['after'],g['before']);self.assertLessEqual(g['p90_after'],g['p90_before'])
if __name__=='__main__':unittest.main(argv=['trial'])
