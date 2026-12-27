from core import *
from rtmodel import readmesh,FACETS,digest
from collections import Counter
import unittest
class JointLight(unittest.TestCase):
 def test_pair(self):
  d=Path(os.environ['SCENE']);aux=load(d/'display.json')['extras'];rt=d/'rt';m=load(rt/'manifest.json');by={x['id']:x for x in m['objects']};parents=[x['parent']for x in aux if x['kind']=='mullion'];self.assertGreater(len(parents),0);e=load(d/'proof.json');buildings={v['id']:v for v in e['buildings']}
  for j in parents:
   with self.subTest(parent=j):
    cap=next(x for x in aux if x.get('parent')==j and x['kind']=='skylight');frame=next(x for x in aux if x.get('parent')==j and x['kind']=='mullion');self.assertNotIn(frame['id'],by);self.assertIn(cap['id'],by,'missing physical light');o=by[cap['id']];self.assertEqual(o['radio_material'],'field_glass');self.assertTrue(cap['evidence']['seated']);self.assertFalse(cap.get('rt_omit'));self.assertEqual(set(buildings[j]['roof']),{'roof_metal'});self.assertEqual(buildings[j]['roof_islands_after']['single_triangles'],0);self.assertFalse(any(by[c]['material']=='glass' for c in m['entities'][j]['children']));self.assertGreater(cap['evidence']['agreement'],cap['evidence']['prior_agreement']);u=np.load(cap['mesh']);v,f=readmesh(rt/o['mesh']);self.assertTrue(np.array_equal(f,u['f']));self.assertTrue(np.array_equal(v,u['v'].astype('f4')));self.assertTrue(all(o not in e['major_shape_errors'] for o in [cap['id'],frame['id']]))
if __name__=='__main__':unittest.main()
