from core import *
import unittest
class Visibility(unittest.TestCase):
 def test_geometry_receipt(self):
  for k in ['shore','riser','car']:
   with self.subTest(camera=k):
    base=Path('private/clean5');card=next(x for x in load(base/'registry.json')if x['key']==k);s=card['site'];g=Path('ground_d/out',s);p=Path('audit/visible7all');f=p/(k+'.json');self.assertTrue(f.is_file(),'need primary geometry, not an image heuristic');m=load(f);self.assertEqual(sha('review/visible7all.py'),m['code']);self.assertEqual(sha(Path('assembled_d5',s,'model.blend')),m['blend']);self.assertEqual(sha(g/'Terrain.npz'),m['surface']);self.assertEqual(sha(g/'review.npz'),m['review']);self.assertEqual(m['pose'],card['pose_hash']);self.assertEqual(m['image'],sha(base/'after'/(k+'.png')));self.assertEqual(m['map'],sha(p/(k+'.npz')));h=np.load(p/(k+'.npz'));self.assertEqual(h['hit'].shape,tuple(reversed(card['size'])));self.assertEqual(m['n'],int(np.prod(card['size'])));self.assertEqual(m['n'],m['miss']+m['object']+m['terrain']);self.assertGreater(m['terrain'],0);self.assertTrue(m['terrains']==1 and m['objects']>1);self.assertGreater(m['visible_breaks'],0);self.assertEqual(m['visible_breaks'],sum(m['reasons'].values()));self.assertEqual(m['visible_breaks'],sum(m['pairs'].values()));self.assertEqual(m['terrain'],int((h['hit']>=0).sum()));self.assertTrue((h['hit'][h['hit']>=0]<len(np.load(g/'Terrain.npz')['f'])).all());self.assertEqual(m['visible_breaks'],int((h['x']!=0).sum()+(h['y']!=0).sum()))
 def test_overlay(self):
  for k in ['shore','riser','car']:
   p=Path('audit/visible7all');f=p/(k+'-overlay.json');self.assertTrue(f.is_file(),'need readable overlay');m=load(f);self.assertEqual(m['input'],sha(p/(k+'.json')));self.assertEqual(m['visible'],sha(p/(k+'-overlay.png')));self.assertEqual(m['code'],sha('review/overlay7.py'));self.assertEqual(m['shape'],[1280,800]);self.assertGreater(m['shown'],0)
if __name__=='__main__':unittest.main()
