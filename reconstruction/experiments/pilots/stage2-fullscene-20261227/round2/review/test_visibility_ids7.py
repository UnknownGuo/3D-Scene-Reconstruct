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
 def test_identical_primary_ids(self):
  for key in ['car','shore','riser']:
   with self.subTest(camera=key):
    a=np.load(Path('audit/visible7',key+'.npz'));b=np.load(Path('audit/visible7all',key+'.npz'));self.assertTrue(np.array_equal(a['hit'],b['hit']),'first face ID differs: '+key)
 def test_independent_transitions(self):
  for key in ['car','shore','riser']:
   with self.subTest(camera=key):
    p=Path('audit/visible7all');a=np.load(Path('audit/visible7',key+'.npz'));b=np.load(p/(key+'.npz'));q=load(p/(key+'.json'));self.assertEqual(sha(Path('audit/visible7',key+'.npz')),q['frustum_control']);self.assertEqual(q['different_hits'],int((a['hit']!=b['hit']).sum()));self.assertTrue(np.array_equal(a['x'],b['x']) and np.array_equal(a['y'],b['y']));out=p/(key+'-overlay.json');self.assertTrue(out.exists(),'missing quantitative overlay');r=load(out);self.assertEqual(len(r['changes']),q['different_hits']);self.assertTrue(all(t['shared_edge']and t['equal_semantics'] and t['brute']in [t['local'],t['full']]for t in r['changes']))
if __name__=='__main__':unittest.main()
