from core import *
import unittest
class TestFull(unittest.TestCase):
 def test_edges(self):
  for s in os.environ.get('TEST_SITES',' '.join(sites)).split():
   with self.subTest(site=s):
    root=Path('assembled_g2')/s;p=root/'eaves/plan.json';plan=load(p);asked=[x for x in plan['edges'] if 'probe' in x];reg=[]
    self.assertEqual(plan['radio'],sha(root/'rt/manifest.json'));self.assertEqual(plan['welded'],sha(root/'welded/rt/manifest.json'));self.assertEqual(plan['code'],sha('review/edges2.py'))
    dst=Path('review/continuity')/s;self.assertEqual({p.stem for p in dst.glob('B*.json')},{x['name']for x in asked},'missing continuous ITU trials');self.assertTrue((dst/'bound.json').is_file());m=load(dst/'bound.json');self.assertEqual(m['plan'],sha(p));self.assertEqual(m['source'],sha('review/continuous.py'));self.assertEqual(m['itu'],sha('review/perface.py'));self.assertEqual(m['loader'],sha('review/itu_load.py'));self.assertEqual(set(m['materials']),set(plan['ids']))
    for x in asked:
     n=x['name'];b=load(p.parent/(n+'.json'));v=load(dst/(n+'.json'));self.assertEqual(v['plan'],sha(p));self.assertEqual(v['binding'],sha(dst/'bound.json'));self.assertEqual(v['probe'],x['probe']);self.assertEqual(b['probe'],x['probe']);self.assertEqual(b['plan'],sha(p));q=x['probe']
     for mode,t in dict(**b['trials'],**v['trials']).items():
      if 'samples'in t:self.assertEqual((t['samples'],t['seed'],t['free_edges']),(plan['samples'],plan['seed'],mode in ('on','joined_on')))
      if not t['pass_physics']:continue
      a=t['best'];self.assertIn(a.get('parent_primitive',a['primitive']),(q['primitive'],q['wall_primitive']));self.assertLess(np.linalg.norm(np.subtract(a['point'],q['target'])),.02);self.assertLess(a['length_error_m'],.02);self.assertTrue(np.isfinite(a['gain_db']));self.assertTrue(0<a['delay_ns']<np.inf)
     for mode in ('joined_on','joined_off'):
      if b['trials']['welded']['pass_physics'] and not v['trials'][mode]['pass_physics']:reg.append([n,mode])
    self.assertEqual(reg,[],str(reg[:4]))
if __name__=='__main__': unittest.main()
