from core import *
import unittest
class Missing(unittest.TestCase):
 def test_retest(self):
  for site in os.getenv('TEST_SITES',' '.join(sites)).split():
   d=Path('assembled_g2')/site;f=d/'eaves/plan.json';q=load(f);fail={};
   for row in q['edges']:
    if 'probe' not in row:continue
    p=f.parent/(row['name']+'.json');self.assertTrue(p.exists(),str(p));x=load(p);self.assertEqual(x['plan'],sha(f));self.assertEqual(x['probe'],row['probe']);
    if x['drop']:fail[x['name']]=p
   if not fail:continue
   g=Path('review/joined')/(site+'.json');self.assertTrue(g.exists(),'missing joined control '+site);a=load(g);self.assertEqual(a['plan'],sha(f));self.assertEqual(a['code'],sha('review/perface.py'));self.assertEqual(set(a['materials']),set(q['ids']));self.assertCountEqual([x['key']for x in a['edge']],list(fail));
   for t in a['edge']:
    p=fail[t['key']];self.assertEqual(t['source'],sha(p));self.assertTrue(t['current']['pass_physics'],t['key']);self.assertTrue(np.isfinite(t['current']['best']['gain_db']));self.assertEqual(t['current']['samples'],load(p)['trials']['welded']['samples']);self.assertEqual(t['current']['seed'],load(p)['trials']['welded']['seed'])
if __name__=='__main__':unittest.main()
