from core import *
import unittest
class Mix(unittest.TestCase):
 def test_representatives(self):
  for s in os.getenv('TEST_SITES',' '.join(sites)).split():
   with self.subTest(site=s):
    d=Path('assembled_d5',s);p=Path('review/links5',s+'.json');self.assertTrue(p.is_file(),'no fixed + specular test of facewise path');a=load(p);base=load(d/'rf.json');self.assertEqual(a['rf'],sha(d/'rf.json'));self.assertEqual(a['source'],sha('review/links5.py'));self.assertEqual(a['scene'],sha(d/'rt/manifest.json'));self.assertEqual(a['binding'],sha(Path('review/ct5',s,'bound.json')));self.assertEqual([(x['object'],x['kind']) for x in base['fixed']],[(x['object'],x['kind'])for x in a['fixed']]);self.assertEqual([(x['component'],t['seed']) for x in base['specular'] for t in x['trials']],[(x['id'],x['seed'])for x in a['spec']]);
    for x in a['fixed']+a['spec']+a['reindex']:
     if x['original']:
      self.assertTrue(x['pass'],str(x['object']));self.assertTrue(np.isfinite(x['diff_db']));self.assertTrue(np.isfinite(x['diff_ns']));self.assertLess(abs(x['diff_ns']),2*.02/0.299792458)
      if 'id'in x:self.assertLess(abs(x['diff_db']),.001)
if __name__=='__main__':unittest.main()
