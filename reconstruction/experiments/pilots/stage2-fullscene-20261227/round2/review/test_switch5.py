from core import *
import unittest
class FullMask(unittest.TestCase):
 def test_complete(self):
  for s in os.getenv('TEST_SITES',' '.join(sites)).split():
   with self.subTest(site=s):
    f=Path('audit/switch5',s+'.json');self.assertTrue(f.is_file(),'no exhaustive provenance test');reg=load(f);d=Path('assembled_d5',s);m=load(d/'rt/manifest.json');self.assertEqual(reg['hash'],sha(d/'model.blend'));self.assertEqual(reg['radio'],sha(d/'rt/manifest.json'));self.assertEqual(reg['code'],sha('review/switch5.py'));self.assertEqual(set(reg['ids']),set(m['entities']));self.assertEqual(set(reg['tests']),set(m['source_labels']));self.assertFalse(reg['errors']);self.assertTrue(reg['can_restore']);self.assertTrue(all(x['tested']==len(reg['ids']) for x in reg['tests'].values()))
if __name__=='__main__':unittest.main()
