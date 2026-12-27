from core import *
import unittest
class Support(unittest.TestCase):
 def test_base(self):
  for s in sites:
   with self.subTest(site=s):
    f=Path('audit/bases5',s+'.json');self.assertTrue(f.is_file(),'need base component audit, not just extrema');d=load(f);p=Path('assembled_d5',s);q=load(p/'proof.json');self.assertEqual(d['mesh'],sha(p/'welded/rt/manifest.json'));self.assertEqual(d['contact'],sha(p/'wall_contacts.npz'));self.assertEqual(d['n'],q['walls_total']);self.assertEqual(sum(t['over'] for t in d['components']),q['wall_positive_5mm']);self.assertEqual(set(x['id']for x in q['buildings']),{x['id']for x in d['components']});self.assertEqual(sum(i['n'] for i in d['components']),d['n']);self.assertEqual(d['code'],sha('review/bases5.py'))
if __name__=='__main__':unittest.main()
