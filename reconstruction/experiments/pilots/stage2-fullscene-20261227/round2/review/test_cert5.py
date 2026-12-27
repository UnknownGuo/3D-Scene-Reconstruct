from core import *
import unittest
class Version(unittest.TestCase):
 def test_content(self):
  for s in sites:
   with self.subTest(site=s):
    z=Path('cert5',s+'.json');self.assertTrue(z.is_file(),'no release gate');q=load(z);d=Path('assembled_d5',s);self.assertEqual(q['hashes']['rt/scene.xml'],sha(d/'rt/scene.xml'));self.assertEqual(q['hashes']['rt/topology/split_membership.npz'],sha(d/'rt/topology/split_membership.npz'));self.assertEqual(q['hashes']['rf.json'],sha(d/'rf.json'));self.assertEqual(q['code'],sha('review/cert5.py'));self.assertFalse(q['errors']);self.assertTrue(q['replay']['input_verified']);self.assertEqual(q['replay']['changes'],[]);self.assertEqual(q['edges']['eligible'],len(q['edge_rows']));self.assertEqual(q['edges']['lost'],sum(x['welded'] and not x['on']for x in q['edge_rows']));self.assertEqual(q['edges']['joined_lost'],sum(x['welded'] and not x['joined_on']for x in q['edge_rows']));self.assertTrue(all('gain_diff' in t and 'delay_diff' in t for t in q['edge_rows'] if t['welded'] and t['on']));self.assertEqual(len(q['fixed']),len(load(Path('../terrain/paired_v2',s,'physics.json'))['roof']));self.assertTrue(q['hold'] or not(q['edges']['lost'] or q['edges']['joined_lost'] or q['background']['round2']['dual_view']>q['background']['round1']['dual_view']))
 def test_no_production_regression(self):
  for s in sites:
   with self.subTest(site=s):
    z=Path('cert5',s+'.json');self.assertTrue(z.exists());q=load(z);self.assertEqual(q['hold'],[],'not cleared: '+str(q['hold']))
if __name__=='__main__':unittest.main()
