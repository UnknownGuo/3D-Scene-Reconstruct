from core import *
import unittest
class Fittings(unittest.TestCase):
 def test_actual_floor(self):
  x=Path(os.environ['FIT']);self.assertTrue((x/'patch.json').is_file(),'new support audit missing');a=load(x/'patch.json');old=load(Path('fixtures/out')/a['site']/'patch.json');self.assertEqual(sorted([r['id'] for r in a['extras']+a['reject']]),sorted([r['id']for r in old['extras']]))
  for row in a['extras']:
   self.assertEqual(row['topology'],'open_template');self.assertTrue(row['evidence']['rt_check']['closed']);self.assertFalse(row['evidence']['rt_check']['intersect']);self.assertLessEqual(max(abs(g) for g in row['evidence']['local_gap_m']),.005);self.assertEqual(len(row['feet_xyz']),len(row['evidence']['local_gap_m']));self.assertTrue(row['evidence']['contact_recovered']);self.assertEqual(row['evidence']['mesh_sha'],sha(x/row['mesh']))
if __name__=='__main__':unittest.main()
