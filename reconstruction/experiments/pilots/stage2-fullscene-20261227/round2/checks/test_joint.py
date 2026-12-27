from core import *
import unittest
class Joints(unittest.TestCase):
 def test_mounted(self):
  ds=Path(os.environ['FIT']);q=load(ds/'patch.json');self.assertTrue([x for x in q['extras'] if x['kind']=='fence'],'no verified rail');
  for x in q['extras']:
   if x['kind']=='fence':
    fit=x['evidence']['fit'];self.assertEqual(len(fit['end_clearance']),2*fit['bays']);self.assertLess(max(fit['end_clearance']),.005);self.assertTrue(x['evidence']['display_check']['closed']);self.assertFalse(x['evidence']['display_check']['intersect'])
if __name__=='__main__':unittest.main()
