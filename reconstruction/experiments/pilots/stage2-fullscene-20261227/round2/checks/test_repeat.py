from core import *
import unittest
class Repeat(unittest.TestCase):
 def test_content_not_counts(self):
  p=Path(os.environ['DUP'])/'replay.json';self.assertTrue(p.is_file(),'no empty-root rerun receipt');d=load(p);self.assertTrue(d['input_verified']);self.assertEqual(d['changes'],[]);self.assertGreater(d['files'],10);self.assertEqual(d['cold_geometry_left'],d['cold_geometry_right']);self.assertTrue(d['no_model_network'])
if __name__=='__main__':unittest.main()
