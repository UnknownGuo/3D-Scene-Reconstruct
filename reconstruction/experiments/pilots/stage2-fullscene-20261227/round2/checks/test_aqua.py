from core import *
import unittest
class Spectra(unittest.TestCase):
 def test_evidence(self):
  for s in sites:
   f=Path(os.getenv('AQ','water/bound'))/s/'patch.json';self.assertTrue(f.exists(),'missing bound semantic carrier');d=load(f);audit=load(Path('water/out')/s/'audit.json');self.assertEqual(len(d['extras'])+len(d['rejected']),len(audit['patches']))
   for t in d['extras']:
    self.assertTrue(t['rt_omit']);self.assertEqual(t['material'],'water');self.assertTrue(t['evidence']['support_area_fraction']>.999);self.assertEqual(t['evidence']['status'],'inferred_spectral_only');self.assertIsNone(t['evidence']['confirmed_semantic']);self.assertGreaterEqual(t['evidence']['min_votes'],3);self.assertTrue((f.parent/t['mesh']).is_file())
if __name__=='__main__':unittest.main()
