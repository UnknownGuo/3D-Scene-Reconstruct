from pathlib import Path
import numpy as np
import unittest, json, os
from core import sites
class Surfaces(unittest.TestCase):
 def test_audit_water(self):
  for site in sites:
   with self.subTest(site=site):
    f=Path(os.getenv('WATER','water/out'))/site/'audit.json'
    self.assertTrue(f.is_file(),f'no independent water evidence for {site}')
    d=json.loads(f.read_text()); a=np.load('../terrain/out_v2/'+site+'/review.npz');wet=a['before']==6
    self.assertEqual(d['water_cells'],int(wet.sum()))
    self.assertEqual(d['confirmed_false_pillars_remaining'],0)
    self.assertEqual(d['unscreened_interior_cells'],0)
    for x in d['patches']:
     self.assertGreaterEqual(x['views_min'],3);self.assertGreaterEqual(len(x['frames']),3);self.assertGreater(x['area_m2'],0)
     self.assertTrue(x['inferred']);self.assertTrue(all(f['role']=='modeling' and len(f['sha256'])==64 for f in x['frames']))
if __name__=='__main__':unittest.main()
