from pathlib import Path
import json, os, sys, unittest
class Deliver(unittest.TestCase):
 def test_dual(self):
  p=Path(os.environ['SCENE']);self.assertTrue((p/'model.blend').is_file());f=p/'cold.json';self.assertTrue(f.exists(),'no independent readback');d=json.loads(f.read_text());self.assertEqual(d['site'],p.name);self.assertTrue(d['active_terrain_unique']);self.assertEqual(d['entities'],d['compared']);self.assertTrue(d['motion_roundtrip']);self.assertEqual(d['split_errors'],[]);self.assertFalse(d['missing']);self.assertTrue(d['source_switches']);self.assertTrue(d['terrain_bitwise']);self.assertEqual(d['vehicle_prototypes'],d['vehicle_meshes']);self.assertEqual(d['cold_errors'],0)
if __name__=='__main__':unittest.main()
