from pathlib import Path
import hashlib,json,unittest
P=Path(__file__).resolve().parents[1]/'private';load=lambda f:json.loads((P/f/'records.json').read_text())
class Spare(unittest.TestCase):
 def test_distinct(self):
  self.assertTrue((P/'complement/records.json').exists(),'no additional views');a={t['id']:t for t in load('water') if not t['id'].startswith('H')};b=load('complement');self.assertEqual(len(b),6);self.assertEqual({k['id']for k in b},set(a))
  for t in b:
   key=t['id'];self.assertEqual(t['xyz'],a[key]['xyz']);self.assertEqual(t['cells'],a[key]['cells']);self.assertGreaterEqual(t['min_deg'],10);self.assertEqual(len(t['images']),3);self.assertEqual(len({x['sensor']for x in a[key]['images']+t['images']}),6);self.assertTrue(all(x['ncc']>.5 and x['role']=='modeling' and (x['depth_minus_target_m']or 0)>-.65 for x in t['images']));self.assertEqual(t['sha256'],hashlib.sha256((P/'complement'/t['file']).read_bytes()).hexdigest())
if __name__=='__main__':unittest.main()
