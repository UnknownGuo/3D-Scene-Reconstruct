from core import *
import unittest
class Original(unittest.TestCase):
 def test_cascade(self):
  q=Path(os.environ['CASCADE']);self.assertTrue((q/'assembly/qa.json').is_file(),'no cold export from raw cloud');m=load(q/'semantic.json');self.assertEqual(set(x['name'] for x in m['frames']),set(load(q/'undistorted.json')['images']));self.assertEqual(len(m['frames']),load(q/'proof.json')['registered']);self.assertTrue((q/'assembly/Scene.blend').stat().st_size>0);self.assertEqual(sha(q/'assembly/solids.npz'),load(q/'assembly/coarse.json')['mesh_sha']);self.assertEqual(load(q/'fusion.json')['cloud'],sha(q/'mvs/fused.ply'))
if __name__=='__main__':unittest.main()
