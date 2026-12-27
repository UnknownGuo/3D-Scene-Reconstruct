import unittest,numpy as np,importlib.util
class Levels(unittest.TestCase):
 def test_vertical_face_slope_and_void(self):
  self.assertIsNotNone(importlib.util.find_spec('uppergrid'),'no candidate terrain sampler')
  from uppergrid import compute
  v=np.array([[0,0,0],[3,0,3],[0,3,0],[0,0,1],[3,0,4]],float); f=np.array([[0,1,2],[0,1,3],[1,4,3]])
  lo,hi=compute(v,f,[0,0],(4,4),1); self.assertAlmostEqual(hi[0,0],2);self.assertAlmostEqual(hi[0,2],4);self.assertAlmostEqual(hi[1,0],1);self.assertTrue(np.isnan(hi[3,3]));self.assertAlmostEqual(lo[0,2],2)
if __name__=='__main__':unittest.main()
