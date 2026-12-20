import numpy as np
import unittest
from water import shore,enclosed
class Shore(unittest.TestCase):
 def test_high_slope_dominates_minority(self):
  self.assertTrue(shore(14,4,8,True,-5.4,-5.65))
  self.assertFalse(shore(14,4,1,True,-5.4,-5.65))
  self.assertFalse(shore(14,4,8,True,-5.65,-5.65))
 def test_interior_cannot_expand_edge(self):
  m=np.ones((11,11),bool);m[4:7,4:7]=False
  ras=np.tile([9,7,2,6,4,0,0],(*m.shape,1));v=np.zeros_like(m)
  self.assertEqual(int(enclosed(m,v,ras).sum()),9)
  m[1,1]=m[2,2]=m[3,3]=m[0,0]=False
  self.assertFalse(enclosed(m,v,ras).any())
 def test_measurement_or_weak_vote_protects_island(self):
  m=np.ones((11,11),bool);m[4:7,4:7]=False
  ras=np.tile([9,7,2,6,4,0,0],(*m.shape,1));v=np.zeros_like(m)
  v[4,4]=True;self.assertFalse(enclosed(m,v,ras).any())
  v[:]=False;ras[5,6,1]=1;self.assertFalse(enclosed(m,v,ras).any())
