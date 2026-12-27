from core import *;from pathlib import Path
import numpy as np,sys,unittest
X=Path(__file__).resolve().parents[1];d=X/'private'/sys.argv[1];sys.argv[1:]=[]
class HardSoft(unittest.TestCase):
 def test_skin(self):
  for name in ('car','shore','riser','natural','shoal'):
   with self.subTest(name=name):
    f=d/'line'/(name+'_by_pair.json');self.assertTrue(f.is_file(),'pair statistics needed');q=load(f);self.assertTrue(q)
    for pair,z in q.items():
     if pair=='asphalt/grass':self.assertLess(z['after']['p90'],z['before']['p90'])
     if 'concrete'in pair:self.assertLessEqual(z['after']['p90'],z['before']['p90'],pair)
if __name__=='__main__':unittest.main()
