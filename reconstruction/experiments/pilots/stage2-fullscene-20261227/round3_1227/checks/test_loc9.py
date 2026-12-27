from core import *
from pathlib import Path
import unittest
X=Path(__file__).resolve().parents[1];keys={t['key']for path in ('joint_view','detail8')for t in load(X/'private'/path/'registry.json')}
class First(unittest.TestCase):
 def test_witness(self):
  res={}
  for s in sites:
   for group in ('D5','R3'):
    f=X/'assess8/locator'/(s+'_'+group+'.json');self.assertTrue(f.exists(),'no locator first hits recorded');p=load(f);b=Path('assembled_d5',s)if group=='D5'else X/'matched9'/s;self.assertEqual(p['sha'],sha(b/'model.blend'));self.assertEqual(p['code'],sha(X/'checks/loc9.py'))
    for tag,z in p['rows'].items():
     self.assertLess(z['reprojection'],.05);self.assertNotIn(group,res.get(tag,{}));self.assertGreater(z['n'],0);self.assertTrue(0<=z['target_count']<=z['n']);res.setdefault(tag,{})[group]=z
  self.assertEqual(keys,set(res));self.assertEqual(len(res),47);self.assertTrue(all(set(q)=={'D5','R3'}for q in res.values()));save(X/'assess8/locator.json',res);print('FIRST',len(res),sum(q['R3']['target_count']==0 for q in res.values()))
if __name__=='__main__':unittest.main()
