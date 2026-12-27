from core import *
from pathlib import Path
import unittest
X=Path(__file__).resolve().parents[1];p=X/'review11';s='a_full'
class Contact(unittest.TestCase):
 def test_identify(self):
  a=p/'inherit.json';self.assertTrue(a.is_file(),'missing matched canopy history');v=load(a);r=load(p/'a_full-physical.json');ids={tuple(sorted(pair))for pair in r['scope']['rt']['clashes']};self.assertEqual(ids,{tuple(row['keys'])for row in v['pairs']});self.assertEqual(v['audit'],sha(p/'a_full-physical.json'));self.assertTrue(all(row['native11']for row in v['pairs']));self.assertEqual(v['code'],sha(X/'checks/inherit11.py'));self.assertTrue(all(v[n]for n in ['raw_D5','raw_R3','displays']));self.assertEqual(v['old'],sha(Path('assembled_d5',s,'model.blend')));self.assertEqual(v['new'],sha(X/'native11'/s/'model.blend'));print('INTERSECTIONS',len(ids),v['counts'])
if __name__=='__main__':unittest.main()
