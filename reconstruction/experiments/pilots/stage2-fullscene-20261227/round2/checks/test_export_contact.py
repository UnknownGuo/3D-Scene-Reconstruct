from pathlib import Path
import os,unittest,json
from core import load,P
class Contact(unittest.TestCase):
 def test_all(self):
  path=Path(os.environ['SCENE']);d=path/'contact.json';self.assertTrue(d.is_file(),'actual PLY contact audit missing');c=load(d);base=load(P/f'objects/runs/final4h/qa/{path.name}_cars.json')['cars'];self.assertEqual(set(base),set(c['cars']));self.assertEqual(c['supports'],len(base)*4);self.assertFalse(c['failures']);self.assertFalse(c['missing']);self.assertEqual(c['walls']['no_data'],0)
  for k,v in c['cars'].items():
   self.assertEqual(len(v['nominal']),4);self.assertEqual(len(v['footprint']),4);self.assertLessEqual(v['tilt'],10);self.assertGreaterEqual(v['min'],-.05);self.assertLessEqual(v['max'],.15);self.assertGreaterEqual(v['body'],-.05)
if __name__=='__main__':unittest.main()
