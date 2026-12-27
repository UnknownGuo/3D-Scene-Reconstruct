from core import *
import unittest
from pathlib import Path
X=Path(__file__).resolve().parents[1]
class Edit(unittest.TestCase):
 def test_all(self):
  seen=set();obs=0;count=0
  for s in sites:
   f=X/'edit11'/s/'verified.json';self.assertTrue(f.exists(),'missing moved + cold readback');q=load(f);self.assertEqual(q['source'],sha(X/'native11'/s/'model.blend'));self.assertEqual(q['objects'],load(X/'native11'/s/'verified.json')['n']['ids']);self.assertEqual(q['moved_copy'],sha(f.with_name('moved.blend')));self.assertTrue('Terrain' in q['samples']);obs+=q['objects'];count+=len(q['samples']);seen.update(q['cohort'])
  print('EDIT',count,obs,sorted(seen));self.assertEqual(obs,8378);self.assertTrue({'crown','lamp','building','water','glass'}<=seen)
if __name__=='__main__':unittest.main()