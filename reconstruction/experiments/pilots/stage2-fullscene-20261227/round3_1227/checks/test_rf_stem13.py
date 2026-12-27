from pathlib import Path
from core import *
import sys,unittest
X=Path(__file__).resolve().parents[1];s=sys.argv[1];sys.argv=sys.argv[:1]
class Retest(unittest.TestCase):
 def test_actual(self):
  old=X/'rf_native11'/s;new=X/'rf_stem13'/s;names={q.name for q in old.glob('*.json')};self.assertEqual(names,{p.name for p in new.glob('*.json')},'missing fixed stations');self.assertEqual(len(names),1)
  for name in names:
   a=load(old/name);b=load(new/name);self.assertEqual(a['probe'],b['probe']);self.assertEqual(a['conditions'],b['conditions']);self.assertEqual(b['runner'],sha(X/'checks/rf_stem13.py'));self.assertEqual(b['inputs']['new'],sha(X/'stem13'/s/'rt/manifest.json'));self.assertEqual(a['inputs']['old'],b['inputs']['old']);self.assertEqual(a['inputs']['plan'],b['inputs']['plan']);self.assertEqual(set(b['trials']),{'42','73'});self.assertTrue(all(t['pass_physics']for t in b['trials'].values()));print('RERUN',name,[(seed,item['pass_physics'])for seed,item in b['trials'].items()]);
if __name__=='__main__':unittest.main()
