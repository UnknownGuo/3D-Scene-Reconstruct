from core import *
import unittest
class Receipt(unittest.TestCase):
 def test_roster(self):
  p=Path(os.environ['SCENE']);self.assertTrue((p/'rf.json').is_file(),'incomplete batch');m=load(p/'rt/manifest.json');d=load(p/'rf.json');self.assertEqual(d['candidate_sha'],sha(p/'rt/manifest.json'));self.assertEqual(d['old_sha'],sha(Path('../integrated',p.name,'rt/manifest.json')));self.assertEqual(d['pretrace_sha'],sha(p/'pretrace.json'));self.assertEqual(d['declared_splits'],list(m['split_entities']));q=load(p/'display.json');by={x['id']:x for x in m['objects']};expected=[x['id']for x in q['extras']if x['material']in ('glass','metal','roof_metal')and not x.get('rt_omit')];rows=d['extra_targets'];self.assertEqual(expected,[x['object']for x in rows]);self.assertEqual(set(expected),{x['object']for x in rows});self.assertEqual(len(set(expected)),len(rows))
  for row in rows:
   self.assertIn(row['object'],by);self.assertEqual(row['visible']>0,'result'in row)
   if 'result' in row and row['result']['pass_physics']:
    x=row['result']['best'];self.assertTrue(np.isfinite(x['gain_db']) and x['delay_ns']>0); self.assertLess(np.linalg.norm(np.subtract(x['point'],row['probe']['target'])),.02)
if __name__=='__main__':unittest.main()
