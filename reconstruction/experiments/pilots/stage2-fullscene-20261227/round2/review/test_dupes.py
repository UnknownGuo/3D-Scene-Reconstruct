from core import *
import unittest,os
class Overlap(unittest.TestCase):
 def test_no_secondary(self):
  d=Path(os.environ['FIT_ROOT']);assert (d/'industrial'/'patch.json').exists()
  for s in sites:
   f=d/s/'patch.json'
   if not f.is_file():self.fail('not built: '+s)
   p=load(f);ids=[x['id'] for x in p['extras']+p['reject']];src=load(Path('fixtures/out')/s/'patch.json')['extras'];self.assertCountEqual(ids,[x['id'] for x in src]);self.assertEqual(len(ids),len(set(ids)))
   if s=='industrial':
    self.assertIn('FX00001',[x['id']for x in p['extras']]);self.assertIn('FX00040',[x['id']for x in p['reject']],'overlapping 3/3 supports fitted two lamps');self.assertIn('FX00016',[x['id']for x in p['extras']],'different pole removed');self.assertGreaterEqual(len(next(x for x in p['reject'] if x['id']=='FX00040')['shared']),3)
   for x in p['extras']:
    evidence=x['evidence'];self.assertTrue(evidence['display_check']['closed'] and not evidence['display_check']['intersect']);self.assertTrue(max(abs(g) for g in evidence['local_gap_m'])<.005);self.assertTrue(x['inferred'])
if __name__=='__main__':unittest.main()
