import json,unittest,os,numpy as np
from pathlib import Path
class Physics(unittest.TestCase):
 def test_fixed_and_material_edges(self):
  d=Path(os.environ['SCENE']);f=d/'rf.json';self.assertTrue(f.is_file(),'no replay across split eaves')
  out=json.loads(f.read_text());old=json.loads((Path('../terrain/paired_v2')/d.name/'physics.json').read_text());self.assertEqual([(x['object'],x['kind'])for x in old['roof']],[(x['object'],x['kind'])for x in out['fixed']]);
  if old['water']:self.assertEqual(out['water']['status'],'pass')
  for x in out['fixed']:
   self.assertEqual(x['old_pass'],x['baseline']['pass_physics']);self.assertFalse(x['regression'],x['object'])
  if out['declared_splits']:
   self.assertTrue(out['additional'],'no direct split controls');self.assertEqual(set(out['declared_splits']),{x['object'] for x in out['additional']})
   for x in out['additional']:
    self.assertTrue(x.get('paired'),x['object']);self.assertEqual(len(x['trials']),2)
    for p in x['trials']:
     self.assertIn('off',p);self.assertTrue(p['on']['pass_physics'] and p['welded']['pass_physics']); self.assertIn('parent_primitive',p['on']['best']);self.assertTrue(np.isfinite(p['delta_gain_db']))
if __name__=='__main__':unittest.main()
