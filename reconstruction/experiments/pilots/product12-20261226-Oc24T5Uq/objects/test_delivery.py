"""Read-only regressions for actual V3 geometry artifacts and V4 border inputs."""
from base import *
from unittest import TestCase
from batch import placement_from_receipts
class Delivery(TestCase):
 def test_layout_attestation(self):
  for p in [E/'out',E/'runs/dual03_min/out']:
   self.assertEqual(placement_from_receipts(p,SITES),P/'buildings/base')
 def test_old_and_new_choices(self):
  q=load(E/'runs/dual03/qa/target_audit.json')['summary']
  self.assertFalse(q['unchanged_except_targets'])
  self.assertGreater(q['collateral_net_volume_loss_m3'],140.)
  a=load(E/'runs/dual03_min/qa/target_audit.json')['summary']
  self.assertTrue(a['unchanged_except_targets']);self.assertEqual(a['unchanged_packets'],7631)
  self.assertEqual(a['old_pairs'],8);self.assertEqual(a['changes'],8)
  self.assertEqual(a['collateral_count'],0)
  self.assertGreater(a['target_min_volume_fraction'],.9997)
 def test_reopened(self):
  a=load(E/'affine/restore03/audit.json');self.assertTrue(a['passing'])
  self.assertEqual(a['unchanged_crown_roof_pairs'],8)
  self.assertGreater(a['minimum_gap_m'],0.)
  self.assertEqual(a['metrics']['ordinary']['count'],5280)
  self.assertEqual(a['metrics']['prototype']['count'],2879)
  for t in ('native_error_m','affine_error_m'):
   self.assertEqual(a['metrics']['ordinary'][t]['max'],0.)
   self.assertLess(a['metrics']['prototype'][t]['max'],.0005)
  for t in ('native','affine'):
   self.assertEqual(sum(d['vehicles'][t]['nominal']['n']for d in a['sites'].values()),2308)
   self.assertFalse(any(d['vehicles'][t]['failures']for d in a['sites'].values()))
 def test_border(self):
  q=load(E/'qa/border4g.json')
  self.assertEqual(set(q),set(SITES))
  self.assertEqual(sum(len(x['previously_outside'])for x in q.values()),22)
  self.assertEqual(sum(len(x['recovered'])for x in q.values()),22)
  self.assertEqual(sum(x['ground_delta_at_old_contacts_m']['n']for x in q.values()),2308)
  for s,d in q.items():
   self.assertEqual(d['max_xy_drift_m'],0.)
   self.assertEqual(d['terrain_sha'],sha(P/'terrain/border4g/out'/s/'Terrain.npz'))
   self.assertFalse(d['still_outside']or d['new_clearance_outside_band'])
   self.assertLess(max(abs(d['ground_delta_at_old_contacts_m'].get(k,0.))for k in ['min','max']),1.e-9)
