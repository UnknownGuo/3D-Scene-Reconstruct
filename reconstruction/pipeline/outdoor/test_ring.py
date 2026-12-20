"""Fixed footprints may compete only under predeclared conditions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS

import ring_candidate as rc
import ring_agent as ra


def demo(valid=False, depth=.19, overlap=.62):
    return dict(original=dict(mean_depth=.33, overlap=.71),
                options=dict(hip=dict(valid=valid, metrics=dict(mean_depth=depth, overlap=overlap))),
                rejected={})


class Competition(unittest.TestCase):
    def test_no_reinterpretation_of_valid_candidates(self):
        a = demo()
        a['options']['other'] = dict(valid=True)
        self.assertFalse(rc.applicable(a))
        self.assertFalse(rc.applicable(demo(valid=True)))
        self.assertTrue(rc.applicable(demo()))

    def test_tradeoff_required(self):
        self.assertFalse(rc.applicable(demo(depth=.37)))
        self.assertFalse(rc.applicable(demo(overlap=.66)))
        self.assertFalse(rc.applicable(dict(original={}, options={})))

    def test_broad_roof_unchanged(self):
        ev = rc.TileEvidence.__new__(rc.TileEvidence)
        with patch.object(rc.tiled, 'screen', return_value=(demo(), {})), patch.object(rc, 'fixed_scores') as fit:
            result, _ = rc.compete(ev)
            self.assertEqual(result, demo())
            fit.assert_not_called()

    def test_old_scores_carried_forward(self):
        old, new = demo(), demo(True)
        with patch.object(rc.tiled, 'screen', return_value=(old, {})), patch.object(rc, 'fixed_scores', return_value=(new, {'hip': 'new'})):
            report, bodies = rc.compete(object())
        self.assertEqual(report['free_boundary'], old)
        self.assertEqual(bodies['hip'], 'new')

    def test_keep_first_on_rejected_or_failed_fit(self):
        for problem in [None, ValueError('support gap')]:
            with patch.object(rc.tiled, 'screen', return_value=(demo(), {'hip': 'old'})), \
                 patch.object(rc, 'fixed_scores', return_value=(demo(), {}), side_effect=problem):
                out, bodies = rc.compete(object())
            self.assertIn('fixed_failure' if problem else 'fixed_rejected', out)
            self.assertEqual(bodies['hip'], 'old')

    def test_same_baseline_required(self):
        alt = demo(True)
        alt["original"]["overlap"] += .01
        with patch.object(rc.tiled, 'screen', return_value=(demo(), {})), patch.object(rc, 'fixed_scores', return_value=(alt, {})):
            with self.assertRaisesRegex(ValueError, 'inconsistent original'):
                rc.compete(object())

    def test_extra_proof(self):
        def run(changed, passes, inside):
            params = NS(analyze=lambda ev: (demo(True), {'hip': 'fixed'}), toolset=None)
            with patch.object(rc, 'clone', return_value=params), \
                 patch.object(rc, 'boundary', return_value=dict(passed=inside, changed_area=changed)), \
                 patch.object(rc, 'expansion', return_value=dict(passed=passes)):
                return rc.fixed_scores(None)[0]['options']['hip']['valid']
        self.assertTrue(run(0., True, True))
        self.assertFalse(run(.01, True, True))
        self.assertFalse(run(0., False, True))
        self.assertFalse(run(0., True, False))


class BakedOutput(unittest.TestCase):
    def test_cornice_cannot_undo_fixed_boundary(self):
        original, proposal, notes = object(), object(), []
        journal = NS(note=lambda *a, **k: notes.append(k))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            with patch.object(ra.tiled, 'edge', return_value=proposal), patch.object(ra, 'outline_check', return_value=False):
                self.assertIs(ra.trim(None, None, journal, out, original), proposal)
                ra.save(out/'alternatives.json', dict(free_boundary={}))
                self.assertIs(ra.trim(None, None, journal, out, original), original)
                self.assertFalse(notes[-1]['safety_gate'])

    def test_final_release_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            ra.save(out/'alternatives.json', dict(free_boundary=demo()))
            with patch.object(ra, 'boundary', return_value=dict(passed=True, changed_area=.03)), patch.object(ra.tiled, 'release') as save:
                with self.assertRaisesRegex(ValueError, 'footprint changed'):
                    ra.release(None, None, out, None, None)
                save.assert_not_called()
