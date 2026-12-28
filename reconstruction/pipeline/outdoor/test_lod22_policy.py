"""Exercise the admission boundary with actual distances, measured rays and support checks."""

import copy
import unittest

from scene_pipeline.assessment import evaluate
from scene_pipeline.lod22.policy import decision, priority
from test_assessment import cloud, grid, house, observations


class AdmissionTests(unittest.TestCase):
    def proposal(self, roof=3.0):
        q = house(roof)
        c, result, old = evaluate(house(2.5), q, cloud(), observations(), grid())
        result.update(
            mode="planes", neighbors={"intersections": []}, inherited_neighbors={"intersections": []}
        )
        return q, c, result, old

    def test_improvement_requires_every_gate(self):
        q, c, result, old = self.proposal()
        self.assertTrue(decision(q, c, result, old)["eligible"])
        for field, value, reason in [
            (("precision", "roof", "violations"), 1, "not_planar_roof"),
            (("neighbors", "intersections"), [{}], "neighbor_intrusion"),
            (("foot", "added_ground", "wet"), 1, "road_or_water_occupation"),
            (("foot", "added_ground", "road"), 1, "road_or_water_occupation"),
            (("rays", "totals", "all", "valid"), 0, "no_calibrated_depth"),
            (("measured", "roof", "n"), 11, "insufficient_roof_grounding"),
        ]:
            with self.subTest(reason=reason):
                trial = copy.deepcopy(result)
                target = trial
                for key in field[:-1]:
                    target = target[key]
                target[field[-1]] = value
                verdict = decision(q, c, trial, old)
                self.assertFalse(verdict["eligible"])
                self.assertIn(reason, verdict["reasons"])

    def test_unchanged_or_early_blocking_roof(self):
        for height, reason in [
            (2.5, "no_supported_improvement"),
            (4.0, "corroborated_free_space_block"),
        ]:
            with self.subTest(height=height):
                verdict = decision(*self.proposal(height))
                self.assertFalse(verdict["eligible"])
                self.assertIn(reason, verdict["reasons"])

    def test_deterministic_tie_break(self):
        _, _, trial, _ = self.proposal()
        self.assertLess(priority(trial), priority(dict(trial, n_f=trial["n_f"] + 1)))
        self.assertLess(priority(trial), priority(dict(trial, mode="terrace")))
