"""Synthetic difficult-roof branches, fixed undersides and negative controls."""

import unittest

import numpy as np

from scene_pipeline.assessment.precision import coherent
from scene_pipeline.assessment.quality import quality
from scene_pipeline.candidates import MODES, generate
from scene_pipeline.candidates.caps import cylinder_rim
from scene_pipeline.candidates.caps_local import MODES as LOCAL_MODES
from scene_pipeline.candidates.joining import prepare
from scene_pipeline.candidates.panels import attach, measured_eave
from scene_pipeline.candidates.repeated import regular_bays
from scene_pipeline.candidates.topology import normal, project_roof, regular_groups
from test_candidates import block, grid, stack_blocks


def proposals(base, xyz, noise=0.04):
    directions = np.tile([0.0, 0.0, 1.0], (len(xyz), 1))
    return {
        m: (q, why)
        for m, q, why in generate(base, xyz, {}, normals=directions, noise_m=noise)
        if m in LOCAL_MODES
    }


def support(q):
    v, f = q["v"], q["f"]
    bottom = normal(v, f)[:, 2] < 0
    return set(map(tuple, v[np.unique(f[bottom])]))


class LocalCapsTests(unittest.TestCase):
    def check_candidate(self, base, trial):
        q, why = trial
        self.assertIsNotNone(q, why)
        self.assertEqual(support(q), support(base))
        for dtype in ("f4", "f8"):
            quality(q["v"].astype(dtype).astype(float), q["f"])
        summary, _ = coherent(q)
        self.assertEqual(summary["roof"]["violations"], 0)
        self.assertEqual(summary["wall"]["violations"], 0)
        return q

    def test_measured_local_branches(self):
        self.assertEqual(len(LOCAL_MODES), 10)
        self.assertTrue(set(LOCAL_MODES) <= set(MODES))
        base = block()
        x, y = grid(space=0.25)
        inside = (x > 4) & (x < 9) & (y > 3) & (y < 7)
        for z in (5.9, 4.1):
            trials = proposals(base, np.c_[x, y, np.where(inside, z, 5.0)])
            for mode in ("local", "seat", "complete", "carve"):
                with self.subTest(mode=mode, height=z):
                    if mode == "carve" and z > 5:
                        self.assertIsNone(trials[mode][0])
                        self.assertIn("no supported local branch", trials[mode][1])
                        continue
                    q = self.check_candidate(base, trials[mode])
                    spec = q["meta"]["fit"]
                    self.assertEqual(spec["mode"], mode)
                    self.assertEqual(spec["local_clauses"][0]["sign"], np.sign(z - 5))
                    heights, _ = project_roof(q, np.array([[6.0, 5.0], [1.0, 1.0]]))
                    np.testing.assert_allclose(heights, [z, 5.0], atol=0.001)
        np.testing.assert_array_equal(base["v"], block()["v"])

    def test_prior_is_separate_from_observed_support(self):
        # Leave the depressed strip outside measured coverage. The old eave has
        # two additional collinear knots which must survive simplification.
        q = block(((0, 0), (16, 0), (16, 10), (0, 10), (0, 7.2), (0, 7), (0, 3), (0, 2.8)))
        v = q["v"]
        v[(v[:, 0] == 0) & (v[:, 2] > 0) & np.isin(v[:, 1], [3, 7]), 2] = 4.0
        x, y = grid(space=0.25)
        trials = proposals(q, np.c_[x, y, np.full(len(x), 5.0)][x > 4.0])
        for mode in (
            "edge",
            "edge_full",
            "edge_local",
            "preserve_edge",
            "preserve_complete",
            "preserve_seat",
        ):
            with self.subTest(mode=mode):
                out = self.check_candidate(q, trials[mode])
                correction = out["meta"]["fit"]["local_clauses"][0]
                self.assertEqual(correction["sign"], -1)
                if mode.startswith("preserve_"):
                    self.assertIn("prior", correction["support_source"])
                    self.assertIn("nearby_direct_hits", correction)
                else:
                    self.assertEqual(correction["support"], 0)
                self.assertLess(project_roof(out, np.array([[0.2, 5.0]]))[0][0], 5.0)
        self.assertIsNone(trials["local"][0])

    def test_missing_depth_noise_and_empty_residual(self):
        x, y = grid()
        xyz = np.c_[x, y, np.full(len(x), 5.0)]
        for noise in (None, 0.04):
            trials = proposals(block(), xyz, noise)
            self.assertEqual(set(trials), set(LOCAL_MODES))
            self.assertTrue(all(q is None and why for q, why in trials.values()))

    def test_cylinder_rim_needs_measured_shoulders(self):
        self.assertIn("cylinder_rim", MODES)
        base = block(((0, 0), (25, 0), (25, 22), (0, 22)))
        hull, ring, lower = measured_eave(base)
        x, y = grid(25, 22, 0.25)
        z = np.sqrt(9.0 - ((y % 4) - 2) ** 2) + 4.0
        at_rim = np.minimum.reduce((x, 25 - x, y, 22 - y)) < 0.55
        cloud = np.c_[x, y, np.where(at_rim, 8.0, z)]
        model, _ = regular_bays(hull, cloud)
        shell, spec = cylinder_rim(hull, cloud, model)
        self.assertEqual(len(spec["perimeter_support"]), 4)
        self.assertEqual(len(spec["edge_caps"]), 2)
        self.assertLess(spec["sagitta_limit"], 0.001)
        v, f = attach(base, shell, hull, ring, lower)
        groups, names, _ = regular_groups(v, f)
        q = dict(base, v=v, f=f, groups=groups, meta={"group_names": names, "fit": spec})
        self.check_candidate(base, (q, None))
        with self.assertRaisesRegex(ValueError, "perimeter step"):
            cylinder_rim(hull, np.c_[x, y, z], model)

    def test_passage_remains_open(self):
        slab = block(z=1.0)
        slab["v"][:, 2] += 4.0
        wall = block(((0, 0), (9, 0), (9, 10), (0, 10)), 4.0)
        pier = block(((13, 3), (14, 3), (14, 4), (13, 4)), 4.0)
        base = stack_blocks(slab, wall, pier)
        x, y = grid(space=0.25)
        z = np.where((x > 4) & (x < 9) & (y > 3) & (y < 7), 5.9, 5.0)
        trials = proposals(base, np.c_[x, y, z])
        # Joining the slabs removes buried contact triangles. The exposed
        # underside must match that joined reference, including every post.
        q = self.check_candidate(prepare(base), trials["local"])
        verification = q["meta"]["fit"]["clearance"]
        for mode in ("float32", "float64"):
            self.assertEqual(verification[mode]["max_delta_m2"], 0.0)
            self.assertEqual(verification[mode]["components"], [2] * 15)
