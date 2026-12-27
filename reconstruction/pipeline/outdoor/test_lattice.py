"""Products through learned and compound envelopes, measured clips and rejection paths."""

import unittest

import numpy as np

from scene_pipeline.candidates import MODES, generate, lattice
from scene_pipeline.candidates.panels import measured_eave
from scene_pipeline.candidates.topology import incidence, project_roof
from test_candidates import block, grid


def observations():
    x, y = grid(20, 6, 0.2)
    ux = np.minimum(abs(x - 5.0), abs(x - 15.0))
    uy = abs(y - 3.0)
    roof = 8.0 - 0.44 * np.maximum(ux, uy)
    pitch = np.where(x < 10, np.sign(x - 5.0), np.sign(x - 15.0))
    normals = np.c_[
        np.where(ux > uy, pitch, 0.0) * 0.44,
        np.where(ux > uy, 0.0, np.sign(y - 3.0)) * 0.44,
        np.ones(len(x)),
    ]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return block(((0, 0), (20, 0), (20, 6), (0, 6))), np.c_[x, y, roof], normals


class LatticeTest(unittest.TestCase):
    def test_inferred_routes_and_measured_refusals(self):
        q, x, n = observations()
        rows = list(generate(q, x, {}, normals=n))
        self.assertEqual(tuple(m for m, _, _ in rows), MODES)
        outcomes = {mode: (result, error) for mode, result, error in rows}
        for mode in ("learn", "compound"):
            with self.subTest(mode=mode):
                proposal, error = outcomes[mode]
                self.assertIsNotNone(proposal, error)
                fit = proposal["meta"]["fit"]
                self.assertGreater(fit["panels"], 1)
                self.assertFalse(fit.get("resolved_rough_surface"))
                z = project_roof(proposal, x)[0]
                np.testing.assert_allclose(z, x[:, 2], atol=0.001)
                valley, reason = outcomes[mode + "_valley"]
                self.assertIsNone(valley)
                self.assertIn("no measured overrun", reason)

    def test_supported_valley_is_a_real_intersection(self):
        # Start with two opposed pitches and an over-running horizontal plate.
        # The measured inner valley must clip only the middle, retaining both ends.
        q = block()
        x, y = grid()
        a, b = 0.4 * y + 4.0, 8.0 - 0.4 * y
        z = np.minimum(7.0, np.maximum(a, b))
        cloud = np.c_[x, y, z]
        normals = np.c_[0.0 * x, np.where(z < 7.0, np.sign(5.0 - y) * 0.4, 0.0), np.ones(len(x))]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        c = {
            "q": q,
            "lid": measured_eave(q),
            "X": cloud,
            "N": normals,
            "masks": {"roof": np.ones(len(x), bool)},
            "envelope": {
                "kind": "measured_envelope",
                "planes": np.array([[0.0, 0.4, 4.0], [0.0, -0.4, 8.0], [0.0, 0.0, 7.0]]),
                "wings": [[0, 1], [2]],
            },
        }
        v, f, spec = lattice.synthesize(c, "learn_valley")
        self.assertTrue(spec["wings"]["clips"])
        self.assertFalse(any(incidence(f, len(v)).values()))
        np.testing.assert_allclose(project_roof({"v": v, "f": f}, cloud)[0], z, atol=0.001)
        self.assertEqual(c["envelope"]["wings"], [[0, 1], [2]])

    def test_normal_contract_and_fixed_denominator(self):
        q, cloud, normals = observations()
        cloud = cloud[::40]
        normals = normals[::40]
        for normals0 in (None, normals[:-1], np.zeros_like(normals)):
            with self.subTest(shape=np.shape(normals0)):
                result = list(generate(q, cloud, {}, normals=normals0))
                for mode, candidate, reason in result:
                    if mode in lattice.MODES:
                        self.assertIsNone(candidate)
                        self.assertTrue(reason)
