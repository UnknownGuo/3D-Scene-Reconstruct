"""Synthetic LoD2.2 observations. No site files or archived products are needed."""

import json
import unittest

import numpy as np
import trimesh

from coreio import conv
from scene_pipeline.assessment import (
    CandidateRejected,
    Terrain,
    evaluate,
    evaluate_prepared,
    prepare,
)
from scene_pipeline.assessment.quality import quality
from scene_pipeline.assessment.rayproof import screen, unproject
from scene_pipeline.assessment.sight import proj
from scene_pipeline.candidates.topology import regular_groups
from scene_pipeline.delivery.surface import shared_heights, surface_tiles


def house(roof=3.0, floor=0.0, width=4.0, oid="A"):
    m = trimesh.creation.box(extents=[width, 4.0, roof - floor])
    v = np.asarray(m.vertices) + [4, 4, (roof + floor) / 2]
    f = np.asarray(m.faces, dtype="i4")
    groups, names, _ = regular_groups(v, f)
    return {
        "kind": "building",
        "site": "synthetic",
        "oid": oid,
        "v": v,
        "f": f,
        "transform": np.eye(4),
        "groups": groups,
        "meta": {"group_names": names, "fit": {"kind": "deck"}},
    }


def grid(shape=(16, 16)):
    return {
        "src": np.ones(shape, "u1"),
        "h": np.zeros(shape),
        "w": np.zeros(shape, "u1"),
        "level": np.zeros(shape),
        "cls": np.zeros(shape, "u1"),
    }


def cameras():
    return [
        {
            "name": f"model{i}",
            "role": "modeling",
            "shape": (180, 180),
            "C": np.array([x, y, 12.0]),
            "K": np.array([[120.0, 0.0, 90.0], [0.0, 120.0, 90.0], [0.0, 0.0, 1.0]]),
            "R": np.diag([1.0, -1.0, -1.0]),
        }
        for i, (x, y) in enumerate(((4, 4), (6, 4), (4, 6), (2, 4)))
    ]


def cloud():
    xy = np.arange(2.125, 6, 0.25)
    x, y = np.meshgrid(xy, xy)
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, 3.0)]


def observations():
    return {
        "cameras": cameras(),
        "depth": lambda cam: np.full(cam["shape"], 9.0, dtype="f4"),
        "neighbors": [],
    }


class AssessmentTests(unittest.TestCase):
    def test_weak_provenance_is_not_upgraded_by_geometric_support(self):
        q = house()
        source = np.resize(np.array(["unknown", "placeholder"]), len(q["f"]))
        q["evidence"] = source.copy()
        _, result, _ = evaluate(house(2.5), q, cloud(), observations(), grid())
        np.testing.assert_array_equal(q["evidence"], source)
        report = result["evidence"]
        self.assertEqual(report["observed"], 0)
        self.assertEqual(report["unknown"] + report["placeholder"], len(q["f"]))

    def test_fixed_samples_evidence_and_free_space(self):
        rays = observations()
        reads = []
        depth = rays["depth"]

        def recorded(cam):
            reads.append(cam["name"])
            return depth(cam)

        rays["depth"] = recorded
        c = prepare(house(2.5), cloud(), rays, grid())
        candidate = house()
        _, measure, old = evaluate_prepared(c, candidate)
        _, blocked, baseline = evaluate_prepared(c, house(4.0))
        self.assertIs(old, baseline)
        self.assertEqual(len(reads), 4)
        self.assertEqual(old["roof"]["n"], len(cloud()))
        self.assertEqual(old["roof"]["med"], 0.5)
        for trial in (measure, blocked):
            self.assertEqual(old["roof"]["n"], trial["measured"]["roof"]["n"])
            counts = trial["rays"]["totals"]
            self.assertEqual(c["description"]["fixed_samples"]["rays"], counts["all"]["valid"])
            self.assertEqual(
                counts["all"]["valid"], counts["primary"]["valid"] + counts["review"]["valid"]
            )
        self.assertAlmostEqual(measure["measured"]["roof"]["maximum"], 0.0)
        self.assertEqual(measure["evidence"]["observed"], 2)
        self.assertEqual(np.count_nonzero(candidate["evidence"] == "observed"), 2)
        self.assertEqual(measure["rays"]["totals"]["all"]["added_in_free"], 0)
        self.assertGreater(blocked["rays"]["totals"]["all"]["added_in_free"], 0)
        self.assertGreater(blocked["rays"]["new_blocks"]["serious"], 0)
        self.assertEqual(measure["precision"]["roof"]["violations"], 0)
        self.assertEqual(measure["closure"]["worst"], 0)
        self.assertEqual(len(measure["closure"]["detail"]), 2)
        for report in (c["description"], measure, blocked, old):
            json.dumps(report, allow_nan=False, default=conv)

    def test_other_solids_occlude_using_identical_rays(self):
        rays = observations()
        rays["neighbors"] = [house(4.5, 4.0, 7.0, oid="B")]
        _, result, _ = evaluate(house(2.5), house(), cloud(), rays, grid())
        counts = result["rays"]["totals"]["all"]
        self.assertGreater(counts["valid"], 0)
        self.assertEqual(counts["new_first"], 0)
        self.assertEqual(counts["old_first"], 0)

    def test_unmeasured_support_is_never_labeled_observed(self):
        cases = [
            (cloud()[:0], {}),
            (cloud(), {"cameras": []}),
            (cloud(), {"cameras": cameras()[:1]}),
            (cloud(), {"depth": lambda cam: np.full(cam["shape"], np.inf)}),
        ]
        for samples, overrides in cases:
            with self.subTest(n=len(samples), keys=list(overrides)):
                c, result, old = evaluate(
                    house(2.5), house(), samples, dict(observations(), **overrides), grid()
                )
                self.assertEqual(old["roof"]["n"], 0)
                self.assertEqual(result["measured"]["roof"]["n"], 0)
                self.assertIsNone(c["description"]["noise_m"])
                self.assertEqual(result["evidence"]["observed"], 0)

    def test_bad_input_is_not_a_skippable_candidate(self):
        rays = observations()
        rays["cameras"][0]["role"] = "not_modeling"
        rays["depth"] = lambda _c: self.fail("role must be checked before reading depth")
        with self.assertRaisesRegex(ValueError, "non-model") as invalid:
            prepare(house(), cloud(), rays, grid())
        self.assertNotIsInstance(invalid.exception, CandidateRejected)
        rays = observations()
        rays["depth"] = lambda _c: np.zeros((10, 10))
        with self.assertRaisesRegex(ValueError, "dimensions") as invalid:
            prepare(house(), cloud(), rays, grid())
        self.assertNotIsInstance(invalid.exception, CandidateRejected)
        with self.assertRaisesRegex(ValueError, "a building"):
            prepare(dict(house(), kind="terrain"), cloud(), observations(), grid())

    def test_candidate_geometry_errors_and_precision(self):
        c = prepare(house(2.5), cloud(), observations(), grid())
        q = house()
        q["f"] = q["f"][:-1]
        with self.assertRaisesRegex(CandidateRejected, "unclosed"):
            evaluate_prepared(c, q)
        with self.assertRaisesRegex(CandidateRejected, "unclosed rim"):
            evaluate_prepared(c, house(floor=0.00101))
        distorted = house()
        distorted["v"][np.argmax(distorted["v"][:, 2]), 2] += 0.02
        _, result, _ = evaluate_prepared(c, distorted)
        self.assertEqual(result["precision"]["roof"]["violations"], 1)
        self.assertGreater(result["precision"]["roof"]["max_float32_m"], 0.001)

    def test_world_coordinates_keep_local_edit_origin(self):
        before, candidate = house(2.5), house()
        before["transform"][:3, 3] = candidate["transform"][:3, 3] = [4.0, 4.0, 0.3]
        c, result, _ = evaluate(before, candidate, cloud(), observations(), grid())
        self.assertAlmostEqual(result["measured"]["roof"]["maximum"], 0.0)
        with self.assertRaisesRegex(CandidateRejected, "building transform changed"):
            evaluate_prepared(c, house())
        before["transform"][2, 2] = 0
        with self.assertRaisesRegex(ValueError, "invalid building transform"):
            prepare(before, cloud(), observations(), grid())

    def test_intersecting_shells_are_detected(self):
        a = house()
        v, f = a["v"], a["f"]
        with self.assertRaisesRegex(CandidateRejected, "self-intersecting"):
            quality(np.r_[v, v + 0.25], np.r_[f, f + len(v)])
        with self.assertRaisesRegex(CandidateRejected, "separated"):
            quality(np.r_[v, v + 10.0], np.r_[f, f + len(v)])

    def test_road_and_water_occupation(self):
        land = grid()
        land["cls"][:, :4] = 2
        land["w"][:, 12:] = 2
        land["src"][:, 12:] = 0
        _, result, _ = evaluate(house(), house(width=5.0), cloud(), observations(), land)
        self.assertEqual(result["foot"]["added"], 4.0)
        added = result["foot"]["added_ground"]
        self.assertGreater(added["road"], 0)
        self.assertGreater(added["wet"], 0)
        self.assertEqual(added["queried"], sum(added["proof"].values()))

    def test_grid_diagonal_is_the_reopened_diagonal(self):
        land = grid((2, 2))
        land["h"][1, 1] = 4.0
        tile = next(surface_tiles(land, shared_heights(land)))
        tri = tile.faces[:, [[0, 1, 3], [1, 2, 3]]].reshape(-1, 3)
        data = {"v": tile.vertices, "f": tri, "groups": np.full(len(tri), 3)}
        xy = np.array([[0.25, 0.25]])
        self.assertEqual(Terrain(land)(xy)[0], 0.5)
        self.assertEqual(Terrain(dict(land, terrain=data))(xy)[0], 0.0)
        data["f"][1] = data["f"][0]
        with self.assertRaisesRegex(ValueError, "duplicate terrain"):
            Terrain(dict(land, terrain=data))

    def test_projection_pixel_centers_with_nonunit_stride(self):
        camera = cameras()[0]
        entry = {"box": (13, 17, 159, 155), "stride": 3}
        depth, ids = screen(house(), entry, camera, (47, 49))
        y, x = np.where(ids >= 0)
        p, _ = unproject(x, y, depth[y, x], entry, camera)
        uv, z = proj(p, camera)
        self.assertGreater(len(p), 0)
        np.testing.assert_allclose(uv, np.c_[13 + 3 * x, 17 + 3 * y])
        np.testing.assert_allclose(z, 9.0)
        self.assertEqual((x.min(), x.max(), y.min(), y.max()), (17, 34, 16, 33))
