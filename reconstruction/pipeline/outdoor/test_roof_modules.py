"""Synthetic checks of the broad-roof entry points and their computation modules."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import shapely as sh

import plateaus
import spans
from coreio import save
from observation import persist
from scene_pipeline.roofs.evidence import localfit, profile
from scene_pipeline.roofs.footprints import cells, centres


def roof_fixture():
    shape = (140, 140)
    roof = np.zeros(shape, bool)
    roof[36:100, 39:103] = True
    scores = np.zeros((*shape, 7))
    scores[..., 0][roof] = 0.98
    grid = dict(
        vote=scores, aux=np.zeros_like(scores), agree=np.full(shape, 4), num=np.full(shape, 5)
    )
    plane = dict(z=np.where(roof, 8.0, 0.0), good=np.ones(shape, bool), grade=np.zeros(shape))
    land = dict(w=np.zeros(shape, "u1"), src=np.ones(shape, "u1"), ambig=np.zeros(shape, bool))
    wall = np.zeros_like(roof)
    wall[36:100, [39, 102]] = True
    wall[[36, 99], 39:103] = True
    y, x = np.where(wall)
    origin = np.array([11.0, -37.0])
    points = np.concatenate(
        [
            np.c_[origin[0] + (x + 0.5) * 0.5, origin[1] + (y + 0.5) * 0.5, np.full(len(x), h)]
            for h in (1.0, 1.7, 2.4, 3.1, 3.8, 4.5)
        ]
    )
    return grid, plane, land, points, origin


class RegionEvidence(unittest.TestCase):
    def test_fit_with_separate_check_bins(self):
        shape = (80, 90)
        roof = np.zeros(shape, bool)
        roof[24:65, 31:67] = True
        expected = np.array([0.07, -0.06, 3.2])
        z = profile(roof, expected)
        z[roof] += 7
        theta, report = localfit(roof, ~roof, z)
        np.testing.assert_allclose(theta, expected, atol=1e-12)
        self.assertGreater(report["test"], 0)
        self.assertEqual(report["fit"] + report["test"], report["bins"])

    def test_missing_wall_support(self):
        grid, plane, land, points, origin = roof_fixture()
        found, report = plateaus.plan(grid, plane, land, points[:0], origin)
        self.assertFalse(found)
        self.assertEqual(report["regions"][0]["reason"], "vertical rim not observed")

    def test_unmeasured_exterior_does_not_support_roof(self):
        grid, plane, land, points, origin = roof_fixture()
        land["src"][plane["z"] == 0] = 4
        found, report = plateaus.plan(grid, plane, land, points, origin)
        self.assertFalse(found)
        self.assertEqual(report["regions"][0]["reason"], "incomplete reference")

    def test_water_is_excluded_before_seeding(self):
        grid, plane, land, points, origin = roof_fixture()
        land["w"][plane["z"] > 0] = 2
        found, report = plateaus.plan(grid, plane, land, points, origin)
        self.assertFalse(found)
        self.assertFalse(report["regions"])


class RoofSections(unittest.TestCase):
    def test_grid_order_and_observed_ground(self):
        mask = np.zeros((58, 78), bool)
        mask[10:48, 14:64] = True
        np.testing.assert_array_equal(centres(mask)[0], [7.25, 5.25])
        np.testing.assert_array_equal(cells(sh.box(7.0, 5.0, 32.0, 24.0), mask.shape), mask)
        danger = np.zeros_like(mask)
        danger[12:16, 19] = True
        _, _, inside, _ = spans.choose_shape(mask, mask, danger, sh.Polygon(), sh.box(0, 0, 39, 29))
        self.assertFalse((danger & inside).any())

    def assess(self, *, stepped=False, existing=False):
        grid, plane, land, points, origin = roof_fixture()
        old = []
        if stepped:
            plane["z"][36:100, 70:103] = 11
        if existing:
            land["src"][plane["z"] > 0] = 4
            old = [dict(status="review", polygon=sh.to_geojson(sh.box(19.5, 18.0, 51.5, 50.0)))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "assembly"
            save(out / "buildings.json", old)
            for name, layer in [("grid", grid), ("plane", plane), ("land", land)]:
                persist(out / (name + ".npz"), **layer)
            save(root / "geometry/extent.json", dict(bounds=[origin[0], 81.0, origin[1], 33.0]))
            np.save(root / "geometry/points.npy", points)
            return spans.assess(root)

    def test_distinct_levels_share_exterior_reference(self):
        approved, decisions = self.assess(stepped=True)
        self.assertEqual(len(approved), 1)
        self.assertEqual(sorted(row["top"] for row in approved[0][0]), [8.0, 11.0])
        self.assertEqual(len(decisions["partition"]), 1)
        self.assertTrue(decisions["partition"][0]["accepted"])
        self.assertEqual(len(decisions["partition"][0]["parts"]), 2)

    def test_keep_well_supported_original(self):
        approved, decisions = self.assess(existing=True)
        self.assertFalse(approved)
        self.assertEqual(decisions["partition"][0]["reason"], "effective original")
