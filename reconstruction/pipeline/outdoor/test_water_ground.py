"""A screened shore cannot replace measured ground beside it with display fill."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha
import builders
import continuity
import water_guard


class ScreenGround(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.out = self.root/'assembly'
        self.out.mkdir()
        self.q = SimpleNamespace(key='slope', bounds=(0, 17, 0, 12))
        self.enterContext(patch.object(builders, 'scope', side_effect=lambda *args: SimpleNamespace()))

    def fixture(self, *, green=False, turns=0, mirror=False):
        y, x = np.indices((24, 34))
        if mirror:
            y, x = y[:, ::-1], x[:, ::-1]
        y, x = np.rot90(y, turns), np.rot90(x, turns)
        disputed = (y >= 6) & (y < 18) & (x >= 8) & (x < 16)
        wet = (x >= 19) & (x < 25)
        z = np.where(disputed, 1.25*(y % 2), 0.)
        plane = dict(z=z, grade=z, good=np.ones_like(x, bool))
        v = np.zeros_like(x)
        vote = np.zeros((*x.shape, 8))
        if green:
            vote[:, :, 3] = .8
        grid = dict(vote=vote, aux=vote*0, f=np.stack([z-.04, z, z+.04]),
                    rgb=np.zeros((*x.shape, 3)), num=v, agree=v, cnt=v, mid=z)
        water = dict(w=wet*4, un=np.zeros_like(wet), disputed=disputed,
                     initial_body=wet.astype(int)+2*disputed)
        return grid, plane, water, x, y

    def measure(self, grid, plane, codes):
        np.savez(self.out/'water.npz', **codes)
        operators = continuity.updated(self.q, self.out)
        return operators.terrain.measure(grid, plane, (codes['w'] > 0) | codes['un'])

    def test_original_height_and_cover_survive_on_both_sides_of_rough_strip(self):
        for green in (False, True):
            for turns in range(4):
                for mirror in (False, True):
                    with self.subTest(vegetation=green, orientation=(turns, mirror)):
                        grid, plane, water, x, y = self.fixture(green=green, turns=turns, mirror=mirror)
                        h, veg = self.measure(grid, plane, water)
                        prior = water['initial_body'] == 0
                        self.assertEqual(prior.sum(), 576)
                        self.assertTrue((h[prior] == 0).all())
                        self.assertTrue((veg[prior] == green).all())
                        self.assertTrue(np.isnan(h[water['w'] > 0]).all())
                        new = water['disputed'] & np.isfinite(h)
                        self.assertTrue(new[(y == 6) & (x == 11)].all())
                        np.testing.assert_array_equal(h[new], plane['z'][new])
                        np.testing.assert_array_equal(veg, green & np.isfinite(h))

    def test_released_zone_contributes_only_actual_eligible_observations(self):
        grid, plane, water, x, y = self.fixture()
        water['un'] = water['disputed'] & (x < 12)
        plane['good'][water['un']] = False
        plane['z'][water['un']] = np.nan
        h, veg = self.measure(grid, plane, water)
        self.assertTrue(np.isnan(h[water['un']]).all())
        self.assertTrue(np.isfinite(h[water['initial_body'] == 0]).all())
        self.assertTrue(np.isfinite(h[water['disputed']]).any())
        self.assertFalse(veg.any())

    def test_raw_measure_needs_no_second_pass(self):
        grid, plane, water, x, y = self.fixture()
        water['w'] = (water['initial_body'] > 0)*4
        del water['disputed']
        with patch.object(continuity.terrain, 'measure', wraps=continuity.terrain.measure) as measure:
            h, veg = self.measure(grid, plane, water)
        self.assertEqual(measure.call_count, 1)
        np.testing.assert_array_equal(np.isfinite(h), water['w'] == 0)
        self.assertFalse(veg.any())

    def test_inconsistent_exclusion_never_reaches_growth(self):
        grid, plane, water, x, y = self.fixture()
        for patch_ in (
                dict(disputed=water['disputed'].astype('u1')),
                dict(disputed=water['disputed'][:, :1]),
                dict(disputed=water['disputed'] | (water['w'] > 0)),
                dict(initial_body=np.roll(water['initial_body'], 1, axis=1))):
            with self.subTest(fields=list(patch_)), self.assertRaisesRegex(ValueError, 'terrain exclusion'):
                self.measure(grid, plane, dict(water, **patch_))
        with self.assertRaisesRegex(ValueError, 'terrain exclusion'):
            continuity._screen_support(grid, plane, water['disputed'], water)
        del water['initial_body']
        with self.assertRaisesRegex(ValueError, 'terrain exclusion'):
            self.measure(grid, plane, water)

    def test_an_already_excluded_dispute_does_not_remeasure(self):
        grid, plane, water, x, y = self.fixture()
        water['un'] = water['disputed'].copy()
        plane['good'][water['un']] = False
        with patch.object(continuity.terrain, 'measure', wraps=continuity.terrain.measure) as measure:
            h, veg = self.measure(grid, plane, water)
        self.assertEqual(measure.call_count, 1)
        np.testing.assert_array_equal(np.isfinite(h), water['initial_body'] == 0)

    def test_previous_support_is_recomputed_from_grade_not_parent_heights(self):
        grid, plane, water, x, y = self.fixture()
        z = plane['z']
        z += 7.125
        np.savez(self.root/'land.npz', a=np.full_like(z, -8.5))
        h, veg = self.measure(grid, plane, water)
        self.assertTrue((h[water['initial_body'] == 0] == 7.125).all())
        log = load(self.out/'continuity.json')
        self.assertEqual(log['restored_anchors'], 8)
        self.assertEqual(log['previous'], 616)
        self.assertEqual(log['new_anchors'], 0)

    def test_direct_and_screened_entrypoints_share_the_bound_module(self):
        from observation import Scene, arrays, persist
        import test_water_survey
        sample = test_water_survey.Survey()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        sample.dry_map()
        scene = Scene(sample.root, check=False)
        folder = scene.out
        assemble = self.enterContext(patch.object(builders._assembly, 'assemble'))
        builders.build(scene)
        self.assertIs(assemble.call_args.kwargs['scope'], builders.scope)
        water, ledger = water_guard.screen(arrays(folder/'water.npz'), load(folder/'water.json'),
                                          arrays(folder/'plane.npz'))
        persist(folder/'water.npz', **water)
        save(folder/'water.json', ledger)
        proof = dict(guard=sha(water_guard.__file__), surface=sha(continuity.__file__))
        path = sample.root/'variant.json'
        save(path, proof)
        for scope in (None, continuity.updated):
            builders.build(scene, scope_fn=scope)
            self.assertIs(assemble.call_args.kwargs['scope'], continuity.updated)
        assemble.reset_mock()
        with self.assertRaisesRegex(ValueError, 'screened terrain scope'):
            builders.build(scene, scope_fn=builders.scope)
        save(path, dict(proof, surface='expired'))
        with self.assertRaisesRegex(ValueError, 'changed terrain support'):
            builders.build(scene)
        assemble.assert_not_called()
