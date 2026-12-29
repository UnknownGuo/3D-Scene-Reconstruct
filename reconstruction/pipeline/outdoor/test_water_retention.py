"""Reassembling inherited maps must keep the original measured surface class."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import builders
import continuity as land
from coreio import save, sha
from observation import Scene
import test_water_survey


def survey(z, green):
    good = np.ones(z.shape, bool)
    plane = dict(z=z, grade=z*0, good=good)
    vote = np.zeros((*z.shape, 7))
    aux = vote.astype('u1')
    aux[:, :, 3] = green
    return dict(vote=vote, aux=aux, f=np.stack([z-.04, z, z+.04]),
                rgb=np.zeros((*z.shape, 3)), num=good*12, agree=good*27,
                cnt=good*27, mid=z), plane


def released(closed):
    return dict(w=closed*0, un=closed & False, initial_body=closed*1, disputed=closed)


class Inheritance(unittest.TestCase):
    def test_vegetated_path_class_survives_direct_support_after_release(self):
        y, x = np.indices((18, 36))
        closed = x < 9
        for step, prior, growth in ((1.25, 466, 9), (1.5, 464, 11), (2., 450, 24)):
            for green in (68, 80, 98):
                with self.subTest(step=step, green=green):
                    z = step*((x == 9) & (y % 2 == 1))
                    d, p = survey(z, green)
                    d['aux'][closed, 3] = min(green, 80)
                    before, plant = land.terrain.measure(d, p, closed)
                    base = np.isfinite(before)
                    self.assertEqual(int(base.sum()), prior)
                    grown, covered, _ = land.grow_valid(before, plant, d, p, closed)
                    old = np.isfinite(grown)
                    self.assertEqual(int(old.sum()), prior + (growth if green > 68 else 0))
                    active, veg, _ = land._screen_support(d, p, closed & False, released(closed))
                    self.assertEqual(int(np.isfinite(active).sum()), 639)
                    np.testing.assert_array_equal(active[old], grown[old])
                    np.testing.assert_array_equal(veg[old], covered[old])
                    expected = (old & ~base) if green == 80 else (green > 80) & (x >= 9) & (z == 0)
                    np.testing.assert_array_equal(veg, expected)

    def test_vegetated_path_does_not_reclassify_a_soil_path(self):
        y, x = np.indices((18, 36))
        z = 1.5*((x == 9) & (y % 2 == 1))
        d, p = survey(z, 68)
        d['vote'][:, :, 4] = .7
        closed = x < 9
        before, plant = land.terrain.measure(d, p, closed)
        grown, covered, _ = land.grow_valid(before, plant, d, p, closed)
        self.assertEqual(int((np.isfinite(grown) & ~np.isfinite(before)).sum()), 11)
        self.assertFalse(covered.any())
        h, v, _ = land._screen_support(d, p, closed & False, released(closed))
        self.assertEqual(int(np.isfinite(h).sum()), 639)
        self.assertFalse(v.any())

    def test_a_second_screen_cannot_extend_the_continuity_range(self):
        y, x = np.indices((8, 150))
        d, p = survey(x*0., 80)
        closed = x == 0
        wet = closed & False

        def direct(d, p, mask):
            return np.where((x == 1) | ((x == 2) & ~mask.any()), 0., np.nan), wet.copy()

        with patch.object(land.terrain, 'measure', side_effect=direct):
            a, v, count = land._screen_support(d, p, wet, released(closed))
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(np.isfinite(a), (x == 1) | (x == 2))
        h, cover, _ = land.grow_valid(a, v, d, p, wet)
        inside = (y > 0) & (y < y.max())
        np.testing.assert_array_equal(cover, inside & (x >= 2) & (x <= 114))
        self.assertFalse(np.isfinite(h[:, 115:]).any())

    def test_empty_dispute_has_exact_shape(self):
        closed = np.zeros((8, 10), bool)
        d, p = survey(closed*0., 80)
        valid = released(closed)
        self.assertEqual(land._screen_support(d, p, closed, valid)[2], 0)
        with self.assertRaisesRegex(ValueError, 'terrain exclusion'):
            land._screen_support(d, p, closed, dict(valid, disputed=closed[:, :1]))

    def test_inherited_raw_map_rebuild_uses_the_continuous_surface(self):
        fixture = test_water_survey.Survey()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.dry_map()
        parent = fixture.root
        (parent/'mvs/images').mkdir(exist_ok=True)
        child = Path(self.enterContext(TemporaryDirectory(dir=parent.parent))).resolve()
        for item in parent.iterdir():
            if item.name != 'assembly':
                (child/item.name).symlink_to(item)
        save(child/'variant.json', dict(parent=str(parent), code=sha(land.__file__)))
        scene = Scene(child, check=False)
        assemble = self.enterContext(patch.object(builders._assembly, 'assemble'))
        builders.build(scene)
        self.assertIs(assemble.call_args.kwargs['scope'], land.updated)
        assemble.reset_mock()
        with self.assertRaisesRegex(ValueError, 'terrain scope'):
            builders.build(scene, scope_fn=builders.scope)
        save(child/'variant.json', dict(parent=str(parent), code='expired'))
        with self.assertRaisesRegex(ValueError, 'inherited water map'):
            builders.build(scene)
        assemble.assert_not_called()
