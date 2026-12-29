"""Compare a sparse projection with independent expected frame and cell counts."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import water_consensus as consensus
from scene_pipeline import water_rays as rays


class Rays(unittest.TestCase):
    @staticmethod
    def observe(order):
        points = np.arange(6)
        values = np.zeros((7, 1, 6), np.uint8)
        values[5, 0, [1, 2]] = 140
        masks = np.array([[32, 0, 32, 33, 2, 0]], np.uint8)
        depths = np.array([[5, 4., 0, 5, 5, 1.]])
        # The first point is directly below camera 'a'. Camera 'b'
        # does not project that cell. The last point is occluded.
        def camera(dx):
            return (None, None, np.array([dx, .25, 5.]), None, 6, 1)
        scene = SimpleNamespace(o=np.zeros(2), names=order, root=Path('.'), depth=Path('.'),
                                fs={n:camera(.25 if n == 'a' else -1.) for n in order},
                                allowed=set(order), hashes={n:'ok' for n in order}, mask_dir=Path('.'),
                                packet=lambda n: (None, values), read_depth=lambda name: depths)

        def project(xyz, frame):
            valid = (points > 0) | (frame[2][0] > 0)
            return np.c_[points, points*0], np.full(6, 5.), valid

        records = {n:dict(z_sha='ok') for n in order}
        with patch.object(consensus, 'project', project), patch.object(consensus, 'masks', return_value=masks), \
                patch.object(consensus, 'checked_depth', return_value=dict(frames=[])), \
                patch.object(consensus, 'frame_index', return_value=records), \
                patch.object(consensus, 'sha', return_value='ok'):
            return consensus.projected(scene, np.ones((1, 6), int), np.zeros((1, 6)))

    def test_mixed_rays_reproduce_both_margins_and_directions(self):
        raw, log = self.observe(['a', 'b'])
        self.assertEqual(log, [['a', 6, 5, 3], ['b', 5, 4, 2]])
        expected = [[1, 1, 1, 1, 0, 0, 0, 1, 0], [2, 2, 2, 0, 2, 0, 0, 0, 0],
                    [2, 2, 2, 2, 2, 0, 0, 0, 0], [2, 2, 0, 0, 0, 2, 0, 2, 0],
                    [2, 2, 0, 0, 0, 0, 2, 2, 0], [2, 0, 0, 0, 0, 0, 0, 0, 2]]
        np.testing.assert_array_equal(raw['count'], expected)
        np.testing.assert_array_equal(raw['azimuth'].sum(axis=1), [0, 2, 2, 2, 2, 0])
        np.testing.assert_array_equal(raw['yes'].sum(axis=1), [0, 2, 2, 0, 0, 0])
        np.testing.assert_array_equal(raw['ray_cell'], [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        proof = rays.verify(raw, log)
        self.assertEqual(proof['kind'], 'individual rays')
        reverse, views = self.observe(['b', 'a'])
        for key in raw:
            np.testing.assert_array_equal(raw[key], reverse[key])
        self.assertEqual(proof, rays.verify(reverse, views))
        self.assertEqual(proof, rays.verify(raw, views))

    def test_same_totals_cannot_replace_individual_rays(self):
        raw, log = self.observe(['a', 'b'])
        with self.assertRaises(ValueError):
            rays.verify(raw, [['a', 6, 4, 2], ['b', 5, 5, 3]])
        for key in ('ray_cell', 'ray_code'):
            for field in (None, raw[key][:-1], raw[key].astype(float), raw[key][:, None]):
                bad = raw.copy()
                if field is None:
                    del bad[key]
                else:
                    bad[key] = field
                with self.assertRaises(ValueError):
                    rays.verify(bad, log)
        for key, i, value in (('ray_cell', 1, 0), ('ray_cell', -1, 6),
                              ('ray_code', 0, 1000), ('ray_code', 0, rays.FIRST | rays.DRY),
                              ('ray_code', 0, rays.FIRST | rays.CLASH)):
            field = raw[key].copy()
            field[i] = value
            with self.assertRaises(ValueError):
                rays.verify(dict(raw, **{key:field}), log)
        for key in ('count', 'azimuth', 'yes'):
            field = raw[key].copy()
            field[[0, 1]] = field[[1, 0]]
            with self.assertRaises(ValueError):
                rays.verify(dict(raw, **{key:field}), log)

    def test_ray_order_and_per_frame_exclusion_are_independent_checks(self):
        raw, log = self.observe(['a', 'b'])
        swapped = {key:value.copy() for key, value in raw.items()}
        for key in ('ray_cell', 'ray_code'):
            swapped[key][[0, 1]] = raw[key][[1, 0]]
        # Both sets of counts still match. The row is no longer canonical.
        with self.assertRaisesRegex(ValueError, 'duplicate or foreign'):
            rays.verify(swapped, log)
        # Reject mutually exclusive classes before aggregating the row.
        code = raw['ray_code'].copy()
        code[0] |= rays.CLASH
        with self.assertRaisesRegex(ValueError, 'invalid water ray flags'):
            rays.verify(dict(raw, ray_code=code), log)

    def test_compact_groups_cannot_hide_mixed_classifications_or_coverage(self):
        counts = np.tile([8, 7, 7, 7, 7, 0, 0, 7, 1], (3, 1))
        views = [[str(i), 3, 3, 3] for i in range(7)] + [['last', 3, 0, 0]]
        self.assertEqual(rays.verify(dict(count=counts), views)['kind'], 'unanimous group')
        fewer = counts.copy()
        fewer[1, 3] -= 1
        with self.assertRaises(ValueError):
            rays.verify(dict(count=fewer), views)
        different = counts.copy()
        different[0] = [8, 8, 8, 8, 8, 0, 0, 8, 0]
        different[1] = [8, 6, 6, 6, 6, 0, 0, 6, 2]
        with self.assertRaises(ValueError):
            rays.verify(dict(count=different), views)

    def test_margins_with_no_joint_assignment(self):
        # Three mutually exclusive kinds. Each binary marginal admits a
        # matrix but their conjunction has no common frame/cell assignment.
        counts = np.array([[3, 2, 0, 0, 0, 0, 0, 0, 1], [3, 1, 1, 1, 1, 0, 0, 0, 2],
                           [3, 3, 2, 2, 2, 0, 0, 0, 0]])
        views = [['a', 3, 1, 0], ['b', 3, 3, 1], ['c', 3, 2, 2]]
        np.testing.assert_array_equal(counts[:, :3].sum(axis=0), [9, 6, 3])
        with self.assertRaises(ValueError):
            rays.verify(dict(count=counts), views)

    def test_empty_projection(self):
        raw = dict(indices=np.array([], int), count=np.zeros((0, 9), int),
                   azimuth=np.zeros((0, 8), int), yes=np.zeros((0, 8), int), **rays.pack({}))
        self.assertEqual(rays.verify(raw, [])['kind'], 'individual rays')

    def test_rays_are_bound_even_when_every_count_is_unchanged(self):
        # Two positive views of a single cell. Swapping their directions
        # alters neither frame totals nor the final directional histogram.
        views = [['a', 1, 1, 1], ['b', 1, 1, 1]]
        raw = dict(indices=np.array([2]), count=np.array([[2, 2, 2, 2, 2, 0, 0, 0, 0]]),
                   azimuth=np.array([[1, 1, 0, 0, 0, 0, 0, 0]]),
                   yes=np.array([[1, 1, 0, 0, 0, 0, 0, 0]]), ray_cell=np.zeros(2, np.uint32),
                   ray_code=np.array([3, 35], np.uint16))
        original = rays.verify(raw, views)
        swapped = rays.verify(dict(raw, ray_code=raw['ray_code'][::-1]), views)
        a = consensus.vote_identity({}, views, [], rays=original)
        b = consensus.vote_identity({}, views, [], rays=swapped)
        self.assertNotEqual(a['digest'], b['digest'])
        compact = rays.verify({k:v for k, v in raw.items() if not k.startswith('ray_')}, views)
        self.assertNotEqual(a['digest'], consensus.vote_identity({}, views, [], rays=compact)['digest'])

    def test_equal_marginal_totals_do_not_prove_uniform_coverage(self):
        counts = np.array([[2, 2, 2, 2, 2, 0, 0, 2, 0]]*2 + [[0]*9])
        views = [['a', 3, 3, 3], ['b', 1, 1, 1]]
        with self.assertRaisesRegex(ValueError, 'mixed coverage'):
            rays.verify(dict(count=counts), views)

    def test_excess_events_and_truncated_cell_address(self):
        raw, log = self.observe(['a', 'b'])
        for key in ('ray_cell', 'ray_code'):
            raw[key] = np.append(raw[key], raw[key][-1])
        with self.assertRaisesRegex(ValueError, 'invalid water ray columns'):
            rays.verify(raw, log)
        empty = np.zeros(0, bool)
        with self.assertRaisesRegex(ValueError, 'oversized water footprint'):
            rays.encode(np.array([2**32]), np.array([False]), np.empty((0, 5), bool),
                        empty, empty, np.zeros(0, int))
