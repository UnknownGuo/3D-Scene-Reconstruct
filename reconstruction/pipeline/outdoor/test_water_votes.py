"""Validate the vote accounting contract before projecting indices into the grid."""
import unittest

import numpy as np

from test_water_ledger import isolated_writer


class VoteAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.writer = isolated_writer()

    def packet(self):
        # One valid water cell with eight usable views in three directions.
        views = np.array([[3, 3, 2, 0, 0, 0, 0, 0]], dtype='u2')
        return dict(indices=np.array([2]), azimuth=views, yes=views.copy(),
                    count=np.array([[8, 8, 8, 5, 4, 0, 0, 8, 0]], dtype='i4'))

    def check(self, raw):
        return self.writer.link_gate((2, 3), raw, 4.)['clear']

    def test_partial_overlap_and_overhead(self):
        raw = self.packet()
        self.assertTrue(self.check(raw)[0, 2])
        raw['yes'][0, 0] -= 1
        raw['azimuth'][0, 0] -= 1
        self.assertTrue(self.check(raw)[0, 2])

    def test_no_observations(self):
        raw = {key: value[:0] for key, value in self.packet().items()}
        self.assertFalse(self.check(raw).any())

    def test_bad_count_relationships(self):
        for row in [
            [8, 8, 8, 3, 3, 0, 0, 8, 0],  # union exceeds sum
            [8, 8, 6, 8, 4, 0, 0, 8, 0],  # detector exceeds union
            [8, 8, 8, 5, 4, 1, 0, 8, 0],  # positive and conflict
            [8, 8, 8, 5, 4, 0, 1, 8, 0],  # positive and dry
            [8, 8, 8, 5, 4, 0, 0, 9, 0],  # depth exceeds usable
            [8, 8, 8, 5, 4, -1, 0, 8, 0],
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                raw = self.packet()
                raw['count'][0] = row
                self.check(raw)

    def test_directional_overcount(self):
        for key in ('azimuth', 'yes'):
            raw = self.packet()
            raw[key][0, 0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(raw)

    def test_invalid_indices(self):
        for index in [-1, 6]:
            raw = self.packet()
            raw['indices'][0] = index
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.check(raw)

    def test_duplicate_index(self):
        raw = {key: np.repeat(value, 2, axis=0) for key, value in self.packet().items()}
        with self.assertRaises(ValueError):
            self.check(raw)

    def test_direction_shape_mismatch(self):
        raw = self.packet()
        raw['yes'] = raw['yes'][:, :1]
        with self.assertRaises(ValueError):
            self.check(raw)

    def test_fractional_votes(self):
        raw = self.packet()
        raw['count'] = raw['count'].astype(float)
        raw['count'][0, 1] += .25
        with self.assertRaises(ValueError):
            self.check(raw)
