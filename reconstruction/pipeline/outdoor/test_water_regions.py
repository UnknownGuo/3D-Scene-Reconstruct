"""The grid, its independent screen and the downstream loader must agree."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from coreio import load
from observation import arrays
from scene_pipeline.water_ledger import check_body_ledger
from votes import water
from water_guard import screen


def plane(z, vote=None, good=None):
    z = np.asarray(z, dtype='f')
    v = np.tile(np.array([8, 0, 8, 8, 8, 0, 8, 8], dtype='u2'), (*z.shape, 1))
    if vote is not None:
        v[~vote] = 0
    return dict(z=z, good=np.ones(z.shape, bool) if good is None else good, v=v,
                grade=np.zeros_like(z), e=np.ones(z.shape, bool))


def initial(p):
    before = {k: a.copy() for k, a in p.items()}
    with TemporaryDirectory() as tmp:
        q = SimpleNamespace(shape=p['z'].shape, out=Path(tmp))
        water(q, p)
        c = arrays(q.out / 'water.npz')
        r = load(q.out / 'water.json')
    for k in p:
        np.testing.assert_array_equal(p[k], before[k])
    return c, r


class Regions(unittest.TestCase):
    def test_invalid_wet_codes_and_residual_height(self):
        for code, level in ((-1, np.nan), (3, .25), (0, 0.), (0, np.inf), (False, np.nan)):
            wet = code > 0
            c = dict(w=np.array([[code]]), level=np.array([[level]]),
                     body=np.array([[int(wet)]]))
            rows = [dict(id=1, cells=1, source='inferred', level=.25)] if wet else []
            with self.subTest(code=code, level=level), self.assertRaises(ValueError):
                check_body_ledger(c, rows, int(wet), 'test')

    def test_body_cannot_mix_codes_or_stable_provenance(self):
        c = dict(w=np.array([[2, 4]]), level=np.full((1, 2), .5), body=np.ones((1, 2), int))
        row = dict(id=1, cells=2, source='inferred', level=.5)
        for codes, source in (([2, 4], 'inferred'), ([4, 4], 'inferred'), ([2, 2], 'temporary')):
            c['w'][0] = codes
            with self.subTest(codes=codes, source=source), self.assertRaises(ValueError):
                check_body_ledger(c, [dict(row, source=source)], 2, 'parent')

    def test_forged_stable_sectors_are_not_reused(self):
        p = plane(np.zeros((12, 10)))
        c, r = initial(p)
        c['w'][:] = 2
        r['bodies'][0].update(source='inferred', sectors=[3., 3., 3.])
        with self.assertRaises(ValueError):
            screen(c, r, p)
