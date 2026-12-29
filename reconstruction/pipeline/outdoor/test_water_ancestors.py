"""Screen the batch selected by the caller, including every inherited map hop."""
import unittest
from unittest.mock import patch

import numpy as np

from coreio import save, sha
import continuity
from observation import persist
import test_water_handoff
from test_water_regions import initial, plane
import water_guard as guard


class Chain(unittest.TestCase):
    def setUp(self):
        sample = test_water_handoff.AssemblyMap()
        self.addCleanup(sample.doCleanups)
        sample.setUp()
        self.batch = sample.batch
        self.dest = sample.site/'target'
        self.p = plane(np.zeros((12, 12)))
        self.water, self.book = initial(self.p)
        self.scanned, self.record = guard.screen(self.water, self.book, self.p)

    def write(self, root, screened):
        data, receipt = (self.scanned, self.record) if screened else (self.water, self.book)
        persist(root/'map/water.npz', **data)
        persist(root/'map/plane.npz', **self.p)
        save(root/'map/water.json', receipt)

    def verify(self, source, error=None):
        class Bound(Exception):
            pass
        with patch.object(guard, 'copy_inputs', side_effect=Bound) as copy:
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    try:
                        guard.operate(source, self.dest)
                    except Bound:
                        self.fail('accepted invalid screen ancestry or stage')
                copy.assert_not_called()
            else:
                with self.assertRaises(Bound):
                    guard.operate(source, self.dest)
                copy.assert_called_once_with(source, self.dest)
        self.assertFalse(self.dest.exists())

    def test_ancestor_and_every_direct_hop_are_checked_again(self):
        raw = self.batch('raw')
        self.write(raw, False)
        scanned = self.batch('screened', raw, screen=True)
        self.write(scanned, True)
        for index, owner in enumerate((raw, scanned)):
            a = self.batch(f'a{index}', owner)
            b = self.batch(f'b{index}', a)
            c = self.batch(f'c{index}', b)
            self.verify(c)
            plan = a/'variant.json'
            saved = plan.read_bytes()
            save(plan, dict(parent=str(owner), code='expired'))
            self.verify(c, 'inherited water map')
            plan.write_bytes(saved)
            (b/'map').unlink()
            (b/'map').symlink_to(owner/'map')
            self.assertTrue((a/'map').samefile(b/'map'))
            self.verify(c, 'foreign inherited')
            (b/'map').unlink()
            (b/'map').symlink_to(a/'map')
            self.verify(c)
        save(scanned/'variant.json', dict(guard=sha(guard.__file__), surface='expired'))
        self.verify(c, 'changed terrain')
        save(scanned/'variant.json', dict(guard=sha(guard.__file__), surface=sha(continuity.__file__)))
        self.verify(c)

    def test_matching_arrays_do_not_change_the_declared_stage(self):
        raw = self.batch('first')
        screened = self.batch('checked', raw, screen=True)
        for node, status in ((raw, False), (screened, True)):
            self.write(node, status)
            self.verify(node)
            self.write(node, not status)
            self.verify(node, 'stage mismatch')
