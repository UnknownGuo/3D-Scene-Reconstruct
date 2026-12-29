"""The independent road reader has to terminate on its own, even outside inspection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save
from observation import persist
import check_water_review as check


class RoadHistory(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.old = root/'origin'
        self.child = root/'changed'
        self.road = np.eye(4, dtype=bool)
        self.new = np.fliplr(self.road)
        (self.old/'assembly').mkdir(parents=True)
        persist(self.old/'assembly/materials.npz', direct=self.road)

    def test_cycle_stops_before_reading_an_owner_twice(self):
        for length in (1, 2):
            save(self.child/'structure.json', dict(parent=(self.child if length == 1 else self.old).name,
                                                    applied=False))
            save(self.old/'structure.json', dict(parent=self.child.name, applied=False))
            read = set()

            def once(path):
                if path in read:
                    self.fail('road history revisited a known owner')
                read.add(path)
                return load(path)

            with self.subTest(length=length), patch.object(check, 'load', side_effect=once):
                with self.assertRaisesRegex(ValueError, 'cyclic road history'):
                    check.road_history(self.child, self.new)
                self.assertEqual(len(read), length)

    def test_same_materials_do_not_prove_local_parentage(self):
        alias = self.child.parent/'other'
        alias.symlink_to(self.old)
        self.assertTrue(alias.samefile(self.old))
        for parent in (alias.name, str(self.child/'..'/self.old.name)):
            save(self.child/'structure.json', dict(parent=parent, applied=True))
            with self.subTest(parent=parent), self.assertRaisesRegex(ValueError, 'invalid road history'):
                check.road_history(self.child, self.new)
        save(self.child/'structure.json', dict(parent=self.old.name, applied=True))
        np.testing.assert_array_equal(check.road_history(self.child, self.new), self.road | self.new)

    def test_a_nested_directory_is_not_a_peer_even_without_links(self):
        folder = self.child.parent/'stage'/'other'
        folder.mkdir(parents=True)
        self.assertEqual(folder.resolve(), folder)
        save(self.child/'structure.json', dict(parent='stage/other', applied=False))
        with self.assertRaisesRegex(ValueError, 'invalid road history'):
            check.road_history(self.child, self.new)
