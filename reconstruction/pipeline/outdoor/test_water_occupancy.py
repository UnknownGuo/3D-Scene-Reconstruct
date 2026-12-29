"""At a slanted wall a pixel-centred veto can extend the original raster."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import shapely as sh

from builders import objects
from coreio import load, save, sha
from observation import arrays
import test_water_commit as commit
import water_review as review


def place(out, poly):
    file = out/'inventory.json'
    save(file, [dict(cls='building', polygon=sh.to_geojson(poly))])
    receipt = out/'coarse.json'
    if receipt.is_file():
        save(receipt, dict(load(receipt), inventory=sha(file)))


class Occupancy(unittest.TestCase):
    def test_actual_centres_and_existing_protection_both_survive(self):
        f = commit.CommitInputs()
        self.addCleanup(f.doCleanups)
        f.setUp()
        path = f.out/'built.npy'
        existing = np.load(path)
        # Column 15, row 2 is (7.75, 1.25). At that height the left
        # edge is start + 0.20 m. Both cases have the same coarse mask.
        for start, inside in ((7.51, True), (7.56, False)):
            poly = sh.Polygon([(start,.9), (9.98,.9), (9.98,4.4), (start+2.,4.4)])
            place(f.out, poly)
            original = existing | objects.raster(poly, existing.shape)
            self.assertTrue(original[1, 15])
            self.assertFalse(original[2, 15])
            original[10, 15] = True  # a separate, late restriction
            np.save(path, original)
            expected = f.target.copy()
            expected[[1, 10], 15] = False
            expected[2, 15] = not inside
            with self.subTest(start=start):
                delta = review.plan(f.root, 'water', for_write=True)[0]
                np.testing.assert_array_equal(delta['add'], expected)
                self.assertEqual(delta['solid'][2, 15], inside)
                dest = f.root.with_name('inside' if inside else 'outside')
                review.run(f.root, dest, 'water')
                stored = arrays(dest/'assembly/water_evidence.npz')
                np.testing.assert_array_equal(stored['add'], expected)
                np.testing.assert_array_equal(stored['solid'], delta['solid'])
                for p in (path, dest/'assembly/built.npy'):
                    np.testing.assert_array_equal(np.load(p), original)

    def test_courtyard_is_not_filled_by_a_bounding_box(self):
        out = Path(self.enterContext(TemporaryDirectory()))
        outer = sh.box(1.25, 1.25, 8.25, 5.25)
        inner = sh.box(2.25, 2.25, 7.25, 4.25)
        house = outer.difference(inner)
        place(out, house)
        shape = (12, 20)
        mask = objects.raster(house, shape)
        np.save(out/'built.npy', mask)
        blocked = review.active_solid(out)
        self.assertFalse(mask[4, 8])
        self.assertTrue(blocked[4, 8])  # exact wall contact at 2.25 m
        self.assertFalse(blocked[5, 8])
        self.assertTrue(blocked[3, 8])
        self.assertFalse(blocked[0, 0])
        self.assertFalse((mask & ~blocked).any())

    def test_reopened_surface_cannot_change_at_assembled_solids(self):
        from check_water_review import check_occupants
        built = np.array([[True, False, False]])
        solid = np.array([[True, True, False]])
        none = np.zeros_like(built)
        for action in ('restore', 'expand'):
            for idx in range(3):
                change = np.zeros_like(built)
                change[0, idx] = True
                masks = (change, none) if action == 'expand' else (none, change)
                with self.subTest(action=action, idx=idx):
                    if idx == 2:
                        check_occupants(built, solid, *masks)
                    else:
                        with self.assertRaisesRegex(ValueError, 'building' if idx == 0 else 'protected object'):
                            check_occupants(built, solid, *masks)

    def test_tree_stems_and_rotated_contacts_extend_the_object_veto(self):
        from unittest.mock import patch
        tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        out = tmp/'assembly'
        out.mkdir()
        path = tmp/'assets/vehicles/truck.npz'
        path.parent.mkdir(parents=True)
        np.savez(path, v=[[0., 0., 1.]], contacts=[[2., 0., 0.]])
        truck = dict(cls='vehicle', center=[8.25, 7.25], template='truck',
                     template_scale=[2., 1., 1.], asset=sha(path),
                     R=[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        tree = dict(cls='tree', center=[15.25, .25])
        np.save(out/'built.npy', np.zeros((32, 32), bool))
        save(out/'inventory.json', [tree, truck, truck])
        with patch.object(review, 'P', tmp):
            veto = review.active_solid(out)
            self.assertTrue(veto[0, 30])
            self.assertTrue(veto[24, 16])
            self.assertFalse(veto[25, 16])
            self.assertFalse(veto[0, 0])
            path.write_bytes(path.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError, 'wrong vehicle'):
                review.active_solid(out)
