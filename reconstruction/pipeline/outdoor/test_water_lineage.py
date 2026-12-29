"""Borrowing observations entails every intermediate handoff, before and after a screen."""
import shutil
import unittest

from coreio import fingerprint, load, save, sha
import continuity
from scene_pipeline import water_state
import test_water_commit
import water_guard as guard
import water_review as review


class SharedSurvey(unittest.TestCase):
    def setUp(self):
        case = test_water_commit.CommitInputs()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.first, self.base = case.root, case.out
        self.site = self.first.parent
        save(self.first/'source.json', dict(files=[], digest=fingerprint([])))
        save(self.base/'qa.json', {})
        for key in ('water.npz', 'water.json', 'grid.npz', 'plane.npz', 'semantic_votes.npz'):
            shutil.copyfile(self.base/key, self.first/'map'/key)
        save(self.base/'domain.json', dict(
            plane=sha(self.base/'plane.npz'), terrain_votes='grid.npz:vote/v1',
            terrain_land=water_state.terrain_result(self.base, sha(self.base/'land.npz'))))
        self.a = self.inherit('a', self.first)
        self.b = self.inherit('b', self.a)
        self.middle = self.inherit('screen', self.b, screen=True)
        self.d = self.inherit('d', self.middle)
        self.e = self.inherit('e', self.d)
        self.final = self.inherit('second', self.e, screen=True)

    def inherit(self, name, parent, *, screen=False):
        root = self.site/name
        root.mkdir()
        shutil.copytree(self.base, root/'assembly')
        if screen:
            guard.copy_inputs(parent, root)
            for k in ('water.npz', 'water.json'):
                shutil.copyfile(parent/'map'/k, root/'map'/k)
        else:
            for k in ('source.json', 'map'):
                (root/k).symlink_to(parent/k)
            save(root/'variant.json', dict(parent=str(parent), source=fingerprint([]),
                                           baseline=sha(parent/'assembly/Scene.blend'),
                                           code=sha(continuity.__file__)))
        return root

    def check(self, valid, root=None):
        root = root or self.final
        for fn, args, kwargs in (
            (guard._screened_map, (root/'map',), {}),
            (review.check_assembly, (root,), dict(for_write=True)),
            (review.parent_inputs, (root, 'tag'), {}),
        ):
            with self.subTest(entry=fn.__name__, valid=valid):
                if valid:
                    try:
                        result = fn(*args, **kwargs)
                    except ValueError as exc:
                        self.fail(f'valid chain rejected at {fn.__name__}: {exc}')
                    if fn is guard._screened_map:
                        self.assertTrue(result)
                else:
                    with self.assertRaises(ValueError):
                        fn(*args, **kwargs)

    def test_every_driver_and_observation_owner_before_two_screens(self):
        self.check(True)
        for node, keys in ((self.a, ('code', 'baseline', 'source')),
                           (self.d, ('code', 'baseline', 'source')),
                           (self.middle, ('guard', 'surface', 'regions', 'ledger', 'shores',
                                          'crests', 'source', 'pilot', 'parent'))):
            file = node/'variant.json'
            before = file.read_bytes()
            for key in keys:
                for remove in (True, False):
                    record = load(file)
                    if remove:
                        del record[key]
                    else:
                        record[key] = 'expired'
                    save(file, record)
                    with self.subTest(key=key, remove=remove):
                        self.check(False)
                    file.write_bytes(before)
        self.check(True, self.e)

    def test_an_equivalent_file_cannot_skip_an_intermediate_owner(self):
        for node, key, target in ([(self.b, 'map', self.first), (self.e, 'map', self.middle)]
                                  + [(self.middle, 'map/'+k, self.first) for k in
                                     ('grid.npz', 'plane.npz', 'semantic_votes.npz',
                                      'domain.json', 'evidence.json')]):
            link = node/key
            old = link.readlink()
            link.unlink()
            link.symlink_to(target/key)
            self.assertTrue(link.samefile(old))
            with self.subTest(key=key):
                self.check(False)
                if node is self.middle:
                    with self.assertRaises(ValueError):
                        guard.copy_inputs(self.b, self.middle)
            link.unlink()
            link.symlink_to(old)
        self.check(True)

    def test_missing_redirected_or_replaced_map_owner(self):
        file = self.middle/'variant.json'
        other = self.middle/'stored'
        file.rename(other)
        self.check(False)
        file.symlink_to(other)
        self.check(False)
        file.unlink()
        other.rename(file)
        for name in ('grid.npz', 'plane.npz'):
            path = self.middle/'map'/name
            src = path.readlink()
            path.unlink()
            shutil.copyfile(src, path)
            self.check(False)
            path.unlink()
            path.symlink_to(src)
        for name in ('water.json', 'water.npz'):
            path = self.middle/'map'/name
            path.rename(other)
            path.symlink_to(other)
            self.check(False)
            path.unlink()
            other.rename(path)
        self.check(True)

    def test_exact_record_sequence_is_bound_at_commit_even_after_structural_passes(self):
        nodes = (self.a, self.b, self.middle, self.d, self.e, self.final)
        result = review.parent_inputs(self.final, 'tag')
        self.assertEqual(result.get('water_map'), dict(
            version=1, owners={node.name:sha(node/'variant.json') for node in nodes}))
        child = self.site/'child'
        child.mkdir()
        (child/'assembly').symlink_to(self.final/'assembly')
        (child/'map').symlink_to(self.final/'map')
        save(child/'structure.json', dict(parent=self.final.name, applied=False,
                                          old_scene=sha(self.final/'assembly/Scene.blend')))
        self.assertEqual(review.parent_inputs(child, 'tag')['water_map'], result['water_map'])
        review.check_assembly(child, for_write=True)
        ledger = self.a/'variant.json'
        ledger.write_bytes(ledger.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'evidence or parent'):
            review._verify_inputs(self.final, self.base, dict(
                tag='tag', inputs=result, record=result['record']))
        save(ledger, dict(load(ledger), code='expired'))
        with self.assertRaises(ValueError):
            review.parent_inputs(child, 'tag')
        with self.assertRaises(ValueError):
            review.check_assembly(child, for_write=True)

    def test_inherited_raw_map_cannot_be_declared_ready_for_review(self):
        self.assertFalse(guard._screened_map(self.b/'map'))
        with self.assertRaisesRegex(ValueError, 'screened water map'):
            review.parent_inputs(self.b, 'tag')
        with self.assertRaisesRegex(ValueError, 'screened water map'):
            review.check_assembly(self.b, for_write=True)
        review.check_assembly(self.b, for_write=False)
