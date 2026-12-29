"""Fail before publishing an incomplete water map through a chain of screens."""
import unittest
from unittest.mock import patch

from coreio import save
import test_water_lineage
import water_guard


class Original(unittest.TestCase):
    def setUp(self):
        f = self.family = test_water_lineage.SharedSurvey()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.source = f.final
        self.dest = f.site/'target'
        self.dest.mkdir()

    def reject(self, why):
        class Copied(Exception):
            pass

        with patch.object(water_guard, 'copy_inputs', side_effect=Copied) as copy:
            try:
                with self.assertRaisesRegex(ValueError, why):
                    water_guard.operate(self.source, self.dest)
            except (OSError, EOFError, TypeError, AttributeError, Copied) as error:
                self.fail(f'incomplete source reached a later operation: {error!r}')
            copy.assert_not_called()
        self.assertFalse(list(self.dest.iterdir()))

    def test_observations_must_be_readable_before_the_first_copy(self):
        root = self.family.first
        for key in ('grid.npz', 'semantic_votes.npz', 'domain.json', 'evidence.json', 'plane.npz'):
            file = root/'map'/key
            data = file.read_bytes()
            file.unlink()
            with self.subTest(item=key, kind='absent'):
                self.reject('missing water observation')
            file.touch()
            with self.subTest(item=key, kind='empty'):
                self.reject('empty water observation')
            file.write_bytes(data)
        self.assertTrue(water_guard._screened_map(self.source/'map'))

    def test_malformed_intermediate_record_cannot_reach_the_copy_stage(self):
        file = self.family.middle/'variant.json'
        original = file.read_bytes()
        for bad in (None, [], True, 'text'):
            save(file, bad)
            with self.subTest(item=bad):
                self.reject('invalid water map record')
        file.write_bytes(original)
        self.assertTrue(water_guard._screened_map(self.source/'map'))

    def test_inaccessible_observation_is_reported_before_copy(self):
        from pathlib import Path
        original = Path.open
        folder = self.family.first/'map'

        def read(file, *args, **kwargs):
            if file == folder/'domain.json':
                raise PermissionError('fixture')
            return original(file, *args, **kwargs)

        with patch.object(Path, 'open', read):
            self.reject('unreadable water observation')

    def test_first_handoff_checks_the_full_set_before_linking(self):
        f = self.family
        dormant = f.first/'map/semantic_votes.npz'
        dormant.unlink()
        with self.assertRaisesRegex(ValueError, 'missing water observation'):
            water_guard.copy_inputs(f.first, self.dest)
        self.assertFalse(list(self.dest.iterdir()))
