"""A checked vote map can feed a first assembly or one explicit variant chain."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import shutil
import unittest
from unittest.mock import patch

from coreio import save, sha
from scene_pipeline.contracts import MAP_INPUTS
from scene_pipeline.lod1 import assembly
import continuity
import water_guard


class AssemblyMap(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.site = Path(tmp).resolve()

    def batch(self, name, parent=None, *, screen=False):
        root = self.site/name
        root.mkdir()
        if parent is not None:
            fields = dict(guard=sha(water_guard.__file__)) if screen else dict(code=sha(continuity.__file__))
            save(root/'variant.json', dict(parent=str(parent), **fields))
        if parent is None or screen:
            (root/'map').mkdir()
        else:
            (root/'map').symlink_to(parent/'map')
        return root

    def test_screened_owner_and_inherited_map_are_distinct(self):
        root = self.batch('original')
        screened = self.batch('screened', root, screen=True)
        first = self.batch('first', root)
        second = self.batch('second', screened)
        third = self.batch('third', second)
        for folder in (root, first):
            self.assertFalse(water_guard._screened_map(folder/'map'))
        for folder in (screened, second, third):
            self.assertTrue(water_guard._screened_map(folder/'map'))
        link = screened/'map'
        link.rename(screened/'owned')
        link.symlink_to(root/'map')
        for folder in (screened, second, third):
            with self.subTest(batch=folder.name), self.assertRaisesRegex(ValueError, 'must own'):
                water_guard._screened_map(folder/'map')
        link.unlink()
        (screened/'owned').rename(link)
        for other in (root, first):
            (second/'map').unlink()
            (second/'map').symlink_to(other/'map')
            with self.assertRaisesRegex(ValueError, 'foreign inherited'):
                water_guard._screened_map(third/'map')
        (second/'map').unlink()
        (second/'map').mkdir()
        with self.assertRaisesRegex(ValueError, 'foreign inherited'):
            water_guard._screened_map(second/'map')
        (root/'map').rmdir()
        (root/'map').symlink_to(screened/'map')
        with self.assertRaisesRegex(ValueError, 'unverified inherited'):
            water_guard._screened_map(root/'map')

    def test_inherited_map_rejects_cycles_and_expired_handoffs(self):
        a = self.batch('first')
        b = self.batch('next', a)
        save(b/'variant.json', dict(parent=str(a), code='expired'))
        with self.assertRaisesRegex(ValueError, 'unverified inherited'):
            water_guard._screened_map(b/'map')
        (a/'map').rmdir()
        (a/'map').symlink_to(b/'map')
        for source, target in [(a, b), (b, a)]:
            save(source/'variant.json', dict(parent=str(target), code=sha(continuity.__file__)))
        with self.assertRaisesRegex(ValueError, 'map chain'):
            water_guard._screened_map(b/'map')

    def test_both_copies_must_match_the_previously_checked_map(self):
        folder = self.batch('pilot')
        scene = SimpleNamespace(root=folder, out=folder/'map')
        for name in MAP_INPUTS:
            (scene.out/name).write_bytes(name.encode())
        original = assembly.map_inputs(scene)
        self.assertEqual(set(original), set(MAP_INPUTS))
        for layer in MAP_INPUTS:
            for target in ('base', 'assembly', 'both'):
                copy = shutil.copyfile

                def late(source, dest):
                    copy(source, dest)
                    if dest.name == layer and target in ('both', dest.parent.name):
                        dest.write_bytes(b'other')

                with self.subTest(layer=layer, target=target), patch.object(shutil, 'copyfile', late):
                    with self.assertRaisesRegex(ValueError, 'map snapshot'):
                        assembly._snapshot(scene, original)
        baseline, active = assembly._snapshot(scene, original)
        for name in MAP_INPUTS:
            self.assertEqual(sha(baseline/name), original[name])
            self.assertEqual(sha(active/name), original[name])
