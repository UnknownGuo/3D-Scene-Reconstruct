"""Script imports must retain the same screened terrain operator as module calls."""
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import builders
import continuity
from coreio import load, save, sha
from observation import arrays, persist
import test_water_survey
import water_guard


class GroundEntry(unittest.TestCase):
    def test_cli_runs_screened_parent_under_the_bound_operator(self):
        fixture = test_water_survey.Survey()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.dry_map()
        parent = fixture.root
        (parent/"mvs/images").mkdir(exist_ok=True)
        folder = parent/'map'
        codes, ledger = water_guard.screen(arrays(folder/'water.npz'), load(folder/'water.json'),
                                          arrays(folder/'plane.npz'))
        persist(folder/'water.npz', **codes)
        save(folder/'water.json', ledger)
        save(parent/'variant.json', dict(guard=sha(water_guard.__file__), surface=sha(continuity.__file__)))
        out = parent/'assembly'
        save(out/'qa.json', {})
        (out/'Scene.blend').write_bytes(b'synthetic')
        land = dict(src=np.ones((1, 2), 'u1'), h=np.zeros((1, 2)), w=codes['w'], level=codes['level'])
        persist(out/'land.npz', **land)
        save(out/'coarse.json', dict(visible={}))

        target = Path(self.enterContext(TemporaryDirectory(dir=parent.parent))).resolve()
        calls = []

        def assemble(scene, *, scope, **kwargs):
            self.assertIs(scope, continuity.updated)
            calls.append(scene.root)
            place = scene.root/'assembly'
            place.mkdir()
            persist(place/'land.npz', **land)
            save(place/'coarse.json', dict(visible={}))
            save(place/'continuity.json', dict(restored_anchors=0))
            return place

        def path(site, name):
            self.assertEqual(site, 'synthetic')
            return {'before':parent, 'after':target}[name]

        self.enterContext(patch.object(builders._assembly, 'assemble', side_effect=assemble))
        self.enterContext(patch.object(builders, 'geometry'))
        self.enterContext(patch.object(builders, 'path_for', side_effect=path))
        self.enterContext(patch.object(sys, 'argv', [continuity.__file__, 'synthetic', 'before', 'after']))
        try:
            runpy.run_path(continuity.__file__, run_name='__main__')
        except ValueError as error:
            self.fail(f'valid screened parent refused by CLI: {error}')
        self.assertEqual(calls, [target])
        self.assertEqual(load(target/'assembly/delta.json')['new_confirmed'], 0)
        self.assertEqual(load(target/'variant.json')['parent'], str(parent))
