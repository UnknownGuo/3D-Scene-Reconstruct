"""Transaction failure must leave the diagnostic arrays but no success marker."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha
from observation import arrays, persist
from test_water_authorization import observation
from test_water_pools import project
import water_review as review


class CommitInputs(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp).resolve()/'parent'
        self.out = self.root/'assembly'
        self.out.mkdir(parents=True)
        parts, book, _, self.target = observation((7, 8))
        a, w, p, g, road, blocked = parts
        raw, refs = project(parts)
        for key, data in dict(land=a, water=w, plane=p, grid=g, solids={},
                              materials=dict(direct=road, reason=road.astype('u1')),
                              semantic_votes=dict(scores=g['vote'])).items():
            persist(self.out/(key+'.npz'), **data)
        save(self.out/'water.json', book)
        save(self.out/'inventory.json', [])
        save(self.out/'coarse.json', dict(inventory=sha(self.out/'inventory.json'),
                                           mesh_sha=sha(self.out/'solids.npz')))
        np.save(self.out/'built.npy', blocked)
        (self.out/'Scene.blend').write_bytes(b'parent')
        for key in ('domain.json', 'evidence.json'):
            save(self.root/'map'/key, {})
            save(self.out/key, {})
        self.record = self.root/'observations'
        save(self.record/'record.json', dict(binding={'views':'original'}))
        persist(self.record/'observation.npz', **raw)
        # Isolate the final checks. The camera reader has its own file-backed tests.
        self.enterContext(patch.object(review, '_observation_dir', return_value=self.record))
        self.enterContext(patch.object(review, 'provenance',
                          return_value=(raw, refs, sha(self.record/'record.json'))))
        self.enterContext(patch.object(review, 'input_links'))
        self.links = self.enterContext(patch.object(review, '_verify_links'))
        self.binding = self.enterContext(patch.object(review.water_consensus, 'projection_binding',
                                                       return_value={'views':'original'}))

    def test_parent_and_unchanged_copies_must_match_at_commit(self):
        before = review.parent_inputs(self.root, 'water')
        test = review.floor_test

        def modify(scene, out):
            test(scene, out)
            if key == 'child':
                np.save(out/'built.npy', self.target)
            if key == 'road':
                persist(self.out/'materials.npz', direct=self.target)
            if key == 'rays':
                persist(self.record/'observation.npz', changed=self.target)
            if key == 'frames':
                self.binding.return_value = {'views':'new'}

        for key, reason in [('road', 'parent assembly'), ('rays', 'water evidence'),
                            ('child', 'changed water input'), ('frames', 'during write')]:
            dest = self.root.parent/key
            files = {p:p.read_bytes() for p in (self.out/'materials.npz', self.record/'observation.npz')}
            with self.subTest(layer=key), patch.object(review, 'floor_test', side_effect=modify):
                with self.assertRaisesRegex(ValueError, reason):
                    review.run(self.root, dest, 'water')
                proof = arrays(dest/'assembly/water_evidence.npz')
                np.testing.assert_array_equal(proof['add'], self.target)
                self.assertFalse((dest/'surface.json').exists())
                self.assertFalse((dest/'diagnostics/water_checked.json').exists())
            self.binding.return_value = {'views':'original'}
            for path, data in files.items():
                path.write_bytes(data)
        dest = self.root.parent/'valid'
        try:
            review.run(self.root, dest, 'water')
        except ValueError as exc:
            self.fail(f'unchanged write rejected: {exc}')
        self.links.assert_called_with(self.root, dest)
        receipt = load(dest/'surface.json')
        self.assertEqual(receipt['added'], 24)
        self.assertEqual(receipt['inputs'], before)
        self.assertEqual(receipt['inputs'], load(dest/'assembly/water.json')['review']['inputs'])
