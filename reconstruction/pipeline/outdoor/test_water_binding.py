"""Disk-only observation/assembly fixtures. No registration or projection doubles in validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from coreio import load, save, sha, X
from observation import arrays, persist
from test_water_pools import pools, project
import water_review as review
import water_consensus as consensus


class BindingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work/'site'/'base'
        self.base, self.source = self.root/'assembly', self.root/'map'
        self.base.mkdir(parents=True)
        self.source.mkdir()
        (self.root/'mvs/sparse').mkdir(parents=True)
        (self.root/'mvs/sparse/cameras.bin').write_bytes(b'camera')
        self.dest = self.work/'checks/site/rays'
        self.parts = pools()
        a, water, plane, grid, direct, blocked = self.parts
        grid.update(aux=grid['vote'].astype('u1'))
        records = [dict(id=i, source='temporary', level=(i-1)*.5, cells=36) for i in (1, 2)]
        from water_guard import screen
        for row in records:
            row['sectors'] = []
        water, ledger = screen(water,dict(bodies=records,cells=72,rejected=[]),plane)
        save(self.source/'water.json',ledger)
        for k, v in [('water',water), ('plane',plane), ('grid',grid)]:
            persist(self.source/(k+'.npz'), **v)
        for path in self.source.iterdir():
            shutil.copyfile(path, self.base/path.name)
        persist(self.base/'land.npz', **a)
        persist(self.base/'materials.npz', direct=direct, reason=direct.astype('u1'))
        np.save(self.base/'built.npy',blocked)
        save(self.base/'inventory.json',[])
        self.names = [str(i) for i in range(8)]
        save(self.root/'source.json',dict(files=[dict(name=n,role='model') for n in self.names]))
        save(self.root/'undistorted.json',dict(images={n:'registered' for n in self.names}))
        shutil.copyfile(X/'SURFACE_REVIEW.md',self.work/'SURFACE_REVIEW.md')
        for module in (review,consensus):
            self.enterContext(patch.object(module,'path_for',lambda site,name:self.work/site/name))
        self.enterContext(patch.object(review,'X',self.work))
        def bind(root):
            return {('map/'+p.name):sha(p) for p in (root/'map').iterdir()}
        save(self.root/'alignment.json',{})
        self.enterContext(patch.object(consensus,'bind',bind))
        self.raw, self.report = project(self.parts, True)
        readings = {k:v for k,v in self.raw.items() if k not in ('groups','level')}
        views = [[n,48,48,48] for n in self.names]
        drivers = consensus.drivers()
        with patch.object(consensus,'bind',bind), patch.object(consensus,'X',self.work), \
                patch.object(consensus,'drivers',return_value=drivers), patch.object(consensus,'Scene'), \
                patch.object(consensus,'projected',return_value=(readings,views)):
            consensus.collect('site','base','rays')

    def plan(self):
        return review.plan(self.root,'rays')

    def test_collect_and_plan(self):
        delta, rows, *_ = self.plan()
        self.assertEqual([r['rays'] for r in rows], [384, 0])
        self.assertEqual(delta['add'].sum(),12)
        self.assertEqual(delta['adjust'].sum(),0)

    def test_equal_global_counts_cannot_move_votes_between_pools(self):
        file = self.dest/'observation.npz'
        votes = arrays(file)
        for key in ('count','yes','azimuth'):
            votes[key] = votes[key][::-1]
        persist(file,**votes)
        path = self.dest/'record.json'
        save(path,dict(load(path),data=sha(file)))
        with self.assertRaises(ValueError):
            self.plan()

    def test_assembly_derived_grade_is_replayed(self):
        plane = self.parts[2]
        file = self.base/'plane.npz'
        domain = self.base/'domain.json'
        np.savez(file,**plane)
        save(domain,dict(plane=sha(file),roof_guard=[]))
        self.assertEqual(self.plan()[0]['add'].sum(),12)
        for name in ('grade','z'):
            np.savez(file,**dict(plane,**{name:plane[name]+1}))
            save(domain,dict(plane=sha(file),roof_guard=[]))
            with self.assertRaises(ValueError):
                self.plan()

    def test_disallow_foreign_water(self):
        for directory in (self.base,self.source):
            path = directory/'water.json'
            prior = path.read_bytes()
            path.write_bytes(prior+b' ')
            with self.assertRaises(ValueError):
                self.plan()
            path.write_bytes(prior)

    def test_reject_changed_receipts(self):
        path = self.dest/'record.json'
        for field in ('accounting','groups','views','driver','contract','drivers','data'):
            with self.subTest(field=field):
                original = load(path)
                save(path,dict(original,**{field:[]}))
                with self.assertRaises(ValueError):
                    self.plan()
                save(path,original)

    def test_observation_grid_cannot_be_relabelled(self):
        file = self.dest/'observation.npz'
        votes = arrays(file)
        votes['groups'] = np.fliplr(votes['groups'])
        persist(file,**votes)
        path = self.dest/'record.json'
        save(path,dict(load(path),data=sha(file)))
        with self.assertRaises(ValueError):
            self.plan()

    def test_nonempty_grade_receipt_must_match_both_slope_components(self):
        shape = (60, 60)
        grid = dict(aux=np.zeros((*shape, 7)), vote=np.zeros((*shape, 7)))
        grid['vote'][20:40, 20:40, 0] = 1
        y, x = np.indices(shape)
        z = .01*x + .02*y
        z[20:40, 20:40] += 5.
        plane = dict(z=z, grade=z.copy(), good=np.ones(shape, bool))
        corrected, changes = review.lower_under_roofs(grid, plane)
        self.assertEqual([v['cells'] for v in changes], [400])
        for folder in (self.base, self.source):
            persist(folder/'grid.npz', **grid)
        persist(self.source/'plane.npz', **plane)
        persist(self.base/'plane.npz', **corrected)
        digest = sha(self.base/'plane.npz')
        path = self.base/'domain.json'
        save(path,dict(plane=digest, roof_guard=changes))
        review.check_assembly(self.root)
        for axis in range(2):
            changes[0]['slope'][axis] += 1.e-5
            save(path,dict(plane=digest, roof_guard=changes))
            with self.assertRaises(ValueError):
                review.check_assembly(self.root)
            changes[0]['slope'][axis] -= 1.e-5

    def test_full_projection_requires_the_grid_and_camera_files(self):
        with patch.object(consensus, 'bind', return_value={'inputs':'checked'}):
            folder = self.root/'mvs/sparse'
            file = folder/'cameras.bin'
            baseline = consensus.projection_binding(self.root)
            self.assertEqual(baseline['map/grid.npz'], sha(self.source/'grid.npz'))
            self.assertEqual(baseline['mvs/sparse/cameras.bin'], sha(file))
            file.write_bytes(b'other camera')
            self.assertNotEqual(baseline, consensus.projection_binding(self.root))
            file.unlink()
            with self.assertRaises(ValueError):
                consensus.projection_binding(self.root)
            file.write_bytes(b'camera')
            (self.source/'grid.npz').unlink()
            with self.assertRaises(ValueError):
                consensus.projection_binding(self.root)

    def test_unreviewed_map_cannot_be_a_parent(self):
        from test_water_regions import initial, plane
        p = plane(np.full((6,14), 2.))
        p['v'][:,6:] = 0
        p['v'][:,6] = [12,0,12,12,10,2,10,10]
        p['v'][:,:6,7] = 0
        water, record = initial(p)
        self.assertEqual(record['cells'], 36)
        with self.assertRaises(ValueError):
            review.check_screen(water, record, p)

    def test_reader_requires_paired_water_receipts(self):
        import coarse_reader
        from coreio import sha
        diagnostic = self.root/'diagnostics/water_checked.json'
        surface = self.root/'surface.json'
        changes = self.base/'water_evidence.npz'
        table = self.base/'water.json'
        self.assertIsNone(coarse_reader.water_receipts(self.root,'model'))
        for file in (diagnostic,surface,changes):
            save(file,{})
            with self.assertRaises(ValueError):
                coarse_reader.water_receipts(self.root,'model')
            file.unlink()
        report = dict(code=sha(X/'water_review.py'))
        save(table,dict(load(table),review=report))
        with self.assertRaises(ValueError):
            coarse_reader.water_receipts(self.root,'model')
        save(surface,report)
        persist(changes,wet=self.parts[1]['w'])
        save(diagnostic,dict(sha='model',source=sha(surface),checker=sha(X/'check_water_review.py'),
                             artifacts=review.artifacts(self.base)))
        self.assertEqual(coarse_reader.water_receipts(self.root,'model')[0],report)
        changes.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            coarse_reader.water_receipts(self.root,'model')
        surface.unlink()
        with self.assertRaises(ValueError):
            coarse_reader.water_receipts(self.root,'model')

    def test_guard_handoff_records_both_algorithms(self):
        from water_guard import copy_inputs
        from coreio import fingerprint
        persist(self.source/'semantic_votes.npz',scores=self.parts[3]['vote'])
        save(self.source/'domain.json',{})
        save(self.source/'evidence.json',{})
        save(self.root/'source.json',dict(files=[],digest=fingerprint([])))
        save(self.base/'qa.json',{})
        (self.base/'Scene.blend').write_bytes(b'synthetic')
        child = self.work/'variant'
        child.mkdir()
        copy_inputs(self.root,child)
        path = child/'variant.json'
        data = load(path)
        for name in ('shores','regions'):
            self.assertEqual(data[name],sha(X/'scene_pipeline'/('water_'+name+'.py')))
            save(path,dict(data,**{name:'expired'}))
            with self.assertRaises(ValueError):
                copy_inputs(self.root,child)
        save(path,data)
        copy_inputs(self.root,child)
