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
        self.dest = self.work/'checks/site/rays'
        self.parts = pools()
        a, water, plane, grid, direct, blocked = self.parts
        grid.update(aux=grid['vote'].astype('u1'))
        records = [dict(id=i, source='temporary', level=(i-1)*.5, cells=36) for i in (1, 2)]
        save(self.source/'water.json',dict(bodies=records,cells=72,rejected=[]))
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
        self.enterContext(patch.object(review,'bind',bind))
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
