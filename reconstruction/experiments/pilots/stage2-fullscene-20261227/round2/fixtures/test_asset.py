import unittest,importlib.util,json
from pathlib import Path
class Asset(unittest.TestCase):
    def test_local_cc0(self):
        self.assertIsNotNone(importlib.util.find_spec('library_fx'),'missing online fallback')
        import library_fx as lib
        row,p=lib.fetch('street_lamp_01',False)
        self.assertEqual(row['license'],'CC0-1.0')
        self.assertIn('street_lamp_01',p.name);self.assertTrue(p.is_file())
        with self.assertRaises(FileNotFoundError):lib.fetch('nonexistent_fixture_fixture',False)
        with self.assertRaises(ValueError):lib.fetch('../bad',False)

    def test_prefetch_catalog(self):
        import library_fx as lib
        self.assertTrue(hasattr(lib,'prefetch'),'no model search')
        r=lib.prefetch(['street_lamp_01','absent_model_20'],False)
        self.assertEqual(r[0]['status'],'cached')
        self.assertEqual(r[1]['status'],'unavailable')
        self.assertIn('reason',r[1])

    def test_metric_assets(self):
        import library_fx as lib, tempfile,numpy as np
        self.assertTrue(hasattr(lib,'normalize'),'missing metric templates')
        with tempfile.TemporaryDirectory(dir='.') as loc:
            for kind in ['lamp','pole','fence','post','gate','bench','picnic_table','barrier']:
                x=lib.normalize(kind,Path(loc))
                self.assertEqual(x['license'],'CC0-1.0');self.assertIn('topology',x)
                self.assertEqual(x['topology']['nonmanifold_edges'],0)
                self.assertEqual(x['topology']['degenerate'],0)
                data=np.load(Path(loc)/(kind+'.npz'))
                v,f=data['v'],data['f'];self.assertTrue(np.isfinite(v).all());self.assertLess(f.max(),len(v))
                self.assertAlmostEqual(v[:,2].min(),0.)
                self.assertLess(np.linalg.norm((v[:,:2].max(0)+v[:,:2].min(0))*.5),.015)
                self.assertLessEqual(len(f),12000)
                self.assertIn(x['material'],['wood','metal','concrete'])
                if kind=='pole':self.assertLess(np.ptp(v[:,0]),2.)
                if kind=='fence':self.assertGreater(np.ptp(v[:,0]),1.8)

    def test_rigid_end_zones_and_lightweight_rt(self):
        import numpy as np
        self.assertIsNotNone(importlib.util.find_spec('mount'),'no template assembly')
        import mount
        for k,h in [('lamp',8.2),('pole',11.)]:
            src=np.load(Path('models')/(k+'.npz'))['v']
            v,f,vr,fr,feet,stats=mount.assemble(dict(kind=k,height=h,xy=np.array([11.,2.]),axis=np.array([1.,0.])),lambda xy:0.*np.asarray(xy)[...,0]+4.)
            self.assertAlmostEqual(v[:,2].max(),h+4.)
            self.assertAlmostEqual(v[:,2].min(),4.)
            np.testing.assert_allclose(feet,[[11.,2.,4.]])
            mask=src[:,2]>src[:,2].max()-.89
            np.testing.assert_allclose(v[mask]-v[mask][0],src[mask]-src[mask][0],atol=1e-8)
            self.assertLess(len(fr),len(f))
            self.assertAlmostEqual(vr[:,2].min(),4.)
            self.assertEqual(stats['fit'],'shaft_only')

    def test_array_no_flattened_posts(self):
        import numpy as np,mount
        self.assertTrue(hasattr(mount,'array'),'missing array')
        s=dict(kind='fence',xy=np.array([11.,10.]),axis=np.array([0.,1.]),length=12.2,height=1.55)
        ground=lambda p:1+np.asarray(p)[...,1]*.03
        v,f,vr,fr,feet,stats=mount.assemble(s,ground)
        self.assertEqual(len(feet),stats['bays']+1)
        self.assertGreater(stats['bays'],5)
        self.assertAlmostEqual(np.ptp(feet[:,1]),12.2)
        np.testing.assert_allclose(ground(feet[:,:2]),feet[:,2])
        self.assertLess(len(fr),len(f))
        self.assertEqual(stats['fit'],'array')
        self.assertLessEqual(max(abs(np.asarray(stats['length_scales'])-1)),.21)
        self.assertLess(len(np.unique(np.round(np.diff(feet[:,1]),3))),4)
        import trimesh as tm
        self.assertTrue(tm.Trimesh(vr,fr,process=False).is_volume)
        with self.assertRaises(ValueError):mount.assemble(s,lambda p:(np.asarray(p)[...,1]>9.).astype(float)*2.)

    def test_size_and_feet(self):
        import numpy as np,mount
        self.assertTrue(hasattr(mount,'rigid'),'no whole-size fit')
        for k,L,h in [('bench',1.48,.55),('bench',1.3,.93),('gate',2.82,2.7),('picnic_table',2.8,.7)]:
            row=dict(kind=k,xy=np.array([1.,2.]),axis=np.array([1.,0.]),length=L,height=h)
            v,f,vr,fr,feet,stats=mount.assemble(row,lambda p:np.asarray(p)[...,1]*0.-5.)
            self.assertLess(abs(np.ptp(v[:,0])-L)/L,.22)
            self.assertLess(abs(np.ptp(v[:,2])-h)/h,.36)
            self.assertAlmostEqual(v[:,2].min(),-5.)
            self.assertGreaterEqual(len(feet),2)
            self.assertEqual(stats['fit'],'uniform')
            self.assertLess(len(fr),len(f))
            with self.assertRaises(ValueError):mount.assemble(dict(row,length=L*3),lambda p:np.asarray(p)[...,1]*0.)

    def test_modular_low_seat(self):
        import library_fx as lib, tempfile,numpy as np
        self.assertIn('low_bench',lib.SPECS)
        with tempfile.TemporaryDirectory(dir='.') as loc:
            row=lib.normalize('low_bench',Path(loc))
            self.assertEqual(row['id'],'modular_street_seating')
            self.assertAlmostEqual(row['dimensions'][2],.45,delta=.012)
            self.assertEqual(row['topology']['nonmanifold_edges'],0)
            self.assertGreaterEqual(row['topology']['triangles'],100)

    def test_long_run_keeps_end_rails_connected(self):
        import mount,numpy as np
        row=dict(kind='fence',xy=np.array([0.,0.]),axis=np.array([1.,0.]),length=13.98,height=1.56)
        v,f,u,g,feet,meta=mount.assemble(row,lambda xy:np.asarray(xy)[...,0]*0.)
        self.assertLess(max(abs(np.asarray(meta['length_scales'])-1)),.21)
        self.assertLess(abs(v[:,2].max()/row['height']-1),.05)
        self.assertAlmostEqual(np.ptp(feet[:,0]),row['length'])

    def test_keyword_search_offline_uses_locked_sources(self):
        import library_fx as lib
        self.assertTrue(hasattr(lib,'shortlist'),'missing category inventory')
        result=lib.shortlist(False)
        for label,key in [('lamp','street_lamp_01'),('pole','modular_electricity_poles'),('gate','large_iron_gate'),('bench','painted_wooden_bench'),('fence','modular_chainlink_fence'),('picnic_table','wooden_picnic_table')]:
            self.assertIn(key,[r['id'] for r in result['matches'][label]])
            self.assertTrue(all('source' in r for r in result['matches'][label]))
