import unittest, tempfile, types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import shapely as sh
import tile_views as tv,tiled,adaptive as af,runner
def observations():
    m=[];rev=[]
    for i in range(120):
        n='observation_%03d.JPG'%i
        items=rev if tv.split_role(n) else m
        if len(items)>=9:continue
        seen=np.zeros(120,bool)
        seen[np.arange(len(items)*19,len(items)*19+53)%120]=True
        items.append(dict(name=n,orientation=np.array([.1*i,.1,.8]),seen=seen,score=.4))
    return m,rev
class Observers(unittest.TestCase):
    def test_union_exceeds_single(self):
        m,t=observations()
        self.assertTrue(all(z['seen'].mean()<.5 for z in m+t))
        a=tv.choose_sets(m+t)
        self.assertIsNotNone(a);self.assertEqual(a['summary']['model']['repeat'],1.)
        self.assertGreaterEqual(a['summary']['feedback']['frac'],.6)
        self.assertFalse(set(v['name']for v in a['primary'])&set(v['name']for v in a['review']))
    def test_no_independent_feedback(self):
        a,b=observations();self.assertIsNone(tv.choose_sets(a+b[:1]))
    def test_no_repeat_spatial_coverage(self):
        m,t=observations()
        for r in m:r['seen'][:65]=False
        self.assertIsNone(tv.choose_sets(m+t))
    def test_borrowed_names(self):
        m,t=observations()
        with self.assertRaisesRegex(ValueError,'duplicate'):tv.choose_sets(m+m[:2]+t)
    def test_occlusion_depth(self):
        pts=np.array([[2.,2.,5.],[1.,1.,5.],[3.,3.,5.],[-6.,0.,-1.]])
        d=np.full((6,6),5.);d[1,1]=0.;d[2,2]=4.
        valid=tv.ztest(pts,np.array([True]*3+[False]),d)
        np.testing.assert_equal(valid,[False,False,True,False])
    def test_scope_for_texture(self):
        m,t=observations();v=tv.TileEvidence.__new__(tv.TileEvidence)
        with patch.object(tiled.atlas,'texture_cameras',return_value=m+t):
            self.assertEqual(tiled.texture_pool(v),m)
    def test_repeatable_selection(self):
        x=np.arange(2322)
        self.assertEqual(len(np.unique(tv.samples(x))),1200)
        np.testing.assert_equal(tv.samples(x),tv.samples(x))
    def test_sharp_side_out_of_camera(self):
        f=(np.eye(3),np.zeros(3),np.zeros(3),np.array([[10.,0.,12.5],[0.,10.,10.5],[0.,0.,1.]]),25,21)
        points=np.array([[0.,0.,5.],[4.,0.,-1.],[10.,10.,2.],[2.,.5,5.]])
        u,v=tv.project_visible(points,f)
        np.testing.assert_equal(v,[True,False,False,True])
        np.testing.assert_allclose(u[[0,-1],:2],[[12.5,10.5],[16.5,11.5]])
def block(p=sh.box(2.,2.,14.,16.)):
    pts,e=af.rings(p,1.9)
    v,f,t=af.conform(p,pts,e,np.empty((0,2)))
    a=af.triangle_shell(v,np.full(len(v),5.),f,0.)
    return af.Body(a.vertices,a.faces,'facets',dict(ring=sh.to_geojson(p),base=0))
class Surfaces(unittest.TestCase):
    def test_cutout_and_holes(self):
        for p in [sh.box(0,0,22,11).difference(sh.box(8,4,14,7)),sh.box(1,0,20,15).difference(sh.box(6,8,21,19)),sh.Polygon([[1,1],[10,8],[9,16],[5,14],[2,12]])]:
            shell=block(p);details=shell.checks()
            self.assertTrue(details['closed']);self.assertAlmostEqual(details['volume'],p.area*5,places=5)
    def test_synthetic_wave_and_ridge(self):
        y,x=np.mgrid[2.14:16.:.19,2.11:14.:.19]
        z=7.+.68*np.sin(y*1.5)+.06*x
        p=sh.box(2,2,14,16)
        item=dict(polygon=sh.to_geojson(p),bottom=1.,top=7.35)
        pts=np.stack([x,y,z],-1).reshape(-1,3)
        candidate=af.adaptive(pts,item)
        self.assertTrue(candidate.checks()['closed'])
        self.assertLess(candidate.details['fit']['p90'],.18)
        self.assertLess(candidate.details['fit']['p50'],.07)
        self.assertGreater(len(candidate.details['iterations']),1)
        self.assertEqual(sh.from_geojson(candidate.details['ring']).area,p.area)
    def test_sparse_samples(self):
        with self.assertRaises(ValueError):af.adaptive(np.array([[.5,.5,1.8]]),dict(polygon=sh.to_geojson(sh.box(0,0,12,8)),bottom=0.,top=3.))
    def test_closed_boundary(self):
        p=sh.box(2.,2.,14.,16.);model=block(p);dry=np.zeros((40,40),bool)
        self.assertTrue(tiled.inspect_outline(model,p,[sh.box(14.,2.,18.,13.)],dry,True)['passed'])
        self.assertFalse(tiled.inspect_outline(model,p.buffer(-.10),[],dry,True)['passed'])
        self.assertTrue(tiled.inspect_outline(model,p.buffer(-.10),[],dry,False)['passed'])
    def test_neighbour_overlap_and_water(self):
        a=block();old=sh.box(2,2,12,16);water=np.zeros((40,40),bool)
        self.assertFalse(tiled.inspect_outline(a,old,[sh.box(13.,2.,18.,13.)],water,False)['passed'])
        water[5:8,26]=True
        report=tiled.inspect_outline(a,old,[],water,False)
        self.assertFalse(report['passed']);self.assertEqual(report['water_added'],3)
    def test_no_false_outline_from_edit(self):
        a=block();a.vertices[0,0]=17.
        try:details=tiled.inspect_outline(a,sh.box(2,2,14,16),[],np.zeros((40,40),bool),False)
        except ValueError:return
        self.assertFalse(details['passed'])
    def test_cache_round_trip(self):
        with tempfile.TemporaryDirectory()as d:
            m=block();m.export(Path(d))
            v=af.Body.read(Path(d))
            np.testing.assert_equal(m.tri,v.tri)
            self.assertTrue(v.checks()['closed'])
class MainPath(unittest.TestCase):
    def test_hash_scope(self):
        d=runner.revision()
        for name in ['runner.py','run_outdoor.sh','scene_view.py','adaptive.py','tiled.py','structure_pass.py','agent_loop.py','tile_views.py','competition.py','BROAD.md','TILED.md','semantic.py','plateaus.py','spans.py']:
            self.assertIn('outdoor/'+name,d)
    def test_bad_shared_parent(self):
        a=runner.integrated.parser().parse_args(['--id','route7','--images',str(runner.X/'report'),'--batch','v1','--pilot-batch','v1_floor'])
        with self.assertRaises(ValueError):runner.setup(a)
    def test_existing_unrelated_folder(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);(root/'model').write_bytes(b'unrelated')
            with self.assertRaisesRegex(ValueError,'batch is in use'):runner.reserve(root,{})
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);runner.reserve(root,dict(name='a'))
            runner.reserve(root,dict(name='a'))
            with self.assertRaisesRegex(ValueError,'changed'):runner.reserve(root,dict(name='b'))
    def test_reject_candidate(self):
        with tempfile.TemporaryDirectory()as d:
            root=Path(d);runner.save(root/'assembly/inventory.json',[dict(id='B01',status='candidate',cls='building')])
            with self.assertRaisesRegex(ValueError,'absent'):runner.validate_request(types.SimpleNamespace(building='B01'),root)
    def test_local_diagnostics_no_write_through(self):
        with tempfile.TemporaryDirectory()as d:
            g=Path(d)/'prior';b=Path(d)/'new'
            a=g/'diagnostics';a.mkdir(parents=True);b.mkdir()
            (a/'record').write_text('measurement');(a/'decisions.json').write_text('untouched')
            (b/'diagnostics').symlink_to(a)
            runner.independent_diagnostics(b,g)
            runner.independent_diagnostics(b,g)
            (b/'diagnostics/decisions.json').write_text('new')
            self.assertEqual((a/'decisions.json').read_text(),'untouched')
            self.assertEqual((b/'diagnostics/record').read_text(),'measurement')
if __name__=='__main__':unittest.main()
