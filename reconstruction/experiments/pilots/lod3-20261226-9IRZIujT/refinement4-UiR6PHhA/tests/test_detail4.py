"""Independent synthetic regressions for optional detailing and the actual post-freeze diagnostics."""
import unittest, copy, json, tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import console4
from checkextra4 import triangles_hit,geometry
from lowmesh4 import fit
from physical4 import Surface
from paired4 import effect,pad,agrees
from parapet4 import flat_rails,intervals
from perimeter_cameras4 import chart

def slab(slope=.0):
    v=np.array([[-3,-2,4],[3,-2,4],[3,2,4],[-3,2,4]],float)
    v[:,2]+=v[:,1]*slope
    return Surface(dict(v=v,f=np.array([[0,1,2],[2,3,0]],int)))
def gable():
    v=np.array([[-3,-2,3],[3,-2,3],[3,0,4],[-3,0,4],[3,2,3],[-3,2,3]],float)
    return Surface(dict(v=v,f=np.array([[0,1,2],[2,3,0],[3,2,4],[4,5,3]],int)))
def build(g=None,role='hood',**kwargs):
    g=g if g is not None else slab()
    t=dict(U=[1.,0.],center=[0.,0.],segment=dict(a=[-2.3,0.,4.],b=[2.3,0.,4.],length=4.6,slopes=[.5,.5]))
    m=dict(role=role,xy=[0.,0.],center=[0.,0.],altitude=4.48,dims=[.52,.56],dimensions=[.78,1.19],angle=0.,profile={'top':.47},
           individual=[{'fill':.82}],height=.162,diameter=.28,pitch_diameter=.30)
    m.update(kwargs);a=fit(t,m,g)
    return dict(id='unit',kind=a.kind,parts=a.parts,evidence=a.evidence)
class Connections(unittest.TestCase):
    def test_coplanar_disjoint_inside_common_bounds(self):
        a=np.array([[[0,0,0],[1,0,0],[0,1,0]]],float)
        b=1-a;b[:,:,2]=0
        self.assertTrue(triangles_hit(a,b))
        self.assertFalse(triangles_hit(a,b+[.03,.02,0]))
        self.assertFalse(triangles_hit(a,b+[0,0,.001]))
    def test_solid_intersection(self):
        a=np.array([[[0.,0,0],[1,0,0],[0,1,0]]])
        b=np.array([[[.15,.1,.5],[.15,.4,.5],[.15,.4,-.75]]])
        self.assertTrue(triangles_hit(a,b) and triangles_hit(b,a))
        self.assertFalse(triangles_hit(a,b+[.95,0,0]))
    def test_edge_footprint(self):
        g=slab(.1);u=build(g)
        self.assertEqual(geometry(u,g)['parts'],6)
        self.assertLess(geometry(u,g)['seat_gap_m'],1e-5)
        u['parts'][3]['pos'][2]+=1.
        with self.assertRaisesRegex(ValueError,'unconnected'):geometry(u,g)
    def test_visible_upstand(self):
        g=slab();u=build(g,'high_cap')
        self.assertEqual(geometry(u,g)['parts'],5)
        self.assertEqual(u['evidence']['shape_prior'],'folded')
        u=build(g,'high_cap',individual=[{'fill':.6}])
        self.assertEqual(u['evidence']['shape_prior'],'round')
        self.assertEqual(geometry(u,g)['parts'],5)
    def test_wrapped_ridge(self):
        g=gable();u=build(g,'ridge')
        self.assertEqual(geometry(u,g)['parts'],2)
        self.assertLess(geometry(u,g)['seat_gap_m'],.00001)
        with self.assertRaisesRegex(ValueError,'no seat|too fragmented'):build(slab(),'ridge')
    def test_light_on_one_face(self):
        g=slab(.14);a=build(g,'light',angle=12.)
        self.assertEqual(geometry(a,g)['parts'],7)
        with self.assertRaisesRegex(ValueError,'crosses'):build(gable(),'light')
    def test_height_checks(self):
        with self.assertRaisesRegex(ValueError,'conflict'):build(role='high_cap',altitude=5.19)
        with self.assertRaisesRegex(ValueError,'cap proportions'):build(role='high_cap',dims=[.19,.53])
        with self.assertRaisesRegex(ValueError,'no localized'):build(role='high_cap',profile={'top':.13})
    def test_strict_assembly_sources(self):
        g=slab();u=build(g);u['parts'][0]['source']='observed'
        with self.assertRaisesRegex(ValueError,'provenance'):geometry(u,g)
    def test_flat_edges(self):
        g=slab();rails=list(flat_rails(g))
        self.assertEqual(len(rails),4)
        self.assertFalse(list(flat_rails(gable())))
        for t in rails:
            t['crest']=[.1,.37,.4];xyz,offset,step=chart(t)
            np.testing.assert_allclose(xyz[:,:,2],4.37)
            self.assertGreater(xyz.shape[0],51)
            self.assertTrue(min(step)>0)
        self.assertEqual(intervals([True,True,False,True]).tolist(),[[0,2],[3,4]])
class Scope(unittest.TestCase):
    def test_group_comparisons(self):
        self.assertEqual(effect({'pixels':0}),'unscored')
        q=dict(pixels=13,views=1,mae2=[.11,.71,.34,.61,.54])
        self.assertEqual(effect(q),'regressed');self.assertEqual(effect(q,3,4),'improved')
        q['mae2'][4]=q['mae2'][2]+1e-11
        self.assertEqual(effect(q),'same')
    def test_denominator_drift(self):
        r=pad(dict(pixels=10,views=3,mae2=[.1,.2,.4,.9],sum_abs2=[1,2,4,9],within30=[1,1,.2,0],near_counts=[10,10,2,0]))
        self.assertEqual(r['sum_abs2'],[1,2,9,9,9]);agrees(r,r)
        bad=copy.deepcopy(r);bad['near_counts'][2]=1
        with self.assertRaisesRegex(ValueError,'base values'):agrees(r,bad)
        bad=copy.deepcopy(r);bad['pixels']=9
        with self.assertRaisesRegex(ValueError,'base sample'):agrees(r,bad)
    def test_resume_full_identity(self):
        with tempfile.TemporaryDirectory()as td,patch.object(console4,'base',Path(td)),patch.object(console4,'active',return_value=False),patch.object(console4,'keys',return_value=['s/B1']),patch.object(console4.subprocess,'run')as run:
            w=console4.work('retry');w.mkdir(parents=True)
            (w/'requested_buildings.json').write_text('["s/B1"]')
            prev=console4.jobfolder('retry')/'run_1';prev.mkdir(parents=True)
            (prev/'request.json').write_text('{"mode":"full"}')
            self.assertIn('已启动',console4.launch('resume',['retry']))
            task=max(console4.jobfolder('retry').glob('run_*'))
            call=json.loads((task/'request.json').read_text())
            self.assertTrue(call['continue_all'])
            self.assertEqual(call['keys'],['s/B1']);run.assert_called_once()
if __name__=='__main__':unittest.main()
