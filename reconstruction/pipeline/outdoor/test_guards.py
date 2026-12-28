import unittest
import numpy as np
from continuity import flood,grow_valid
from water_guard import screen
from inspect_holdout import target_compare,filter_tri
from view import *
from scipy import ndimage as nd
from panels import subdivide
from roof_tools import Body,solid
from bake import layout
import shapely as sh

class Slope(unittest.TestCase):
    def test_step_stops_reach(self):
        y,x=np.mgrid[0:25,0:42];surf=x*.18;surf[:,22:]+=.9
        b=flood(surf,x==0,np.ones_like(x,bool))
        self.assertTrue(b[:,:22].all());self.assertFalse(b[:,22:].any())
    def test_no_gap_jump(self):
        y,x=np.mgrid[0:25,0:42];surf=x*.13;start=x==0
        b=flood(surf,start,x!=18)
        self.assertTrue(b[:,:18].all());self.assertFalse(b[:,18:].any())
    def test_direct_and_vegetated(self):
        y,x=np.mgrid[:25,:42];z=.15*x+.02*y
        p=dict(z=z,good=np.ones_like(x,bool));seed=(x==2)&(y>0)&(y<24)
        vote=np.zeros((*x.shape,7));vote[:,:,2]=.90;v=np.ones_like(x)
        d=dict(vote=vote,aux=vote*0,f=np.stack([z-.04,z,z+.04]),rgb=np.ones((*x.shape,3)),num=v*12,agree=v*6,cnt=v*8,mid=z)
        wet=(x==25);anc=np.where(seed,z,np.nan);veg=np.zeros_like(x,bool)
        a,leaf,info=grow_valid(anc,veg,d,p,wet)
        self.assertTrue(np.isfinite(a[4:20,4:21]).all())
        self.assertTrue(leaf[4:20,4:21].all())
        self.assertFalse(np.isfinite(a[:,25:]).any())
        self.assertTrue(np.array_equal(a[seed],anc[seed]))
        d['num'][:]=1
        a,leaf,info=grow_valid(anc,veg,d,p,wet)
        self.assertTrue(np.array_equal(a,anc,equal_nan=True))
    def test_building_veto(self):
        y,x=np.mgrid[:25,:42];z=.15*x+.02*y
        p=dict(z=z,good=np.ones_like(x,bool));seed=x==0
        v=np.ones_like(x)
        vote=np.zeros((*x.shape,7));vote[:,:,2]=.90;vote[:,:,0]=.72
        d=dict(vote=vote,aux=vote*0,f=np.stack([z-.04,z,z+.04]),rgb=np.ones((*x.shape,3)),num=v*12,agree=v*6,cnt=v*8,mid=z)
        a,leaf,info=grow_valid(np.where(seed,z,np.nan),np.zeros_like(x,bool),d,p,np.zeros_like(x,bool))
        self.assertFalse(np.isfinite(a[:,1:]).any())
class Water(unittest.TestCase):
    def fixture(self):
        y,x=np.mgrid[:9,:25]
        state=np.where(x<8,2,np.where(x<17,4,0));ids=np.where(x<8,1,np.where(x<17,2,0))
        d=dict(w=state,body=ids,level=np.where(ids>0,.4,np.nan),un=np.zeros_like(state,bool))
        info=dict(bodies=[dict(id=j,cells=int((ids==j).sum()),level=.4,
                              source='temporary' if j==2 else 'inferred',sectors=[])
                          for j in [1,2]],rejected=[],cells=int((ids>0).sum()))
        p=dict(good=np.ones_like(state,bool),z=x*.03,v=np.zeros((*x.shape,8)))
        p['v'][:,:,7]=9
        return d,info,p
    def test_single_segmentation_unconfirmed(self):
        d,info,p=self.fixture();p['good'][:,13]=False
        checks,output=screen(d,info,p)
        self.assertTrue(np.all(checks['w'][:,:8]==2))
        self.assertTrue(np.all(checks['w'][:,8:]==0))
        self.assertTrue(np.all(checks['un'][:,13]));self.assertFalse(np.any(checks['un'][:,:12]))
        self.assertEqual(output['disputed_cells'],81)
        self.assertTrue((d['w'][:,8:17]==4).all())
    def test_agreeing_detectors(self):
        d,info,p=self.fixture();p['v'][:,:,6]=3
        dst,rec=screen(d,info,p)
        self.assertTrue(np.array_equal(dst['w'],d['w']))
        self.assertEqual(rec['disputed_cells'],0)
    def test_corresponding_shore(self):
        d,info,p=self.fixture();info['bodies'][1]['sectors']=[.5,.4,.6]
        dst,rec=screen(d,info,p)
        self.assertTrue(np.array_equal(dst['w'],d['w']))
        self.assertEqual(rec['disputed_cells'],0)
class Mesh(unittest.TestCase):
    def test_panel_volume_unchanged(self):
        p=sh.box(0,0,6,4);s=solid([p],0,lambda xy:np.full(len(xy),5.))
        b=Body(s.vertices,s.faces,'plane',dict(ring=sh.to_geojson(p)))
        uv,rect,w,h,scale=layout(b,64,1024)
        b.color_uv=uv;b.atlas=np.full((h,w,3),121,'u1')
        j=next(i for i,r in enumerate(rect) if r['kind']=='wall')
        x,y,X,Y=rect[j]['roi']
        v=subdivide(b,dict(segments=rect),[dict(chart=j,rect=(x+20,y+30,x+58,y+94))])
        self.assertAlmostEqual(b.checks()['volume'],v.checks()['volume'],places=5)
        self.assertEqual(len(v.details['panel_xyz']),1)
        self.assertGreater(len(v.faces),len(b.faces))
    def test_holdout_screen(self):
        K=np.array([[100.,0.,60],[0,100.,60],[0,0,1.]])
        tri=np.array([[[0,0,2],[1,0,2],[0,1,2]],[[0,0,-2],[1,0,-2],[0,1,-2]],[[40,30,2],[41,31,2],[40,31,2]]],float)
        f=np.eye(3),np.zeros(3),np.zeros(3),K,120,120
        self.assertEqual(list(filter_tri(tri,f)),[0])
if __name__=='__main__':unittest.main()
