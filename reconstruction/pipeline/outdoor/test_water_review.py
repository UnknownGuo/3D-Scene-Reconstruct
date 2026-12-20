"""Synthetic tests for the last water-only branch. No real image inputs."""
import unittest
import numpy as np
from water_consensus import classify as pixel,footprint
from water_review import link_gate,solid_bed,characterize,grow,update


def sample():
    shape=(12,20)
    wet=np.zeros(shape,'u1')
    wet[2:7,2:7]=2
    high=np.where(wet>0,4.,np.nan).astype('f')
    v=np.zeros((*shape,8),'u2')
    v[1:10,1:19]=[12,0,12,5,10,1,10,6]
    return dict(e=np.ones(shape,bool),v=v),dict(w=wet,level=high,body=(wet>0).astype(int))


def proof(n=(16,0,0,0),m=(8,0,0,0),votes=None):
    return dict(indices=np.array([2]),count=np.array([votes if votes else (16,16,12,11,7,1,0,3,0)]),
                azimuth=np.array([n]),yes=np.array([m]))


class ProjectionTests(unittest.TestCase):
    def test_absent_prior(self):
        p,w=sample();w['w'][:]=0
        self.assertEqual(len(footprint(p,w)[2]),0)
    def test_multiple_levels(self):
        p,w=sample();w['w'][4:9,12:17]=2;w['level'][4:9,12:17]=4.2
        self.assertEqual(len(footprint(p,w)[2]),0)
    def test_two_shores(self):
        p,w=sample();w['w'][4:9,12:17]=4;w['level'][4:9,12:17]=7.
        p['v'][:,10]=0
        self.assertEqual(len(footprint(p,w)[2]),2)
    def test_repeated_disagreement(self):
        p,w=sample();p['v'][:,:,5]=5
        g,z,groups=footprint(p,w)
        self.assertEqual(int((g>0).sum()),25)
    def test_occlusion_and_conflict(self):
        use,v=pixel(np.array([32,32,32+1,32+64],dtype='u1'),np.zeros((4,7)),
                    np.array([12.,0.,18.,18.]),np.full(4,18.))
        self.assertEqual(use.tolist(),[False,True,True,True])
        self.assertEqual((use&v[:,0]).tolist(),[False,True,False,False])
    def test_one_direction(self):
        self.assertFalse(link_gate((2,3),proof(),4.)['clear'].any())
    def test_multiple_directions(self):
        p=proof((4,4,4,4),(3,3,3,3))
        self.assertEqual(link_gate((2,3),p,4.)['clear'].sum(),1)
    def test_single_model(self):
        p=proof((4,4,4,4),(3,3,3,3),(16,16,12,12,0,0,0,1,0))
        self.assertFalse(link_gate((2,3),p,4.)['clear'].any())
    def test_votes_do_not_replace_views(self):
        p=proof((3,2,2,0),(2,2,2,0),(7,7,6,6,6,0,0,2,0))
        self.assertFalse(link_gate((2,3),p,4.)['clear'].any())
    def test_road_stops_reach(self):
        seed=sample()[1]['w']>0
        domain=np.ones_like(seed)
        road=np.zeros_like(seed);road[:,9]=1
        added=grow(seed,domain,domain,road)
        self.assertFalse(added[:,9:].any())
        self.assertTrue(added[:,8].all())
    def test_disconnected_segment(self):
        seed=sample()[1]['w']>0
        known=np.ones_like(seed);known[:,9]=0
        added=grow(seed,np.ones_like(seed),known,np.zeros_like(seed))
        self.assertTrue(added[:,8].all());self.assertFalse(added[:,9:].any())
    def test_wet_surface_cannot_retire(self):
        f=dict(dense=.99,tilt=.12,span=2.,p90=.15,cross_support=.01)
        self.assertTrue(solid_bed(f,False))
        self.assertFalse(solid_bed(f,True))
        self.assertFalse(solid_bed(dict(f,dense=.05),False))
        self.assertFalse(solid_bed(dict(f,cross_support=.6),False))
        self.assertFalse(solid_bed(dict(f,tilt=.01),False))
    def test_sloping_bed(self):
        y,x=np.indices((30,30));z=x*.05+4.
        f=characterize(np.ones_like(z,bool),dict(z=z,good=z>0),dict(num=z*7,agree=z*5),
                       dict(auxiliary=np.zeros_like(z),observations=z*5))
        self.assertAlmostEqual(f['tilt'],.1)
        self.assertTrue(solid_bed(f,False))
    def test_preserved_land_and_water(self):
        p,w=sample();src=(w['w']==0).astype('u1');z=np.full_like(w['level'],4.2)
        h=np.where(src,z,np.nan)
        a=dict(h=h,src=src,level=w['level'],w=w['w'],a=h,ambig=src<0,cls=np.where(src,2,6))
        g=dict(vote=np.zeros((*src.shape,7)))
        mat=dict(direct=src<0,reason=src*1)
        mask=src<0;mask[5,7]=True
        d=dict(add=mask,plane=z*0+4.,retire=src<0,adjust=src<0,prior_anchor=mask)
        sem=dict(scores=g['vote'])
        ret,_,_=update(a,w,mat,dict(z=z,good=z>0),g,sem,d)
        self.assertTrue(np.array_equal(ret['w']==2,w['w']==2))
        self.assertTrue(np.isnan(ret['h'][5,7]))
        self.assertEqual(ret['w'][5,7],4)
        self.assertEqual(ret['h'][5,8],h[5,8])
        mat['direct'][5,7]=True
        with self.assertRaises(ValueError):
            update(a,w,mat,dict(z=z,good=z>0),g,sem,d)

if __name__=='__main__':unittest.main()
