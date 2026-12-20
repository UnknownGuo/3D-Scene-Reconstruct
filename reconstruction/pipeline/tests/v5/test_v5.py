"""Development regression tests; no holdout or reserve assets are accessed."""
import unittest
import numpy as np
from terrain import constrained,measure
from fit import predict,window
from core import cellxy,camxy,heights
from vote3d import winner,masks
from seat import corners
from align import eval_height
from cars import clusters
from objects import raster,sh

class Geometry(unittest.TestCase):
 def test_origin_is_southwest(self):
  np.testing.assert_allclose(cellxy(np.eye(2,dtype=bool),np.array([-20,15])),[[-19.75,15.25],[-19.25,15.75]])
 def test_height_percentile_per_cell(self):
  z=heights(np.array([0,0,3,0,3]),.5,np.array([10,4,8,6,14]),(2,2))
  np.testing.assert_allclose(z,[[6,np.nan],[np.nan,8]])
 def test_ray_plane(self):
  cam=(np.diag([1.,-1.,-1.]),np.array([0.,0.,10.]),np.array([0.,0.,10.]),np.diag([2.,2.,1.]),10,10)
  np.testing.assert_allclose(camxy([[1,2]],cam,4),[[3,-6]])
 def test_flat_xy_and_outside(self):
  m=dict(src=np.array([[1,0]]));z=np.array([[0,2,3],[4,6,7.]])
  a,b,ok=eval_height(m,z,np.array([[[.2,.1]],[[.7,.1]],[[-.1,.25]]]))
  np.testing.assert_allclose(a,b);self.assertAlmostEqual(a[0,0],1.6)
  self.assertEqual(ok.tolist(),[True,False,False])
 def test_diagonal_uncertainty(self):
  a,b,_=eval_height(dict(src=np.ones((1,1))),np.array([[0.,0.],[0.,1.]]),np.array([[[.25,.25]]]))
  self.assertEqual(set([a.item(),b.item()]),{0,.5})
 def test_placeholder_does_not_move_observed_corners(self):
  m=dict(src=np.array([[1,4],[4,4]]),h=np.array([[1,9],[9,9.]]))
  np.testing.assert_allclose(corners(m)[:2,:2],1.)
 def test_courtyard(self):
  p=sh.box(0,0,12,12).difference(sh.box(4,4,9,9))
  m=raster(p,(30,30));self.assertTrue(m[5,5]);self.assertFalse(m[12,12])

class Surfaces(unittest.TestCase):
 def test_laplacian_fixed_and_water(self):
  z=np.ones((10,10))*3;z[4,4]=np.nan;e=np.ones_like(z,bool);e[:,7]=False
  h=constrained(z,e,z,np.full_like(z,np.nan))
  self.assertTrue(np.isnan(h[~e]).all());np.testing.assert_allclose(h[e],3.)
 def test_visibility_cap(self):
  z=np.ones((10,10))*3;z[4,4]=np.nan
  h=constrained(z,np.ones_like(z,bool),z,np.ones_like(z))
  self.assertTrue(np.isnan(h[4,4]));self.assertEqual(h[4,5],3)
 def test_unlabelled_stable_and_vehicle(self):
  q=np.zeros((11,11,7));q[5,5,6]=1;z=np.zeros(q.shape[:2]);wet=z.astype(bool);wet[0,:]=True
  d=dict(vote=q,aux=q*0,f=z,num=z,rgb=q[:,:,:3]);p=dict(z=z,grade=z,good=np.ones_like(wet))
  h,_=measure(d,p,wet)
  self.assertEqual(h[2,3],0);self.assertTrue(np.isnan(h[5,5]));self.assertTrue(np.isnan(h[0]).all())
 def test_holdout_masked_before_prediction(self):
  z=np.ones((31,31));w=z<0
  r=window(z,w,15,15,5,'check');self.assertTrue(r['eligible']);self.assertAlmostEqual(r['p90'],0)
  z[13:18,13:18]+=2
  r=window(z,w,15,15,5,'check');self.assertAlmostEqual(r['p90'],2)
 def test_one_sided_support_rejected(self):
  z=np.ones((17,17));z[:,8:]=np.nan
  self.assertTrue(np.isnan(predict(z,z<0,np.array([[8,8]]))).all())
 def test_water_exclusion(self):
  z=np.ones((17,17));w=z<0;w[8,6]=True;z[8,8]=np.nan
  self.assertTrue(np.isnan(predict(z,w,np.array([[8,8]]))).all())

class Evidence(unittest.TestCase):
 def test_one_view_one_vote(self):
  a={'cid':1,'mask':dict(x=0,y=0,w=2,h=2,data='f0')}
  b=dict(a,cid=7,cap5=False)
  np.testing.assert_array_equal(masks((2,2),[a,a,b]),1)
  np.testing.assert_array_equal(masks((2,2),[a,a,b],False),65)
 def test_tie_and_single_abstain(self):
  v=np.array([[1,0],[2,2],[2,1],[0,5]])
  self.assertEqual(winner(v)[0].tolist(),[0,0,1,2])
 def test_adjacent_cars_and_view_deduplication(self):
  b=[dict(x=x,y=5.,yaw=t,frame=n,score=1.) for x in [3.,5.4] for n,t in [('a',0),('b',np.pi-.05)]]
  a=list(clusters(b));self.assertEqual(len(a),2)
  for _,theta,g in a:
   self.assertEqual(len(set(q['frame'] for q in g)),2);self.assertLess(abs(theta),.05)
  self.assertTrue(all(len(v)==len(set(q['frame'] for q in v)) for _,_,v in clusters(b+[b[0]])))
