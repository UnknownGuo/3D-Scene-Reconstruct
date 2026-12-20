from common import *
import unittest,tempfile
from matcher import match
from stage_site import allowed,verify_db
from job_manifest import step,trusted,chain
from vote3d import masks,winner
from t08_fuse import eligible
from t09_backtest import withhold
from t10_objects import axle,vehicle_overlap
from t12_holdout import unique,pose,project
from assessment import strict,reject
from t12_evidence import render
import cv2
class Gate(unittest.TestCase):
 def test_backup_rejected_before_read(self):
  for site in SITES:
   for q in freeze(site)['photos']:
    if q['group']=='modeling':continue
    n=q['rel_path'].replace('/','__')
    for why in ['model','transfer','evaluation','preflight']:
     with self.assertRaises(ValueError):allowed(site,[n],{n:q['sha256']},why)
 def test_bad_transfer(self):
  s=SITES[0];m=model(s);n=next(iter(m))
  with self.assertRaises(ValueError):allowed(s,[n],{n:'incorrect'},'transfer')
  with self.assertRaises(ValueError):allowed(s,[n,n],{},'transfer')
  self.assertEqual(len(allowed(s,[n],{n:m[n]['sha256']},'transfer')),1)
 def test_unsafe_batch(self):
  with self.assertRaises(ValueError):work('reservoir','../../a')
 def test_parse(self):
  vocab=load(P/'configs/scene_vocab_macro7.json')['classes'];a=[dict(c) for c in vocab]
  for c in a:
   for p in c['prompt'].split(' . '):self.assertEqual(match(a[::-1],p)['class_id'],c['class_id'])
  self.assertEqual(match(a,'house apartment')['class_id'],1)
  self.assertIsNone(match(a,''))
  self.assertIsNone(match([], 'road'))
 def test_geometry(self):
  R=cv2.Rodrigues(np.array([.2,-.3,.6]))[0];c=np.array([2.,3.,-4.]);t=-R@c
  np.testing.assert_allclose(camcenter(R,t),c);self.assertGreater(np.linalg.norm(-R@t-c),1)
  self.assertEqual(grid([[-.01,.1],[.5,0]],[0.,0.]).tolist(),[[-1,0],[1,0]])
  f=R,t,c,np.diag([1.,1.,1.]),10,10
  U,z,ok=project(np.array([[1.,2.,2.],[-.1,1,1],[1,2,-1]])@R+c,f)
  self.assertEqual(ok.tolist(),[True,False,False]);np.testing.assert_allclose(U[0],[.5,1])
 def test_projection_and_depth(self):
  tri=np.array([[[0,0,2],[0,10,2],[10,0,2]],[[0,0,1],[0,5,1],[5,0,1]]])
  f=np.eye(3),np.zeros(3),np.zeros(3),np.eye(3),6,6
  rgb,d=render(tri,np.array([[255,0,0],[0,255,0]]),f)
  self.assertEqual(d[1,1],1);self.assertEqual(rgb[1,1].tolist(),[0,255,0])
 def test_points(self):
  self.assertEqual(unique([(1,3),(1,3),(2,4),(2,5),(3,6),(4,6)]),[(1,3)])
  self.assertEqual(pose([],[],None,None)['status'],'insufficient')
 def test_duplicate_mask(self):
  m=dict(cid=1,mask=dict(x=0,y=0,w=1,h=1,data='80'))
  self.assertEqual(masks((2,2),[m]*10).sum(),1)
  m['mask']['x']=2
  with self.assertRaises(ValueError):masks((2,2),[m])
  self.assertEqual(winner(np.array([[1,0],[2,2],[3,2]]))[0].tolist(),[0,0,1])
 def test_water(self):
  self.assertFalse(eligible(3,1,0));self.assertTrue(eligible(4,3,0));self.assertFalse(eligible(5,4,2))
 def test_masked_leak(self):
  h=np.zeros((51,51),bool);h[17:34,17:34]=1
  a=np.indices(h.shape)[0]*.013;b=a.copy();b[h]=-45
  x,_=withhold(a,h&False,h);y,_=withhold(b,h,h)
  np.testing.assert_allclose(x,y,equal_nan=True);self.assertGreater(np.isfinite(x).sum(),0)
 def test_backtest(self):
  for x in [[1,np.nan],[],[np.inf]]:
   with self.assertRaises(ValueError):strict(x)
  self.assertEqual(strict([0.,1.])['n'],2)
 def test_dimensions(self):
  p=np.indices((41,19)).reshape(2,-1).T*.1;R=cv2.Rodrigues(np.array([0.,0.,.5]))[0][:2,:2]
  c,wh,ang=axle(p);d,size,yaw=axle(np.tile(p[::-1]@R.T,(9,1)))
  np.testing.assert_allclose(size,[4.,1.8],atol=.01);np.testing.assert_allclose(c@R.T,d);self.assertAlmostEqual((yaw-ang)%np.pi,.5)
  q=dict(center=[0,0],z=0,dims=[4,2,1],yaw=90,id='v')
  self.assertEqual(len(vehicle_overlap([q,dict(q,id='w')])),1)
 def test_motion(self):
  a=dict(classes=['building','tree'],moved_classes=['building'],fail=[],objects=2,traced=2,placeholder_verified=True,same_batch=True)
  with self.assertRaises(ValueError):reject(a)
  a['moved_classes'].append('tree');reject(a)
  for k,v in [('placeholder_verified',False),('same_batch',False),('traced',1),('fail',['trunk'])]:
   with self.assertRaises(ValueError):reject(dict(a,**{k:v}))
 def test_chain(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);noop=lambda t:None
   with self.assertRaises(ValueError):step(p,'T05','a',noop,noop)
   with self.assertRaises(ValueError):step(p,'T05','a',lambda t:17,noop)
   dep=step(p,'T05','a',lambda t:save(t/'a.json',dict(code=1)),noop)
   self.assertEqual(trusted(p/'T05','a'),dep)
   with self.assertRaises(ValueError):chain(p,'a')
   with self.assertRaises(ValueError):trusted(p/'T05','b')
   (p/'T05/a.json').write_text('broken')
   with self.assertRaises(ValueError):trusted(p/'T05','a')
 def test_v4_failures(self):
  z=[load(work(s)/'v4_failures.json') for s in SITES]
  self.assertEqual(z[2]['longest'],[461.16,'V17']);self.assertGreater(len(z[2]['pairs']),200)
  self.assertEqual(sum(len(q['flipped']) for q in z),10)
  self.assertEqual(sum(q['nonfinite'] for q in z),3)
  self.assertEqual(sum(len(q['moved']) for q in z),88)
  self.assertTrue(all(q['t13_missing'] and q['edited']=='B0' and not any(q['aux_peak']) and q['lost_placeholder'] and q['repeated_masks'] for q in z))
  self.assertEqual(sum(load(work(s)/'geometry.json')['wrong_xy_gt30'] for s in SITES),171)
