"""Independent border checks and dual-context contact cases. No external data."""
import tempfile,unittest
from unittest.mock import patch
import support,verify_all,dual
from support import *
from cars import proposal
from recheck import collide
def make_surface(folder,west=0,south=0,east=0,north=0):
 # Old cells span x=[-2.5,3.5] y=[11,15]. Extend by whole cells without affecting any old corner.
 x0,y0=-2.5-west/2,11.-south/2
 M,N=8+south+north,12+west+east
 y,x=np.mgrid[:M+1,:N+1]
 u,w=x*.5+x0,y*.5+y0
 z=1.+np.clip(u,-2.5,3.5)*.125-(np.clip(w,11.,15.)-11.)*.0625
 xy=np.dstack([u,w,z]).reshape(-1,3)
 start=(x+y*(N+1))[:-1,:-1].ravel()
 a=start[:,None]+[0,1,N+2,N+1]
 f=a[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
 tags=np.full((M,N),2,dtype='i')
 tags[south:south+8,west:west+12]=0
 top=folder/'out'/'s';top.mkdir(parents=True);(folder/'sample').mkdir()
 np.savez(top/'Terrain.npz',v=xy.astype('f'),f=f.astype('i'))
 h=sha(top/'Terrain.npz')
 dump(top/'ready.json',dict(sha256=h))
 np.savez(folder/'sample/s.npz',bounds=[x0,y0,x0+N*.5,y0+M*.5],corners=xy[a,2].astype('f').reshape(M,N,4),step=.5,
       m=np.zeros((M,N),'i'),e=tags,g=tags,materials=['asphalt'],evidence=['observed','inferred','placeholder'],terrain_sha=h)
 with patch.object(support,'TERRAIN',folder/'out'),patch.object(verify_all,'TERRAIN',folder/'out'):
  return verify_all.Actual('s')
class Border(unittest.TestCase):
 def test_shift_origin_and_shape(self):
  with tempfile.TemporaryDirectory(dir=E)as d:
   a=make_surface(Path(d)/'a')
   b=make_surface(Path(d)/'b',2,2,0,3)
   self.assertNotEqual(a.shape,b.shape)
   self.assertTrue(np.array_equal(b.origin,a.origin-1.))
   points=np.array([[x,y] for x in np.arange(-2.25,3.45,.13)for y in np.arange(11.,15.,.19)])
   np.testing.assert_allclose(a(points),b(points),atol=1e-12,rtol=0)
   for pt in points[::17]:
    self.assertAlmostEqual(a.at_raw([*pt,1.]),b.at_raw([*pt,1.]),places=12)
   self.assertTrue(np.isnan(a([-3.,11.])))
   self.assertEqual(b.query([-3.,11.])['evidence'],'placeholder')
   self.assertEqual(b.query([.1,11.5])['evidence'],'observed')
   v,f=prism(sh.box(-1.45,11.25,2.9,13.645),2.,2.7)
   self.assertTrue(np.array_equal(a.subset(v),b.subset(v)))
   self.assertAlmostEqual(a.local(v[f]),b.local(v[f]),places=12)
   # A registered four-wheel body should retain world coordinates, roll and pitch.
   T=np.eye(4);T[:3,3]=[.4,13.,1.2]
   first=proposal('sedan',T,a,np.zeros(2));after=proposal('sedan',T,b,np.zeros(2))
   self.assertIsNotNone(first);self.assertIsNotNone(after)
   np.testing.assert_allclose(first[0],after[0],atol=1e-11,rtol=0)
   # Trunk placement uses existing metric coordinates rather than raster indices.
   from green_geometry import make_stem
   crown=prism(sh.box(-1,11.2,2.,14.6),3.5,5.)
   eye=np.array([.15,12.2]);scene=Context({})
   s1=make_stem(crown[0][crown[1]],eye,.1,a,scene,[])
   s2=make_stem(crown[0][crown[1]],eye,.1,b,scene,[])
   np.testing.assert_allclose(s1[0],s2[0],atol=1e-11,rtol=0)
 def test_wide_overhang_support(self):
  with tempfile.TemporaryDirectory(dir=E)as d:
   a=make_surface(Path(d)/'a')
   b=make_surface(Path(d)/'b',3,0,2,0)
   v,f=prism(sh.box(-3.,12.,-1.9,13.),3.5,5.)
   self.assertTrue(np.isnan(a(v[:,:2])).any())
   self.assertTrue(np.isfinite(b(v[:,:2])).all())
   self.assertAlmostEqual(a.local(v[f]),b.local(v[f]),places=10)
class TwoContexts(unittest.TestCase):
 def test_normal_subtraction(self):
  class Floor:
   def local(self,t):return t[:,:,2].min()
  mesh=prism(sh.box(-1,-1,1,1),2.2,4.2)
  base={'B1':prism(sh.box(-2,-1.1,-1.1,-.1),0.,3.2)}
  extra={'B1':prism(sh.box(-2,-1.05,-.99,-.1),0.,3.2)}
  hits=dual.conflict(mesh,extra)
  self.assertTrue(hits and not dual.conflict(mesh,base))
  q,report=dual.subtract(mesh,hits,extra,base,Floor())
  self.assertEqual(report['status'],'subtracted')
  self.assertGreater(report['retained_fraction'],.998)
  self.assertAlmostEqual(report['overlap_m3'],.009,places=10)
  self.assertLessEqual(report['added_m3'],1e-8)
  self.assertFalse(dual.conflict(q,extra) or dual.conflict(q,base))
  self.assertGreater(report['min_distance_to_replacements_f32_m'],0.)
 def test_impossible_retains_original(self):
  class Floor:
   def local(self,t):return t[:,:,2].min()
  mesh=prism(sh.box(-.5,-.5,.5,.5),2.2,4.)
  extra={'B2':prism(sh.box(-2,-2,2,2),0,9.)}
  q,report=dual.subtract(mesh,dual.conflict(mesh,extra),extra,{},Floor())
  self.assertEqual(report['status'],'unresolved')
  self.assertIs(q,mesh)
  self.assertTrue(dual.conflict(q,extra))
if __name__=='__main__':unittest.main()
