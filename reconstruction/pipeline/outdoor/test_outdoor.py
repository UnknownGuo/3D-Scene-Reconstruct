"""No external flights or user data needed. All geometry, pictures and descriptors are synthetic."""
from coreio import *
import tempfile,unittest
import ingest,sfm,dense,view,observation,builders
import shapely as sh
from PIL import Image
import cv2
from cameragroups import grouped
from roof_tools import toolset,Body,solid
from bake import raw_uv,layout,visible_texels
from wall_tools import trim
from evidence_tools import select_views,local
from panels import subdivide,identify
from audit_photo import choose,estimate
from vision_session import parse
from lock_scene import mutable
class Setup(unittest.TestCase):
    def test_key(self):
        for k in ['','..','../bad','/abs','a/b','name.','a' * 64,'a;b']:
            with self.assertRaises(ValueError):path_for(k)
        self.assertEqual(path_for('out_001').name,'first')
    def test_freeze(self):
        with tempfile.TemporaryDirectory() as path:
            p=Path(path);mutable(p)
            save(p/'freeze.json',{})
            with self.assertRaises(ValueError):mutable(p)
    def test_dms(self):
        self.assertAlmostEqual(ingest.dms([120,30,0],'W'),-120.50)
        self.assertAlmostEqual(ingest.dms([45,0,36],b'S'),-45.01)
        self.assertIsNone(ingest.dms([45,0,None],b'N'))
        self.assertIsNone(ingest.num('nan'))
    def test_partition_duplicates_and_groups(self):
        rows=[dict(group=str(i%2),sha256=str(i)) for i in range(106)]
        rows.append(dict(rows[28]))
        ingest.split(rows)
        self.assertEqual(rows[-1]['role'],'duplicate')
        self.assertEqual(sum(r['role']=='check' for r in rows),6)
        self.assertEqual(len({r['camera'] for r in rows if r['role']=='model'}),2)
        self.assertFalse({r['sha256'] for r in rows if r['role']=='check'}&{r['sha256'] for r in rows if r['role']=='model'})
    def test_metric_alt_and_origin(self):
        rows=[dict(role='model',lat=38.+i*.00001,lon=-122.+.00001*(i%3),rel_alt=None,abs_alt=240+i) for i in range(9)]
        rows+=[dict(role='check',lat=-60.,lon=80.,rel_alt=None,abs_alt=-200)]
        origin=ingest.localize(rows)
        self.assertEqual(origin['source'],'GNSS')
        self.assertAlmostEqual(origin['z_offset'],244)
        self.assertAlmostEqual(rows[5]['y']-rows[4]['y'],1.110,places=2)
        self.assertNotIn('x',rows[-1])
    def test_no_madeup_scale(self):
        with self.assertRaises(ValueError):ingest.localize([dict(role='model',lat=None,lon=None) for n in range(20)])
        with self.assertRaises(ValueError):dense.estimate(np.ones((30,3)),np.ones((30,3)))
    def test_connected_pairs(self):
        rows=[dict(name=str(i),x=i*.01,y=np.sin(i),gimbal_pitch=-86.,gimbal_yaw=57.,rel_alt=43.) for i in range(490)]
        edges=sfm.pairs(rows)
        self.assertEqual(len(edges),len(set(edges)))
        self.assertTrue(all(int(a)<int(b) for a,b in edges))
        self.assertTrue(set((str(i),str(i+1)) for i in range(489))<=set(edges))
        self.assertLess(len(edges),490*45)
    def test_actual_mixed_intrinsics(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);photos=root/'mixed';photos.mkdir()
            rng=np.random.default_rng(36);rows=[]
            for j,(w,h) in enumerate([(640,480),(480,320),(640,480),(480,320)]):
                name='F%06d.JPG'%j;pix=rng.integers(0,255,(h,w,3),dtype='u1')
                Image.fromarray(pix).save(photos/name)
                rows.append(dict(camera=j%2,w=w,h=h,name=name))
            results=grouped(root/'test.db',photos,rows)
            self.assertEqual(len(results['group_to_camera']),2)
            self.assertEqual(len(results['frames']),4)
class Projection(unittest.TestCase):
    def test_lookup(self):
        p=np.array([[1.,.5,11.],[2.,1.,20.]])
        K=np.array([[400.,0,270.],[0,405.,215.],[0,0,1.]])
        f=np.eye(3),np.zeros(3),np.zeros(3),K,540,430
        uv=view.camera_xyz(p,f);off=np.array([4.,-6.])
        self.assertTrue(np.allclose(view.camera_xyz(p-np.r_[off,0.],local(f,off)),uv))
        L=K.copy();L[:2]*=2.
        self.assertTrue(np.allclose(view.camera_xyz(p,(*f[:3],L,1080,860))[:,:2],uv[:,:2]*2))
    def test_raw_distortion(self):
        import pycolmap as pc
        cam=pc.Camera(model='SIMPLE_RADIAL',width=4096,height=3072,params=np.array([3234.,2048,1536,-.105]))
        P=np.array([[0.,0.,1],[.3,.2,1.],[-.4,.19,1.]])
        K=cam.calibration_matrix();u=P@K.T
        self.assertTrue(np.allclose(raw_uv(u[:,:2],K,cam),cam.img_from_cam(P)))
    def test_visibility(self):
        uv=np.array([[[0,0,3],[6,0,3],[6,6,3]],[[0,0,2],[6,0,2],[6,6,2]],[[0,0,-1],[6,0,1],[6,6,1]]],float)
        z,i,b=view.raster(uv,6,6)
        self.assertEqual((i==1).sum(),21);self.assertEqual(z[0,0],2)
        self.assertTrue(np.allclose(b[0,0],[0,.5/6]))
        with self.assertRaises(ValueError):view.raster(uv*np.nan,100,100)
    def test_barycentric_perspective(self):
        tri=np.array([[[0,0,1],[4,0,2],[0,4,4]]],float)
        z,i,b=view.raster(tri,4,4)
        self.assertAlmostEqual(1./z[0,0],.75+.125/2+.125/4,places=5)
        self.assertAlmostEqual(b[0,0,0]/z[0,0],.125/2,places=6)
    def test_segmented_quantiles(self):
        k=np.array([1,0,1,5,0,1,1],int);z=np.array([3,1,3,1,5,7,9.],float)
        v=observation.segmented(k,z,6,[.2,.5,.8])
        for j in [0,1,5]:np.testing.assert_allclose(v[:,j],np.percentile(z[k==j],[20,50,80]))
        self.assertTrue(np.isnan(v[:,2:5]).all())
    def test_unique_match(self):
        self.assertEqual(choose([(1,4),(1,4),(1,3),(2,3),(2,3),(3,5),(4,5)]),[(1,4),(2,3)])
    def test_camera_holdout(self):
        rng=np.random.default_rng(73)
        xyz=rng.uniform([-7,-5,14],[7,5,20],(300,3))
        K=np.array([[885.,0,512],[0,885.,384],[0,0,1]])
        k=np.array([-.14,0.,0.,0.,0.]);t=np.array([.2,.8,1.9])
        xy=cv2.projectPoints(xyz,np.zeros(3),t,K,k)[0][:,0]
        xy[4:12]+=50.
        pose=estimate(xyz,xy,K,k,1024,768)
        self.assertEqual(pose['status'],'located')
        self.assertEqual(pose['inliers'],292)
        np.testing.assert_allclose(pose['C'],-t,atol=1.e-3)
    def test_separate_review(self):
        for n in (4,5,10,30,80):
            cams=[dict(name=str(k),score=int(n-k),orientation=np.array([np.sin(k),np.cos(k),.3])) for k in range(n)]
            a,b=select_views(cams)
            self.assertTrue(len(a)>=3 and len(b)>0)
            self.assertFalse({i['name'] for i in a}&{i['name'] for i in b})
class Roof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X1,Y1=np.meshgrid(np.linspace(-5.,5.,76),np.linspace(-3.,3.,56))
        z=7.+.44*np.minimum(5.-abs(X1),3.-abs(Y1))
        poly=sh.box(-5,-3,5,3)
        cls.bodies,cls.errors=toolset(np.c_[X1.ravel(),Y1.ravel(),z.ravel()],dict(polygon=sh.to_geojson(poly),top=7.8,bottom=.5))
    def test_volume(self):
        self.assertIn('hip',self.bodies);self.assertIn('gable',self.bodies)
        for item in self.bodies.values():self.assertTrue(item.checks()['closed'])
        b=self.bodies['hip']
        self.assertLess(b.details['fit']['p90'],.08)
        self.assertLess(b.details['fit']['p50'],self.bodies['plane'].details['fit']['p50'])
    def test_cornice(self):
        base=self.bodies['hip']
        c=trim(base,dict(thickness=.1,setback=[[.17,.24],[.18,.21]]))
        self.assertTrue(c.checks()['closed'])
        self.assertLess(c.mesh().volume,base.mesh().volume)
    def test_uv(self):
        b=self.bodies['hip']
        uv,rect,w,h,scale=layout(b,16,512)
        y,x,i,xyz=visible_texels(b,uv,w,h)
        self.assertGreater(len(x),500)
        self.assertEqual((y*w+x).size,len(np.unique(y*w+x)))
        self.assertLessEqual(max(w,h),512)
    def test_rectangles(self):
        a=np.full((270,280,3),213,dtype='u1');a[76:186,65:127]=42
        opt=identify(a,np.ones(a.shape[:2],bool),65)
        self.assertGreaterEqual(len(opt),1)
        self.assertFalse(identify(a,np.zeros(a.shape[:2],bool),65))
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as t:
            b=self.bodies['hip'];p=Path(t);b.export(p);self.assertAlmostEqual(Body.read(p).mesh().volume,b.mesh().volume)
            with (p/'mesh.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):Body.read(p)
class Guard(unittest.TestCase):
    def test_agent_tools(self):
        allowed=['hip','plane']
        self.assertIsNone(parse('{"tool":"arbitrary"}',allowed))
        self.assertIsNone(parse('bad',allowed))
        self.assertIsNone(parse('{"tool":2}',allowed))
        self.assertEqual(parse('{"tool":"hip","visible":"A red peak."}',allowed)['tool'],'hip')
    def test_nonwet_observation_fixed(self):
        z=np.arange(36,dtype=float).reshape(6,6)
        src=np.ones_like(z,'u1');src[1,2:4]=0;w=np.zeros_like(src);w[1,2]=2
        z[src==0]=np.nan
        a=dict(h=z.copy(),src=src,w=w,ambig=w.astype(bool),cls=np.ones_like(src))
        p=dict(e=np.ones_like(w,bool),good=np.ones_like(w,bool),z=z,v=np.zeros((6,6,8)))
        result=builders.render_only_fill(a,p)
        self.assertEqual(result,1)
        self.assertEqual(a['src'][1,2],0);self.assertEqual(a['src'][1,3],4)
        self.assertTrue(np.allclose(a['h'][np.isfinite(z)],z[np.isfinite(z)]))
if __name__=='__main__':unittest.main(verbosity=2)
