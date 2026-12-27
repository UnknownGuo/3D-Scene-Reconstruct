import unittest,importlib.util,json
import numpy as np
from pathlib import Path
from observations import geometry,sites
from scipy.spatial.transform import Rotation

class Site(unittest.TestCase):
    def test_ground(self):
        self.assertIsNotNone(importlib.util.find_spec('reconstruct'),'no terrain lookup')
        from reconstruct import Scene
        for key in sites:
            scene=Scene(key)
            self.assertTrue(scene.bound)
            self.assertFalse(scene.valid(np.array([-1.e6, -.1])))
            named=scene.m['objects']
            walls=[k for k in named if k['kind']=='building']
            if walls:
                from rtmodel import readmesh
                v,f=readmesh(scene.rt/walls[0]['mesh'])
                self.assertFalse(scene.valid(v[0,:2]))
            iy,ix=np.argwhere(scene.src<=1)[0]
            xy=scene.origin+.5*np.array([ix+.5,iy+.5])
            self.assertAlmostEqual(float(scene.z[iy,ix]),float(scene.ground(xy)))

    def test_metric_vertical_from_sloped_camera(self):
        import reconstruct as r
        self.assertTrue(hasattr(r,'pole'),'missing metric estimator')
        c={'K':np.array([[1000,0,600],[0,1000,500],[0,0,1.]]),'C':np.array([-35.,-4.,95.]),'R':np.diag([1.,-1.,-1.]),'shape':[1000,1200]}
        G=lambda xy:np.full(xy.shape[:-1],-1.)
        vx=np.column_stack([np.full(150,4.),np.full(150,2.),np.linspace(-1,7,150)])
        p=(vx-c['C'])@c['R'].T@c['K'].T
        uv=p[:,:2]/p[:,2:]
        row=r.pole(c,uv,G)
        np.testing.assert_allclose(row['xy'],[4,2],atol=.15)
        self.assertLess(abs(row['height']-8),.5)
        self.assertIsNone(r.pole(c,np.column_stack([np.full(150,400),np.arange(150)+500]),G))

    def test_low_fixture_depth_metric(self):
        import reconstruct as r
        self.assertTrue(hasattr(r,'low'),'missing MVS low classification')
        c={'K':np.array([[1000,0,600],[0,1000,500],[0,0,1.]]),'C':np.array([0.,-8.,40.]),'R':np.diag([1.,-1.,-1.]),'shape':[1000,1200]}
        G=lambda xy:np.full(xy.shape[:-1],0.)
        for cat,ln,height in [(2,8,1.6),(3,4,2.5),(4,1.35,.8),(5,1.8,.78)]:
            x,z=np.meshgrid(np.linspace(-ln/2,ln/2,170),np.linspace(.03,height,30))
            v=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
            p=(v-c['C'])@c['R'].T@c['K'].T
            uv=p[:,:2]/p[:,2:]
            row=r.low(c,uv,p[:,2],G,cat)
            self.assertIsNotNone(row)
            np.testing.assert_allclose(row['xy'],[0,0],atol=.18)
            self.assertGreater(abs(row['axis'][0]),.97)
            self.assertLess(abs(row['length']/ln-1),.12)
            self.assertLess(abs(row['height']/height-1),.16)
            self.assertIsNone(r.low(c,uv,np.zeros(len(p)),G,cat))

    def test_masks_not_votes(self):
        import reconstruct as r,base64,zlib
        self.assertTrue(hasattr(r,'proposals'),'missing camera & mask join')
        c={'K':np.array([[1000,0,600],[0,1000,500],[0,0,1.]]),'C':np.array([-35.,-4.,95.]),'R':np.diag([1.,-1.,-1.]),'shape':[1000,1200],'name':'test.jpg','role':'modeling','sequence':2}
        mask=np.zeros((1000,1200),'u1')
        import cv2
        cv2.line(mask,(1006,437),(1043,432),1,2)
        yy,xx=np.nonzero(mask);x,y,X,Y=xx.min(),yy.min(),xx.max()+1,yy.max()+1
        m=dict(tid=0,k=0,box=[x,y,X,Y],score=.76,bounds=[x,y,X,Y],pixels=int(mask.sum()),bits=base64.b64encode(zlib.compress(np.packbits(mask[y:Y,x:X]).tobytes())).decode())
        frame=dict(instances=[m,m],sequence=2,shape=c['shape'],name='test.jpg',role='modeling',tiles=[[0,0,1200,1000]],sha256='photo-hash')
        G=lambda xy:np.full(xy.shape[:-1],-1.)
        result,ledger=r.proposals(c,frame,G,None)
        self.assertEqual(len(result),1)
        self.assertEqual(len(ledger),2)
        self.assertEqual(result[0]['name'],'test.jpg')
        with self.assertRaises(ValueError):r.proposals(c,dict(frame,name='mismatch'),G,None)
        with self.assertRaises(ValueError):r.proposals(c,dict(frame,role='sealed'),G,None)

    def test_certified_fusion(self):
        import reconstruct as r
        self.assertTrue(hasattr(r,'fuse'),'no cross-view veto')
        v=lambda i,off,k=0:dict(index=0,k=k,name=str(i)+'.jpg',sequence=i,score=.79,xy=np.array([2+off,6.]),height=7.,view=np.array([np.sin(i*.32),0,np.cos(i*.32)]),width=.2,perp=np.array([0.,1.]),top_shift=0.)
        self.assertFalse(r.fuse([v(0,0),v(0,.05)])[0])
        self.assertFalse(r.fuse([v(0,0),v(1,1.5)])[0])
        self.assertFalse(r.fuse([v(0,0),dict(v(1,.02),height=13.)])[0])
        good,bad=r.fuse([v(0,0),v(1,.02),v(2,-.04),v(3,8)])
        self.assertEqual(len(good),1)
        self.assertEqual(len(good[0]['supports']),3)
        self.assertLess(good[0]['residual_m'],.06)
        self.assertEqual(len(bad),1)
        for k in [2,3,4,5]:
            length=6. if k==2 else 2.
            src=[dict(v(i,i*.06,k),length=length,height=1.5 if k<4 else .7,axis=np.array([1.,0]),depth_points=80,vertical_spread=.8) for i in range(3)]
            good,bad=r.fuse(src)
            self.assertEqual(len(good),1)
            self.assertLessEqual(good[0]['length'],length+.001)
            conflict=[src[0],dict(src[1],axis=np.array([0.,1.]))]
            self.assertFalse(r.fuse(conflict)[0])

    def test_pipeline_real_masks(self):
        import reconstruct as r, tempfile
        self.assertTrue(hasattr(r,'ingest'),'no provider receipt binding')
        with tempfile.TemporaryDirectory(dir='.') as loc:
            src=Path('smoke/part00.jsonl');ref=json.loads(src.with_suffix('.ok').read_text())
            with self.assertRaises(ValueError):r.ingest(src,Path(loc))
            summary=r.ingest(src,Path(loc),allow_probe=True)
            self.assertEqual(sum(a['frames'] for a in summary.values()),2)
            self.assertEqual(sum(a['masks'] for a in summary.values()),sum(len(json.loads(x)['instances']) for x in src.read_bytes().splitlines()))
            self.assertTrue(all((Path(loc)/s/'ledger.json').exists() for s in summary))
