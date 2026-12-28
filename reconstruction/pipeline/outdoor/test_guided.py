import unittest
from types import SimpleNamespace
from guided import *
def pseudo_views():
    h=np.diag([1.,-1.,-1.])
    meta={};regs={}
    for i,yaw in enumerate([179.,-178.,174.,-179.,176.,177.,-175.]):
        n=str(i)
        meta[n]=dict(camera=0,dt='2026:01:08 09:31:%02d'%i,flight_yaw=yaw,name=n,rel_alt=40,
                     gimbal_pitch=-90.,x=2*i,y=i%3,z=40.,gimbal_yaw=yaw)
        M=h@Rotation.from_euler('z',yaw+7.,degrees=True).as_matrix()
        C=xyz(meta[n])+[2,-1,3]
        regs[n]=SimpleNamespace(projection_center=lambda C=C:C,cam_from_world=lambda M=M:SimpleNamespace(rotation=SimpleNamespace(matrix=lambda:M)))
    return meta,regs
class RegistrationTests(unittest.TestCase):
    def test_prior_crosses_north(self):
        f,r=pseudo_views();held=r.pop('0')
        C,M,d=predicted(f['0'],f,r)
        np.testing.assert_allclose(C,held.projection_center(),atol=1.e-8)
        np.testing.assert_allclose(M,held.cam_from_world().rotation.matrix(),atol=1.e-8)
        self.assertNotIn('0',d['neighbours'])
    def test_short_or_oblique(self):
        f,r=pseudo_views()
        for k,v in [('dt',None),('gimbal_pitch',-36),('rel_alt',20)]:
            with self.assertRaises(ValueError):predicted(dict(f['0'],**{k:v}),f,r)
        with self.assertRaises(ValueError):predicted(f['0'],f,dict(list(r.items())[:3]))
    def test_limited_anchor_set(self):
        f,r=pseudo_views()
        transform,check=align_model(r,r,set(r))
        self.assertFalse(check['ok'])
        self.assertIsNone(transform)
    @staticmethod
    def features(pts,descr):
        return (np.ascontiguousarray(pts,dtype='f4'),np.zeros((len(pts),2)),np.array([0.,0.,50.]),descr,np.zeros((len(pts),2)))
    def setUp(self):
        self.fn=compiler()
        self.params=(2.,27.,.8,.7)
        a=np.zeros((4,128),np.uint8)
        for j in range(4):a[j,j]=220
        self.descriptors=a;self.pos=np.array([[-.1,.2,6.21,1.],[.6,.5,.1,.99],[.7,-.3,.01,.9],[.21,-.1,.11,1.1]])
    def test_match_reciprocal(self):
        order=[2,3,0,1]
        a=self.features(self.pos,self.descriptors)
        q=self.pos[order].copy();q[:,2]=.03
        b=self.features(q,self.descriptors[order])
        found=match(a,b,self.fn,self.params)
        self.assertEqual(sorted(map(tuple,found)),list(enumerate(order)))
    def test_reject_nonunique(self):
        pts=self.features(self.pos,np.zeros_like(self.descriptors))
        self.assertEqual(match(pts,pts,self.fn,self.params).shape,(0,2))
        p=self.features(self.pos[:1],self.descriptors[:1])
        self.assertEqual(len(match(p,p,self.fn,self.params)),0)
    def test_out_of_bounds(self):
        a=self.features(self.pos,self.descriptors)
        for i,d in [(0,30),(1,20),(2,1.),(3,1.)]:
            pt=self.pos.copy();pt[:,i]+=d;b=self.features(pt,self.descriptors)
            self.assertEqual(len(match(a,b,self.fn,self.params)),0)
    def test_reject_bad_buffers(self):
        a=self.features(self.pos,self.descriptors)
        b=self.features(self.pos,self.descriptors[:2])
        with self.assertRaises(ValueError):match(a,b,self.fn,self.params)
        for params in [(0.,1.,.8,.7),(.2,2.,np.nan,.2),(2,2,2,2)]:
            with self.assertRaises(ValueError):match(a,a,self.fn,params)
    def test_decline_wide_component(self):
        rows=[dict(role='model',camera=0,name=str(i),x=1.*i,y=0.)for i in range(39)]
        sample=dict(digest=fingerprint(rows),files=rows)
        self.assertFalse(group_jobs(sample,dict(missing=[str(i)for i in range(25)],source=sample['digest'])))
if __name__=='__main__':unittest.main()

class GuidedClockTests(unittest.TestCase):
    def test_guided_iso_neighbours_in_compatible_clock_only(self):
        frames, poses = pseudo_views()
        removed = poses.pop('0')
        frames['0']['dt'] = '2026-01-02T04:00:00Z'
        for i in range(1, 5):
            frames[str(i)]['dt'] = f'2026-01-02T05:01:0{i}.999999+01:00'
        frames['5']['dt'] = '2026-01-02T04:01:05Z'
        frames['6']['dt'] = '2026:01:02 04:00:01'
        center, _, record = predicted(frames['0'], frames, poses)
        np.testing.assert_allclose(center, removed.projection_center(), atol=1.e-8)
        self.assertEqual(record['neighbours'], ['1', '2', '3', '4'])
