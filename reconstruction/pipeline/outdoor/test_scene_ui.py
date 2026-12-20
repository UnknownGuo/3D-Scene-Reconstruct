"""Fixture-only tests of the exact per-corner render stream and its origin."""
import unittest,tempfile
from scene_view import *
from gap_results import compare,unit
class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        d=self.d=Path(self.tmp.name)
        (d/'Scene.blend').write_bytes(b'stub')
        save(d/'qa.json',dict(errors=[],sha=sha(d/'Scene.blend')))
        save(d/'Scene.ui.json',{'0':dict(visible=3),'1':dict(visible=1),'2':dict(visible=4)})
        save(d/'inventory.json',[dict(id='house',cls='building',frames=['1','2'],status='review'),dict(id='car',cls='vehicle',frames=[],status='candidate')])
        xyz=np.random.default_rng(8139).uniform(1,150,(6,3,3)).astype('<f4');xyz[1,:2]=xyz[0,1:]
        data=dict(xyz=xyz,index=np.array([0,0,1,1,2,2]),layer=np.array([3,3,7,7,9,9],dtype='u1'),id=['tile','extra','house'],rgb=np.array([[50,100,125],[50,100,125],[80,80,80],[122,90,101],[42,60,60],[100,80,70]],dtype='u1'))
        self.input=data;np.savez(d/'render.npz',**data)
    def tearDown(self):self.tmp.cleanup()
    def test_lossless(self):
        m,b=pack_scene(self.d)
        data=gzip.decompress(base64.b64decode(b))
        self.assertEqual(hashlib.sha256(data).hexdigest(),m['digest'])
        self.assertEqual(len(data),20*m['vertices']+12*m['faces'])
        self.assertEqual(m['vertices'],16)
        self.assertEqual([m['hidden'],m['full'],m['engineer']],[1,3,1])
        order=np.frombuffer(data,dtype='<u4',offset=m['vertices']*20).reshape(-1,3)
        tbl=np.frombuffer(data,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,)),('code','u1'),('id','<u4')],count=m['vertices'])
        np.testing.assert_array_equal(tbl['xyz'][order],self.input['xyz'])
        np.testing.assert_array_equal(tbl['rgb'][order[:,0]],self.input['rgb'])
        np.testing.assert_array_equal(tbl['code'][order[:,0]],[3,3,7,7,25,25])
        np.testing.assert_array_equal(tbl['id'][order[:,0]],self.input['index']+1)
    def test_wrong_asset(self):
        (self.d/'Scene.blend').write_bytes(b'wrong')
        with self.assertRaises(ValueError):pack_scene(self.d)
    def test_candidate_exclusion(self):
        self.input['layer'][-2:]=10
        np.savez(self.d/'render.npz',**self.input)
        with self.assertRaises(ValueError):pack_scene(self.d)
    def test_control_sample(self):
        a={'a':dict(C=[0,0,0],R=np.eye(3)),'b':dict(C=[2,0,0],R=np.eye(3))}
        b={'a':dict(C=[0,0,.25],R=np.eye(3))}
        m=compare(a,b)
        self.assertEqual((m['joint'],m['only_a'],m['center']['p50'],m['angle']['max']),(1,['b'],.25,0.))
    def test_veto(self):
        component=dict(mean_reprojection_px=1.,transform=dict(anchors=12,ok=True,center=dict(p90=.51),angle=dict(p90=1.0)),
            observations=[dict(name='a',resolved=True,supported=True,points=99,spread=.3)])
        with self.assertRaises(ValueError):unit([{'0':component}],['a'])
if __name__=='__main__':unittest.main()
