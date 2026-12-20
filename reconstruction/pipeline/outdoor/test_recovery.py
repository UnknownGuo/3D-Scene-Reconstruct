"""Controlled file-truncation experiments in an isolated temp directory."""
from recover_mvs import *
import unittest,tempfile
class Interruptions(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.shape=(21,15);self.a=self.root/'depth';self.b=self.root/'normal'
        self.write(self.a,np.full((1,15,21),4.7,dtype='<f4'))
        self.normals=np.zeros((3,15,21),dtype='<f4');self.normals[2]=1.
        self.write(self.b,self.normals)
    def tearDown(self):self.temp.cleanup()
    def write(self,f,content):
        f.write_bytes(('21&15&%d&'%len(content)).encode()+content.tobytes())
    def test_good_pair(self):
        d=pair(self.a,self.b,self.shape)
        self.assertEqual(d['positive'],315);self.assertEqual(d['total'],315)
    def test_zero_bytes(self):
        self.a.write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'zero bytes'):pair(self.a,self.b,self.shape)
    def test_truncated_normal(self):
        self.b.write_bytes(self.b.read_bytes()[:-8])
        with self.assertRaisesRegex(ValueError,'length'):pair(self.a,self.b,self.shape)
    def test_incorrect_size(self):
        with self.assertRaisesRegex(ValueError,'dimensions'):pair(self.a,self.b,self.shape[::-1])
    def test_nan(self):
        self.normals[0,10,7]=np.nan
        self.write(self.b,self.normals)
        with self.assertRaisesRegex(ValueError,'non-finite'):pair(self.a,self.b,self.shape)
    def test_invalid_direction(self):
        self.normals[0,0,0]=.11
        self.write(self.b,self.normals)
        with self.assertRaisesRegex(ValueError,'non-unit normals'):pair(self.a,self.b,self.shape)
    def test_no_depth(self):
        self.write(self.a,np.zeros((1,15,21),dtype='<f4'))
        with self.assertRaisesRegex(ValueError,'no positive'):pair(self.a,self.b,self.shape)
    def test_quarantined_pair(self):
        r=self.root;tag='audit'
        folder=r/'restart'/tag
        n='test.JPG'
        save(r/'dense_plan.json',dict(images=[n]))
        first=dict(input=sha(r/'dense_plan.json'),audit=sha(X/'recover_mvs.py'));save(folder/'start.json',first)
        ep=r/'mvs/stereo'
        a,b=paths(ep,n,'geometric')
        for file in (a,b):file.parent.mkdir(parents=True,exist_ok=True);file.write_bytes(b'')
        snapshot=dict(reason='zero bytes',hashes={str(t.relative_to(ep)):sha(t)for t in (a,b)})
        gate=folder/'geometric.json';save(gate,dict(invalid={n:snapshot}))
        save(folder/'verified.json',dict(start=sha(folder/'start.json'),stages=dict(geometric=sha(gate))))
        a.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed'):quarantine(r,tag)
        self.assertTrue(b.is_file());a.write_bytes(b'')
        quarantine(r,tag)
        for file in (a,b):
            self.assertFalse(file.exists());self.assertTrue((folder/'incomplete'/file.relative_to(ep)).is_file())
if __name__=='__main__':unittest.main()
