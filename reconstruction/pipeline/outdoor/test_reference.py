import unittest
from reference_audit import *
def sample():
    v=[]
    for j in range(24):
        x=float(j%6);y=float((j//6)*3)
        h=45.+(j%3)
        v.append(dict(role='model',name=str(j),rel_alt=h,abs_alt=h+100+(20 if j>=12 else 0),
                      x=x,y=y,z=h,dt='2025:01:20 08:%02d:%02d'%(0 if j<12 else 3,j)))
    return v
class TestReference(unittest.TestCase):
    def test_unknown_times(self):
        self.assertIsNone(sec('ND'))
        seq=sample()
        for t in seq:t['dt']=None
        self.assertEqual(len(segments(seq)),1)
        self.assertTrue(metadata(seq)['warning'])
    def test_shift(self):
        seq=sample();a=metadata(seq)
        self.assertTrue(a['warning'])
        self.assertAlmostEqual(a['span'],20.)
        self.assertEqual(len(a['blocks']),2)
        for t in seq[12:]:t['role']='check'
        m=metadata(seq)
        self.assertFalse(m['warning'])
        self.assertIsNone(m['span'])
        self.assertEqual(m['blocks'][0]['n'],12)
    def test_missing(self):
        seq=sample()
        for t in seq:t['rel_alt']=None
        self.assertIsNone(metadata(seq)['overall'])
        self.assertFalse(metadata(seq)['warning'])
    def test_synthetic_fit(self):
        seq=sample()
        data=dict(projection=dict(alt='rel_alt'),delta=[dict(frame=t['name'],err_m=[0.,0.,0.],excluded_from_fit=i%4==0) for i,t in enumerate(seq)])
        d=options(seq,data)
        self.assertEqual((d['train'],d['test']),(18,6))
        self.assertLess(d['rel_alt']['held']['xyz']['max'],1.e-6)
        self.assertGreater(d['abs_alt']['held']['xyz']['p50'],1.)
    def test_ledger(self):
        seq=sample();src=dict(files=seq,digest=fingerprint(seq),origin={})
        self.assertTrue(review(src)['warning'])
        seq[0]['name']='other'
        with self.assertRaises(ValueError):review(src)
if __name__=='__main__':unittest.main()
