"""Separation, matching and metric-grid tests for paired resolutions."""
import unittest
from paired import *
from shapely import box
def obj(x,y,key,cls='vehicle',status='review',size=1.):
    return dict(cls=cls,id=key,status=status,center=[x,y],polygon=sh.to_geojson(box(x-size,y-size,x+size,y+size)))
def land(x):
    z=np.array(x,dtype=float)
    return dict(src=np.where(np.isfinite(z),1,4),h=z,cls=np.where(np.isfinite(z),2,0))
class PairedTests(unittest.TestCase):
    def test_maximum_pair_number(self):
        n=[obj(0,0,'A'),obj(1.8,0,'B')]
        m=[obj(.4,0,'C'),obj(-1.,0,'D')]
        report=associate('vehicle',n,m,[0,0],[0,0])
        self.assertEqual([(i['original'],i['variant']) for i in report['pairs']],[('A','D'),('B','C')])
    def test_footprints(self):
        n=[obj(.1,.2,'A','building')]
        m=[obj(13,16,'B','building'),obj(2.1,3.2,'C','building')]
        out=associate('building',n,m,[2,3],[0,0])
        self.assertAlmostEqual(out['footprint_iou']['p50'],1.)
        self.assertEqual(out['unpaired_variant'],['B'])
    def test_unpaired(self):
        n=[obj(0,0,'one'),obj(1,1,'candidate',status='candidate')]
        m=[obj(0,3.,'two'),obj(9,8,'tree','tree')]
        out=associate('vehicle',n,m,[0,0],[0,0])
        self.assertEqual(out['matched'],0)
        self.assertEqual(out['unpaired_original'],['one'])
        self.assertEqual(out['unpaired_variant'],['two'])
        self.assertIsNone(associate('tree',n,m,[0,0],[0,0])['center'])
    def test_shifted_crop_and_unsigned_grid(self):
        a=land([[1,2,3],[4,5,6],[7,8,9]])
        b=land([[5,6],[8,np.nan]])
        out=common(a,b,[0,0],[.5,.5]);rev=common(b,a,[.5,.5],[0,0])
        for o in (out,rev):
            self.assertEqual(o['shared'],3);self.assertAlmostEqual(o['iou'],1./3)
            self.assertEqual(o['abs_dh']['max'],0.);self.assertEqual(o['agreement'],1.)
        self.assertIsNone(common(a,b,[0,0],[0,100])['abs_dh'])
        with self.assertRaises(ValueError):common(a,b,[0,0],[.1,.5])
    def test_shift_and_unknowns(self):
        a=land([[2.5,3],[6,np.nan]])
        b=land([[5.8,5.6],[2.1,100.]])
        b['cls'][0,0]=0;b['cls'][1,0]=4;b['src'][1,1]=3
        d=common(a,b,[2,0],[2,.5])
        self.assertEqual(d['shared'],1)
        self.assertAlmostEqual(d['abs_dh']['p50'],.2)
        self.assertIsNone(d['agreement'])
        self.assertEqual(common(a,b,[2,0],[2,0])['agreement'],.5)
if __name__=='__main__':unittest.main()
