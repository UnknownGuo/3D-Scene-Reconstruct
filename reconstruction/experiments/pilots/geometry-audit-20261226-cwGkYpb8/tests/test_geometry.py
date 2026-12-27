import unittest, os
from pathlib import Path
import numpy as np
from surface_review import evaluate
from foundation import ROOT,load
from assessment import depth_test
from regions import grade_regions
from audit import bundles,part
W=Path(os.environ['W'])
def grid(z,N=30):
    y,x=np.mgrid[-1:1:(N+1)*1j,-2:2:(N+1)*1j]
    v=np.c_[x.ravel(),y.ravel(),z(x,y).ravel()]
    i=np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
    f=np.vstack([np.c_[i,i+1,i+N+2],np.c_[i+N+2,i+N+1,i]])
    return v,f
class Geometry(unittest.TestCase):
    def test_planar(self):
        v,f=grid(lambda x,y:2*x-y)
        self.assertTrue(evaluate(v,f)['passed'])
        self.assertTrue(evaluate(v[f].reshape(-1,3),np.arange(f.size).reshape(f.shape))['passed'])
    def test_barrel(self):
        v,f=grid(lambda x,y:np.sqrt(4.3-x*x),72)
        a=evaluate(v,f)
        self.assertTrue(a['passed'],str(a)[:350])
        self.assertEqual(a['regions'][0]['model'],'circular_barrel')
        self.assertTrue(evaluate(*grid(lambda x,y:-.15*y*y+.22*x))['passed'])
    def test_gable(self):
        v,f=grid(lambda x,y:-abs(x)*.4)
        self.assertTrue(evaluate(v,f,v[f,0].mean(1)>0)['passed'])
        self.assertFalse(evaluate(v,f)['passed'])
    def test_interpolator_mislabeled(self):
        v,f=grid(lambda x,y:.8*np.exp(-20*(x*x+y*y)))
        for name in [10,50,900,10022]:
            self.assertFalse(evaluate(v,f,np.full(len(f),name))['passed'])
        v,f=grid(lambda x,y:.25*np.sin(7*x)*np.sin(6*y),14)
        self.assertFalse(evaluate(v,f,np.arange(len(f)))['passed'])
    def test_bad_geometry(self):
        v,f=grid(lambda x,y:y)
        self.assertFalse(evaluate(v,np.r_[f,f[:2]])['passed'])
        self.assertFalse(evaluate(v,f[::-1,::-1])['passed'])
        self.assertFalse(evaluate(v,np.array([[0,1,1]]))['passed'])
        self.assertFalse(evaluate(v,f,[1])['passed'])
    def test_heldout_miss(self):
        d=ROOT/'batch/plymouth/objects/B014';a=np.load(d/'samples.npz')
        z=a['U'][:,2].copy();z[-1]=np.nan
        g=grade_regions(a['U'],a['fold'],z,W/'meta/regions/plymouth/B014')
        for k in ['all','low']:self.assertIn(k,g['failed'])
        self.assertEqual(g['detail']['low']['all']['miss'],1)
    def test_b014_serialized(self):
        d=ROOT/'batch/plymouth';db=bundles(d);uid='B014.outline.roof'
        q=evaluate(*part(db,uid),db[1][uid+'_segment'])
        self.assertEqual(q['failed_segments'],[10])
        self.assertTrue(all(m['passed'] for m in q['regions'] if m['segment']==50))
        g=np.load(d/'objects/B014/adaptive/oof.npz')
        report=grade_regions(g['U'],g['fold'],g['proposed'],W/'meta/regions/plymouth/B014')
        self.assertTrue(report['detail']['all']['all']['p90']<.2)
        self.assertGreater(report['detail']['low']['all']['p90'],5.)
        self.assertIn('low',report['failed'])
    def test_any_pixel_lost(self):
        q=dict(n=1000000,hits=990000,missing=10000,within30=1000,within50=1200,within80=1400)
        d={k:dict(actual=q,frozen=q,enabled=dict(q)) for k in ['review','primary']}
        for role in d:
            for cm in (30,50,80):
                d[role]['enabled']['within'+str(cm)]-=1
                self.assertFalse(depth_test(d,'enabled',d)['passed'])
                d[role]['enabled']['within'+str(cm)]+=1
        self.assertTrue(depth_test(d,'enabled',d)['passed'])
    def test_b006(self):
        x=load(ROOT/'batch/plymouth/objects/B006/display_check.json')['summary']
        d=depth_test(x,'enabled',x)
        self.assertAlmostEqual(d['delta_pp']['review50_frozen'],-.549,places=3)
        self.assertAlmostEqual(d['delta_pp']['review80_frozen'],-.241,places=3)
        self.assertFalse(d['passed'])
if __name__=='__main__':unittest.main()
