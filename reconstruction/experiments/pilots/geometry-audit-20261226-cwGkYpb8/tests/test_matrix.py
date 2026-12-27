import unittest,os
from pathlib import Path
from foundation import fold,ROOT,load,sh,np,roofs_at
from assessment import screen_q,protections
from surface_review import evaluate
from block_planes import PlaneTree
from pitch_graph import model
W=Path(os.environ['W'])
class Matrix(unittest.TestCase):
    def test_prior_exception(self):
        one=lambda *rr:dict(screen=dict(reject=list(rr),test_all=[.07,.6]))
        x=[one('lower bins'),one('holdout fit'),one()]
        self.assertTrue(screen_q(x)['proxy_only'])
        self.assertFalse(screen_q(x[:2])['proxy_only'])
        self.assertFalse(screen_q(x[:2]+[one('gain')])['proxy_only'])
        self.assertFalse(screen_q([one()]*3)['proxy_only'])
    def test_protected(self):
        self.assertEqual([protections({'review':{'frozen':dict(n=n,within30=c)}})for n,c in [(10,9),(10,5),(1000,499),(0,0),(100,89)]],['high','middle','low','missing','middle'])
        d=W/'experiments/current_check'
        rows=[load(p)for p in d.glob('*/*/decision.json')]
        self.assertEqual(len(rows),180)
        self.assertEqual(sum(r['review_group']=='high' and bool(r['old_alt'])for r in rows),15)
        self.assertEqual(sum(r['review_group']=='high' and not r['old_alt']for r in rows),23)
        self.assertEqual(sum(bool(r['old_alt']=='adjacent' and r['regular']==False)for r in rows),31)
        self.assertFalse(any(q['eligible01'] for q in rows))
    def test_tall_strip(self):
        f=np.array([[0,1,3],[0,3,2]])
        a=np.array([[0.,0.,0.],[2,0.,0.],[0.,.00003,1.],[2.,.00004,1.4]])
        self.assertTrue(evaluate(a,f)['passed'])
        a[3,1]=.15
        self.assertFalse(evaluate(a,f)['passed'])
    def test_segmented_folds(self):
        root=ROOT/'batch/village_farm/objects/B031'
        P=sh.orient_polygons(sh.from_geojson(load(root/'case.json')['roof']))
        raw=np.load(root/'samples.npz');x=raw['U'];i=fold(x)==0
        field=PlaneTree(P,x[~i],load(root/'fit_fold0.json'))
        roof,base,p=model(P,field,P)
        z=roofs_at(roof[0][roof[1]].astype(float),x[i]);self.assertTrue(evaluate(*roof)['passed'])
        self.assertLess(np.quantile(abs(z-x[i,2]),.9),.15)
        self.assertGreater(len(p['planes']),2)
        self.assertEqual(len(field.cells),len(field.planes))
        # Synthetic held-out changes have no access to the face fitting path.
        b=x.copy();b[i,2]+=120
        other=PlaneTree(P,b[~i],load(root/'fit_fold0.json'))
        np.testing.assert_array_equal(other.planes,field.planes)
        np.testing.assert_array_equal(other.rects,field.rects)
if __name__=='__main__':unittest.main()
