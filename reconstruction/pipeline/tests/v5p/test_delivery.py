import unittest
from basis import *
from transport import CHOICES,LIB
from triangulate import stable_faces
from ridge import fit_ridge,prism
class CheckDelivery(unittest.TestCase):
    def test_template_faces(self):
        for k,asset in CHOICES.items():
            f=LIB/(k+'.npz');self.assertEqual(sha(f),asset['sha256'])
            b=np.load(f);tri,_=stable_faces(b['v'],b['f'])
            self.assertEqual(tri.shape,b['f'].shape)
            v=b['v'][tri]
            self.assertGreater(np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1).min(),1.e-9)
    def test_gable_and_flat(self):
        X,Y=np.mgrid[.25:12:.5,.25:8:.5];pts=np.c_[X.ravel(),Y.ravel()]
        poly=sh.box(0,0,12,8)
        self.assertIsNone(fit_ridge(poly,pts,np.zeros(len(pts))+7,0))
        r=fit_ridge(poly,pts,7.-abs(pts[:,1]-4)*.52,0.)
        self.assertAlmostEqual(r['peak'],7.,delta=.1)
        self.assertTrue(prism(poly,0,r).is_volume)
    def test_locked_inputs(self):
        seen=0
        for s in sites:
            out=target(s);v=load(out/'domain.json');e=np.load(out/'plane.npz')['e']
            self.assertEqual(v,load(baseline(s)/'domain.json'))
            self.assertEqual(v['e_sha'],hashlib.sha256(e.tobytes()).hexdigest())
            self.assertEqual(set(v['views']),set(load(work(s)/'dev_input.json')['dense']))
            seen+=len(v['views'])
        self.assertEqual(seen,360)
    def test_level_integrity(self):
        for s in sites:
            out=target(s);raw=inputs(s)[2];a=np.load(out/'land.npz');delta=np.load(out/'source_delta.npz')
            self.assertFalse(((a['src']>0)&(a['w']>0)).any())
            self.assertTrue(np.array_equal(a['src']>0,np.isfinite(a['h'])))
            keep=(raw['src']>0)&~delta['wet']
            self.assertTrue(np.array_equal(raw['h'][keep],a['h'][keep]))
            self.assertTrue(np.array_equal(raw['a'],a['a'],equal_nan=True))
            self.assertTrue((a['src'][delta['interpolated']|delta['stereo']]==4).all())
            self.assertTrue((a['w'][delta['wet']]==4).all())
            if not any(load(out/'road_results.json')['gates'].values()):self.assertFalse((a['src']==2).any())
            self.assertFalse((a['road_direct']&((a['src']!=1)|(a['cls']!=2))).any())
    def test_water_support(self):
        for s in sites:
            out=target(s);a=np.load(out/'water.npz');b=load(out/'water.json')
            for i,_ in enumerate(b['bodies']):
                use=(a['body']==i+1)&(a['w']>0)
                self.assertTrue((a['body_'+str(i)][use,1]>=2).all())
    def test_three_modes(self):
        for s in sites:
            out=target(s);ui=load(out/'V5.ui.json');inv=load(out/'inventory.json')
            self.assertEqual(ui['2']['visible']-ui['0']['visible'],sum(q['status']=='candidate' for q in inv))
            self.assertEqual([ui[str(k)]['shading'] for k in range(3)],['MATERIAL','MATERIAL','OBJECT'])
            self.assertEqual({v['ortho'] for v in ui.values()},{'ORTHO'})
            self.assertLess(ui['1']['visible'],ui['0']['visible'])
    def test_traceability(self):
        for s in sites:
            out=target(s);inv=load(out/'inventory.json');allowed=set(load(out/'domain.json')['views'])
            self.assertEqual(len(inv),len(set(q['id'] for q in inv)))
            for q in inv:
                refs=set(q['frames'])|set(q.get('mask_frames',[]))
                self.assertLessEqual(refs,allowed)
                if q['status']!='candidate':self.assertGreaterEqual(len(refs),2)
                if q['cls']=='tree':self.assertLessEqual(2*max(q['radii']),12)
                if q['cls']=='vehicle':self.assertNotEqual(q['status'],'main')
    def test_saved_mesh(self):
        for s in sites:
            out=target(s);q=load(out/'qa.json')
            self.assertEqual(q['sha'],sha(out/'V5.blend')); self.assertFalse(q['errors'])
            self.assertEqual(q['missing']+q['over'],0)
            self.assertEqual(q['tree_base_open_or_gt40'],0)
            self.assertEqual(len(q['contact']),q['summary'].get('vehicle_review',0))
            for row in q['contact'].values():self.assertEqual(len(row),4);self.assertLessEqual(max(map(abs,row)),.15)
    def test_reference_views(self):
        frames=0
        for s in sites:
            out=target(s);c=load(out/'compare.json');b=load(out/'audit.json');cfg=load(P/'configs/v5/review.json')[s]
            self.assertEqual(len(b['primary']),len(cfg['primary']))
            if b['extra']['crest']:self.assertEqual(b['extra']['crest']['wet'],0)
            self.assertEqual(b['direct']['n'],b['ground']['n'])
            for row in c['frames']:
                frames+=1;self.assertEqual(row['old'],row['paint']);self.assertLessEqual(row['v5'],row['off'])
        self.assertEqual(frames,23)
