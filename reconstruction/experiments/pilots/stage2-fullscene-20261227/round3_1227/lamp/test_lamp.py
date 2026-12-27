"""Run from round2 using $V. D5 images not required."""
from pathlib import Path as P
import numpy as np, unittest, runpy, json
file = P(__file__).with_name('apply.py')
mod = runpy.run_path(str(file)) if file.exists() else {}
class Lantern(unittest.TestCase):
    def test_true_upper_geometry_not_bar_sign(self):
        self.assertIn('inspect_lamp', mod.keys())
        x = json.loads(P('seat_v5/b_block/patch.json').read_text())['extras'][0]
        v = np.load('seat_v5/b_block/'+x['mesh'])['v'].astype(float)
        m = mod['inspect_lamp'](v, np.array(x['feet_xyz'][0]), x['evidence']['fit']['scale'])
        # Two equal, opposite tips below a *centred* lantern. No signed aim.
        self.assertLess(np.linalg.norm(m['eccentricity']), .005)
        self.assertAlmostEqual(m['span'], .5955, delta=.005)
        self.assertGreater(abs(np.dot(m['bar'],x['evidence']['axis'])),.999)
        self.assertIsNone(m['native_aim'])


    def test_choose_continuous_corridor_not_nearer_asphalt_island(self):
        self.assertIn('corridors', mod.keys())
        y,x=np.mgrid[-25:25:.5,-25:25:.5]+.25
        asphalt=((x>=3)&(x<10)) | ((x>=-5)&(x<0)&(abs(y)<4))
        r=mod['corridors'](asphalt, np.array([-25.,-25.]),np.zeros(2))
        self.assertTrue(r)
        self.assertGreater(r[0]['normal'][0],.98)
        self.assertAlmostEqual(r[0]['width'],7,delta=1)
        self.assertGreater(r[0]['distance'],3.5)
        self.assertLess(r[0]['distance'],9.)


    def test_no_false_normal_from_lot_or_balanced_intersection(self):
        self.assertIn('choose', mod.keys())
        y,x=np.mgrid[-25:25:.5,-25:25:.5]+.25
        for asphalt in [x<100, (abs(x)<9)&(abs(y)<8), ((x>2)&(x<8)) | ((y>2)&(y<8))]:
            r=mod['corridors'](asphalt,np.array([-25.,-25.]),np.zeros(2))
            c,why=mod['choose'](r,np.empty((0,2)))
            self.assertIsNone(c)
            self.assertIn(why,['no_corridor','competing_corridors'])


    def test_parking_row_veto(self):
        y,x=np.mgrid[-25:25:.5,-25:25:.5]+.25
        r=mod['corridors']((x>2)&(x<8), np.array([-25.,-25.]),np.zeros(2))
        cars=np.array([[5.,-8.],[5.,-4.],[5.,0.],[5.,4.]])
        c,why=mod['choose'](r,cars)
        self.assertIsNone(c)
        self.assertEqual(why,'parking_or_occupied')


    def test_real_lantern_projection_keeps_foot_and_upper_shape(self):
        self.assertIn('aim',mod.keys())
        for x in json.loads(P('seat_v5/b_block/patch.json').read_text())['extras']:
            v = np.load('seat_v5/b_block/'+x['mesh'])['v'].astype(float)
            foot=np.array(x['feet_xyz'][0]); scale=x['evidence']['fit']['scale']
            n=np.array([.6,.8]); m=mod['inspect_lamp'](v,foot,scale)
            w,a,shift=mod['aim'](v,foot,scale,m,n)
            np.testing.assert_array_equal(w[:,2],v[:,2])
            np.testing.assert_array_equal(w[v[:,2]<foot[2]+scale],v[v[:,2]<foot[2]+scale])
            high=v[:,2]>v[:,2].max()-1.35*scale
            np.testing.assert_allclose(np.linalg.norm(w[high]-w[high][0],axis=1),np.linalg.norm(v[high]-v[high][0],axis=1),atol=1e-6)
            after=mod['inspect_lamp'](w,foot,scale)
            self.assertGreater(after['eccentricity']@n,.14*scale)
            self.assertGreater(abs(after['bar']@n),.999)
            self.assertLessEqual(abs(a),90.)


    def test_class_vote_not_direction(self):
        self.assertIn('class_evidence',mod.keys())
        count=0
        for p in P('seat_v5').glob('*/patch.json'):
            for x in json.loads(p.read_text())['extras']:
                if x['kind'] not in ('lamp','pole'): continue
                c=mod['class_evidence'](x)
                self.assertEqual(c['winner'],x['kind'])
                self.assertEqual(sum(c['views']),len(set(x['cameras'])))
                self.assertEqual(c['mixed'], bool(min(c['views'])))
                self.assertFalse(c['changed'])
                count+=1
        self.assertEqual(count,251)


    def test_boulevard_needs_longitudinal_evidence(self):
        y,x=np.mgrid[-45:45:.5,-45:45:.5]+.25
        road=(x>=2)&(x<25)
        cc=mod['corridors'](road,np.array([-45.,-45.]),np.zeros(2))
        self.assertTrue(cc)
        self.assertGreater(cc[0]['normal'][0],.98)
        self.assertAlmostEqual(cc[0]['width'],23,delta=1)
        self.assertLess(cc[0]['distance'],8.)
        self.assertFalse(mod['corridors'](road&(abs(y)<13),np.array([-45.,-45.]),np.zeros(2)))

if __name__ == '__main__': unittest.main()
