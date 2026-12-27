"""Executable failure-mode checks for the development release.
Run from its root directory after 'source runtime.sh'. Tests use synthetic data or
temporary directories and never launch a complete reconstruction.
"""
from pathlib import Path
import os,subprocess,tempfile,unittest
from foundation import *
sys.path.insert(0,str(ROOT/'publish'))
from thresholds import violations
from select_view import mix
from terrace import edge,solve,outline
from roofplanes import normalized
from meshcraft import solid
from join_policy import tri,self_count
class Heights(unittest.TestCase):
    def setUp(self):
        self.Q=sh.Polygon([(0,0),(2,0),(12,0),(12,6),(2,6),(0,6)])
        a=np.arange(.125,12,.25);b=np.arange(.125,6,.25)
        xy=np.stack(np.meshgrid(a,b),axis=-1).reshape(-1,2)
        self.data=np.c_[xy,np.where(xy[:,0]<2,4.0,9.5)]
    def test_two_decks_after_yaw_and_shift(self):
        for yaw in (0,.2,1.57,-2.15):
            A=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            b=np.array([5.6,-9.4])
            Q=sh.Polygon(sh.get_coordinates(self.Q)@A+b)
            U=self.data.copy();U[:,:2]=U[:,:2]@A+b
            for i in range(3):
                *_,info=edge(Q,U[fold(U)!=i])
                self.assertAlmostEqual(info['area_m2'],12.)
                self.assertAlmostEqual(info['height'],4.)
                self.assertAlmostEqual(info['upper_height'],9.5)
                self.assertEqual(info['wrong'],0)
    def test_single_height_does_not_create_a_step(self):
        U=self.data.copy();U[:,2]=9.5+.03*U[:,0]
        with self.assertRaisesRegex(ValueError,'no separate height band'):edge(self.Q,U)
    def test_tiny_low_group_is_not_a_terrace(self):
        U=self.data.copy();U[:,2]=9.5;U[:10,2]=4.
        with self.assertRaisesRegex(ValueError,'unstable lower level'):edge(self.Q,U)
    def test_no_distant_anchor(self):
        U=self.data.copy();U=U[(U[:,0]>2.)|(U[:,1]<2.5)]
        with self.assertRaisesRegex(ValueError,'no supported boundary'):edge(self.Q,U)
    def test_numerical_seam_may_not_cut_a_real_overlap(self):
        a=dict(roof=sh.to_geojson(self.Q),wall=sh.to_geojson(self.Q),target='a')
        b=dict(roof=sh.to_geojson(sh.box(11.97,0,14,6)))
        with self.assertRaisesRegex(ValueError,'shared partition ownership'):outline(a,{'a':a,'b':b})
    def test_synthetic_mesh_is_closed_and_uses_the_right_deck(self):
        Q=self.Q;U=self.data
        R=dict(kind='deck',planes=[[0.,0.,9.5]],T=normalized(Q,np.eye(2)),center=[6.,3.],parts=[],optional=[],levels=[])
        with tempfile.TemporaryDirectory(prefix='unit-',dir=ROOT/'checks')as wd:
            cwd=Path.cwd()
            try:
                os.chdir(wd)
                v=np.array([[-1,-1,0],[13,-1,0],[13,7,0],[-1,7,0]],dtype='f')
                np.savez('delivered_ground.npz',tri=v[[[0,1,2],[0,2,3]]],source=np.array([4,4]))
                for i in range(3):
                    a=fold(U)!=i;roof,w,q,n,f=solve({'base':0.},Q,R,U[a])
                    self.assertTrue(q['display']['closed']);self.assertEqual(n['wrong'],0)
                    self.assertLess(n['max_distance'],1.6)
                    self.assertEqual(self_count(np.vstack([tri(roof),tri(w['.wall'])])),0)
                    np.testing.assert_allclose(roofs_at(tri(roof),U[~a]),U[~a,2],rtol=0,atol=.00001)
            finally:os.chdir(cwd)
class Views(unittest.TestCase):
    def setUp(self):
        def scores():return dict(n=10,within30=5,within50=7,within80=9)
        self.q={p:{k:scores()for k in ('actual','frozen','enabled')}for p in ('primary','review')}
    def test_no_loss_eligible(self):self.assertEqual(violations(self.q),[])
    def test_30_improves_but_80_loses(self):
        self.q['review']['enabled'].update(within30=6,within80=8)
        self.assertEqual(violations(self.q),[('review',80,'frozen',-1),('review',80,'actual',-1)])
    def test_lacks_review_pixels(self):
        self.q['review']={}
        self.assertTrue(violations(self.q))
    def test_denominator_drift_is_rejected(self):
        self.q['primary']['enabled']['n']=9
        with self.assertRaisesRegex(ValueError,'denominator drift'):violations(self.q)
    def test_view_switch_does_not_mix_parent_and_replacement(self):
        m={u:dict(cls='building',parent_id=u[0])for u in ['A','B','C','A.alt','B.extra']}
        m['road']=dict(cls='ground',parent_id='A')
        l=[['A','B','C','road']]+[[]]*6+[['A.alt','B','B.extra','C','road']]
        self.assertEqual(mix((m,{},l),{'A'}),sorted(['A.alt','B','C','road']))
        self.assertEqual(mix((m,{},l),{'B'}),sorted(['A','B','B.extra','C','road']))
    def test_nonempty_directory_is_preserved(self):
        with tempfile.TemporaryDirectory(prefix='guard-',dir=ROOT/'checks')as wd:
            s=Path(wd)/'.keep';s.write_text('unchanged')
            r=subprocess.run(['bash',str(ROOT/'replay.sh'),wd],capture_output=True,text=True,timeout=5)
            self.assertEqual(r.returncode,67);self.assertEqual(list(Path(wd).iterdir()),[s])
            self.assertEqual(s.read_text(),'unchanged')
if __name__=='__main__':unittest.main(verbosity=2)
