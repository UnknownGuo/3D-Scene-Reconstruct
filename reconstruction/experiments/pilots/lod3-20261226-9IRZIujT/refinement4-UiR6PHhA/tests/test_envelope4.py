"""Independent synthetic scenes and strict negative cases for the rigid envelope."""
import numpy as np
import json,unittest,copy,tempfile
from pathlib import Path
from unittest.mock import patch
from test_detail4 import slab
from bay_mount4 import admissible,convert,planar,reject_pairs
from brackets4 import rails,check_blocks,between
from bay_pose4 import new_plane
from checkextra4 import geometry
from coping4 import signed_profile,build_piece
from physical4 import Surface,vertices
from compare_env4 import diffs
from seat_counts4 import zero
from evalenv4 import copy5
from checkenv4 import identical
import console4

def stepped(depth=.105,missing=False):
    v=np.array([[-3,-2,0],[0,-2,0],[0,2,0],[-3,2,0],[0,-2,-depth],[3,-2,-depth],[3,2,-depth],[0,2,-depth]],float)
    if missing:v[[4,7],0]+=.06
    f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[1,4,7],[1,7,2]],int)
    return Surface(dict(v=v,f=f[:4] if missing else f))
def bounds():
    return dict(left=-2.,right=2.,upper=1.3,lower=-1.3)
def pattern():
    return dict(positions=[0,1,2,3],primary=[77,42,13,190],dual=3,quality=.73,paired_fraction=.71,
        baseline=.67,across=.55,rise=.46,slope=.035,width=.19),dict(frame_positions=[1,2,3],coverage=.68,top=.47,
        delta=.45,mad=.047,longest=2.02),dict(views=[dict(i=i)for i in [77,42,13,190]])
def to_obj(a):
    return dict(kind=a.kind,id='u',parts=a.parts,evidence=a.evidence)
class MountTests(unittest.TestCase):
    def test_parallel_tracks_over_a_step(self):
        g=stepped();o=to_obj(rails(g,bounds()))
        check=check_blocks(o,g)
        self.assertLess(check['seat_gap_m'],1e-5)
        self.assertEqual(len(o['evidence']['mounts']),6)
        depths=np.array([t['depth']for t in o['evidence']['mounts']])
        np.testing.assert_allclose(depths[:3],.021,atol=1e-5)
        np.testing.assert_allclose(depths[3:],.126,atol=1e-5)
        guides=[p for p in o['parts']if p['name']=='guide']
        self.assertEqual(len(guides),2)
        np.testing.assert_allclose(guides[0]['rotation'],guides[1]['rotation'])
        self.assertAlmostEqual(guides[0]['pos'][2],guides[1]['pos'][2])
    def test_breach_forbids_bridging(self):
        with self.assertRaisesRegex(ValueError,'continuous back'):between(stepped(missing=True),bounds())
        with self.assertRaisesRegex(ValueError,'depth mismatch|unsupported'):rails(stepped(.56),bounds())
    def test_each_bearing_matters(self):
        g=stepped();o=to_obj(rails(g,bounds()))
        o['parts'][3]['pos'][2]+=.0025
        with self.assertRaisesRegex(ValueError,'mount off'):check_blocks(o,g)
        del o['parts'][3]
        with self.assertRaisesRegex(ValueError,'missing bracket'):check_blocks(o,g)
    def test_plane_transform_roundtrip(self):
        a={'axes':np.array([[1.,0,0],[0,0,-1],[0,1,0]]),'origin':np.array([23.,15.,5.1])}
        b=new_plane(a,.08,.04,.04,3.,'trial')
        o=to_obj(rails(stepped(.029),bounds()))
        back=convert(convert(o,b),b,inverse=True)
        for x,y in zip(o['parts'],back['parts']):
            np.testing.assert_allclose(vertices(x),vertices(y),atol=1.e-9)
        b['axes'][0,0]*=-1.
        with self.assertRaisesRegex(ValueError,'invalid plane'):convert(o,b)
    def test_reject_occupied_spaces(self):
        o=to_obj(rails(stepped(),bounds()))
        occupied=reject_pairs(o,[],[])
        with self.assertRaisesRegex(ValueError,'existing part'):reject_pairs(o,[occupied],[])
        with self.assertRaisesRegex(ValueError,'adjacent building'):reject_pairs(o,[],[occupied['foot']])
    def test_evidence_is_multiview(self):
        a=dict(kind='garage',confidence=83);fit=dict(frame_ids=[7,5,9],baseline=.32,minimum=.41,score=1.7,depth_fraction=[.93,.73,.85],positions=[0,1,2])
        self.assertTrue(admissible(a,fit))
        self.assertFalse(admissible(dict(kind='window',confidence=79),fit))
        for bad in (dict(frame_ids=[7,7,7]),dict(baseline=.07),dict(depth_fraction=[.18,.34,.46]),dict(minimum=.12)):
            with self.assertRaises(ValueError):admissible(a,{**fit,**bad})
        with self.assertRaisesRegex(ValueError,'uncertain service'):admissible(dict(kind='shutter',confidence=44),fit)
class EdgeTests(unittest.TestCase):
    def test_cap_and_both_drip_edges(self):
        g=slab(.01);o=to_obj(build_piece(g,dict(width=.22,length=3.3,center=[0.,0.],axis=[1.,0.],top=4.46)))
        self.assertEqual([p['name']for p in o['parts']],['upstand','coping','drip_edge','drip_edge'])
        self.assertLess(geometry(o,g)['seat_gap_m'],.00002)
        with self.assertRaisesRegex(ValueError,'support uneven'):build_piece(g,dict(width=.21,length=3.3,center=[0.,0.],axis=[1.,0.],top=6.5))
    def test_independent_baselines(self):
        r,p,a=pattern()
        self.assertEqual(signed_profile(r,p,a),([77,42,13,190],[42,13,190]))
        for bad in (dict(quality=.13),dict(across=.1),dict(width=.05),dict(primary=[7,7,7,7]),dict(slope=.2)):
            with self.assertRaises(ValueError):signed_profile({**r,**bad},p,a)
        for bad in (dict(coverage=.19),dict(mad=.12),dict(top=.91),dict(frame_positions=[0,1,1]),dict(longest=.57)):
            with self.assertRaises(ValueError):signed_profile(r,{**p,**bad},a)
    def test_explicit_zero_requires_zero_observations(self):
        s=dict(counts={},classes={},rows={},declined={});record=dict(rows={},summary=dict(candidates=0,matched=0))
        self.assertEqual(zero(s,record)['groups'],0)
        self.assertIsNone(zero(dict(counts={'groups':0}),record))
        with self.assertRaisesRegex(ValueError,'nonempty candidates'):zero(s,dict(rows={'a':1},summary={'candidates':1}))
        with self.assertRaisesRegex(ValueError,'non-empty'):zero(dict(s,declined={'support':1}),record)
    def test_metadata_not_geometry(self):
        a=dict(source=dict(sha='before'),vertices=[1,[2,4]])
        self.assertEqual(list(diffs(a,{**a,'source':dict(sha='after')})),['source.sha'])
        self.assertEqual(list(diffs(a,{**a,'vertices':[1,[2,4.01]]})),['vertices[][]'])
        self.assertTrue(identical(np.array([2.,3]),[2,3]))
    def test_numerical_columns(self):
        empty=dict(pixels=0,views=0)
        self.assertEqual(copy5(empty),empty)
        r=dict(pixels=8,views=3,near_counts=[2,3,4,5,7],mae2=[1,.9,.8,.7,.6],sum_abs2=[8,7,6,5,4],within30=[.25,.35,.5,.625,.875])
        self.assertEqual(copy5(r)['near_counts'],[2,3,4,5,7,7])
        self.assertEqual(len(r['near_counts']),5)
    def test_no_fallback_to_online(self):
        with tempfile.TemporaryDirectory()as temp,patch.object(console4,'base',Path(temp)),patch.object(console4,'active',return_value=False),patch.object(console4,'keys',return_value=['s/B1']),patch.object(console4.subprocess,'run')as run:
            w=console4.work('X');w.mkdir(parents=True);(w/'.delivered').touch()
            log=console4.jobfolder('X')/'run_1';log.mkdir(parents=True)
            (log/'request.json').write_text('{"mode":"full"}')
            (w/'delivery/detailed').mkdir(parents=True);(w/'delivery/detailed/verified.json').touch()
            with patch.object(console4,'delivered_keys',return_value=['s/B1']):
                with self.assertRaises(ValueError):console4.launch('resume',['X','s/B2'])
                console4.launch('resume',['X'])
                new=max(log.parent.glob('run_*'))
                r=json.loads((new/'request.json').read_text())
                self.assertEqual(r['mode'],'envelope');run.assert_called_once()
if __name__=='__main__':unittest.main()
