"""Geometric regressions for contact/separation and physically traceable added fasteners."""
import os,json,copy,tempfile,unittest,fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
from parts import Assembly
from partcheck4 import Hull,inspect,separation,surface,primitive
from fittings4 import supplement,compare
from ridge_probe4 import ridges
import console4 as console
X,Y,Z=np.eye(3)
def object_for(a):
    return dict(id='F0001',active=True,kind=a.kind,parts=a.parts,contacts=[])
def door():
    a=Assembly('door',{})
    a.box('door_leaf','wood',np.zeros(3),X,Z,.9,2.,.025)
    a.box('handle','steel',X*.32-Y*.055,X,Z,.026,.21,.06,True)
    return object_for(a)
def mockfan():
    a=Assembly('hvac',{})
    a.rod('fan_ring','dark',Z*0,Z*.023,.38)
    a.rod('hub','steel',Z*.023,Z*.04,.071)
    for k in range(3):
        x=(X*np.cos(np.pi*k/3)+Y*np.sin(np.pi*k/3))*.38*.94
        a.beam('fan_bar','steel',Z*.046-x,Z*.046+x,.009)
    return object_for(a)
class Mechanism(unittest.TestCase):
    def test_contact_geometry(self):
        a=door()
        first,second=map(Hull,a['parts'])
        self.assertAlmostEqual(separation(first,second),.0125,10)
        self.assertAlmostEqual(separation(second,first),.0125,10)
        self.assertEqual(inspect(a)['seam']['islands'],2)
        x=supplement(a)
        self.assertEqual(x['added'],{'pull_mount':2})
        self.assertEqual(inspect(a)['touch']['islands'],1)
    def test_detached_guard_and_mount(self):
        a=mockfan()
        self.assertEqual(inspect(a)['touch']['islands'],2)
        self.assertEqual(inspect(a)['seam']['islands'],1)
        x=supplement(a)
        self.assertEqual(x['added'],{'guard_spacer':6,'guard_boss':1})
        self.assertEqual(inspect(a)['touch']['islands'],1)
        self.assertTrue(all(p['source']=='inferred'and p['basis']=='prior'for p in a['parts'][5:]))
    def test_ambiguous_handle(self):
        a=door();a['parts'].append(copy.deepcopy(a['parts'][0]))
        with self.assertRaisesRegex(ValueError,'ambiguous'):supplement(a)
    def test_reject_distant_grip(self):
        a=door();a['parts'][1]['pos']-=Y*.22
        with self.assertRaisesRegex(ValueError,'ambiguous'):supplement(a)
    def test_skip_inactive(self):
        a=door();a['active']=False;self.assertIsNone(supplement(a));self.assertEqual(len(a['parts']),2)
    def test_changing_parent_is_detected(self):
        a=door();b=copy.deepcopy(a);x=supplement(b)
        def packed(o):return json.loads(json.dumps(dict(parts=len(o['parts']),objects=[o]),default=lambda x:x.tolist()))
        src,dst=packed(a),packed(b);compare(src,dst)
        dst['objects'][0]['parts'][0]['mat']='dark'
        with self.assertRaisesRegex(ValueError,'changed pre-existing'):compare(src,dst)
    def test_cylinder_topology(self):
        v,f=primitive('cylinder')
        self.assertTrue(surface(v,f)[0])
        self.assertFalse(surface(v,f[:-1])[0])
        self.assertFalse(surface(v,f[:,::-1])[0])
        for p in mockfan()['parts']:self.assertTrue(Hull(p).closed)
    def test_roof_valley_distinction(self):
        v=np.array([[0,0,2.],[4,0,2.],[4,1,1.5],[0,1,1.5],[0,-1,1.5],[4,-1,1.5]])
        f=np.array([[0,1,2],[0,2,3],[0,4,5],[0,5,1]])
        h=dict(wall_count=0,v=v,f=f)
        res=ridges(h);self.assertEqual(len(res),1);self.assertEqual(res[0]['length'],4.)
        v[:2,2]=1.;self.assertEqual(ridges(h),[])
        v[:2,2]=1.5;self.assertEqual(ridges(h),[])
class Console(unittest.TestCase):
    def test_invalid_names(self):
        for k in ['','-job','bad/dir',';internal','job.','汉字','a'*62]:
            with self.assertRaises(ValueError):console.tagname(k)
    def test_tmux_or_direct_lock(self):
        with tempfile.TemporaryDirectory()as d,patch.object(console,'base',Path(d)),patch.object(console,'has_session',return_value=False):
            root=Path(d)/'work'/'job1';root.mkdir(parents=True)
            self.assertFalse(console.active('job1'))
            for name in ('.agent.lock','.finish.lock'):
                with (root/name).open('wb')as f:
                    fcntl.flock(f,fcntl.LOCK_EX)
                    self.assertTrue(console.active('job1'))
                self.assertFalse(console.active('job1'))
    def test_bad_resume_keys(self):
        with patch.object(console,'keys',return_value=['s/B1','s/B2']):
            for vals in [[],['s/B1','s/B1'],['s/B3']]:
                with self.assertRaises(ValueError):console.members(vals)
            self.assertEqual(console.members(['s/B1','s/B2']),['s/B1','s/B2'])
if __name__=='__main__':unittest.main()
