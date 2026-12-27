"""No external requests, model assets or scored images. Synthetic geometry and temporary manifests."""
from pathlib import Path
import tempfile,unittest,json,copy
from unittest.mock import patch
import numpy as np
import registry4 as reg,assess4 as assess,ownership4 as own,project4 as proj,offline4 as cache,physical4 as ph
from survey import require_manifest
from reveal4 import cut_planes,apply_reveals
from tankcheck4 import inspect as tank
from machinery4 import choose_type
from decide4 import working

class Scope(unittest.TestCase):
    def test_paths(self):
        for k in ['../../x/B001','s/B001.csv','/B000','roof/../B001','s/b003']:
            with self.assertRaises(ValueError):reg.check_key(k)
        self.assertEqual(reg.check_key('village_farm/B082'),['village_farm','B082'])
        with self.assertRaises(ValueError):working('../try')
    def test_role_refused_before_io(self):
        scene=dict(binding=dict(modeling_only=True,frames=1),lock='x')
        for row in [dict(name='imaginary.png',role='unregistered'),dict(name='../../outside',role='modeling')]:
            with self.assertRaisesRegex(ValueError,'non-modeling'):require_manifest('s',dict(id='s',frames=[row],lock_sha256='x'),{},scene)
    def test_camera_roles(self):
        c=type('Cam',(),{'index':{'synthetic':1}})()
        with patch.object(assess.views,'get_role',return_value='primary'):
            with self.assertRaisesRegex(ValueError,'wrong review role'):assess.camera_read(c,dict(i=1,name='synthetic',role='review'))
    def test_primary_isolated(self):
        with tempfile.TemporaryDirectory()as root:
            q=Path(root)/'s/B001';q.mkdir(parents=True)
            for name,v in [('input_lock',{'files':{}}),('source',dict(receipts={'x':'t'}))]:(q/(name+'.json')).write_text(json.dumps(v))
            row=dict(file='x.npz',source='t',name='x',sha='wrong')
            reg.commit(q/'primary.json',dict(key='s/B001',source=reg.digest(q/'input_lock.json'),rows=[row]))
            with patch.object(reg,'DATA',Path(root)),patch.object(reg.views,'get_role',return_value='review'):
                with self.assertRaisesRegex(ValueError,'forbidden'):list(reg.primary(q))
            (q/'primary').mkdir();(q/'primary/x.npz').write_bytes(b'example')
            with patch.object(reg,'DATA',Path(root)),patch.object(reg.views,'get_role',return_value='primary'):
                with self.assertRaisesRegex(ValueError,'crop drift'):list(reg.primary(q))
    def test_no_approximate_cache_match(self):
        with tempfile.TemporaryDirectory()as root:
            root=Path(root);im=root/'chip.png';im.write_bytes(b'abc')
            spec=cache.request(root,[im],'proposal',dict(type='object'))
            key=cache.signature(spec);obj=dict(key=key,result={'item':'window'},model=spec['model'],attempt=1)
            (root/(key+'.json')).write_text(json.dumps(obj))
            rep=root/(key+'.0.response');rep.write_text(json.dumps(obj['result']))
            self.assertEqual(cache.match(root,spec)[0]['result'],obj['result'])
            for k in spec:
                with self.assertRaisesRegex(ValueError,'Cache miss'):cache.match(root,dict(spec,**{k:'changed'}))
            im.write_bytes(b'xyz')
            with self.assertRaisesRegex(ValueError,'Cache miss'):cache.match(root,cache.request(root,[im],'proposal',dict(type='object')))
            rep.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Unverified'):cache.match(root,spec)

class Physical(unittest.TestCase):
    def setUp(self):
        self.floor=ph.Surface(dict(v=np.array([[0,0,2.],[5,0,2.],[0,5,2.],[0,0,3.],[2,0,3.],[0,2,3.]]),f=np.array([[0,1,2],[3,4,5]])))
        self.wall=dict(v=np.array([[0.,0,0],[8.,0,0],[8.,0,4],[0.,0,4]]),f=np.array([[0,1,2],[0,2,3]]),mat=np.array([6,6]),wall_count=2)
        self.win=dict(kind='window',candidate='w',evidence=dict(anchors=[[3.,0,1],[5.,0,1]],plane_normal=[0.,-1.,0.],inplane_fraction=1.,visible=.85,plane_mad_m=.0001,height=1.5,quality='edge_fit'))
    def test_top_surface(self):
        self.assertEqual(self.floor([.3,.4,7]),3.)
        self.assertEqual(self.floor([2.,1.,0]),2.)
        with self.assertRaises(ValueError):self.floor([8,8,1])
    def test_contacts(self):
        c=dict(contacts=[[[.23,.31,3.],[.23,.31,4.]]])
        self.assertLess(ph.audit_contacts(c,self.floor),1.e-7)
        for v in (2.96,3.09):
            c['contacts'][0][0][2]=v
            with self.assertRaises(ValueError):ph.audit_contacts(c,self.floor)
        with self.assertRaises(ValueError):ph.audit_contacts(dict(contacts=[[[.1,.2,3.],[.1,.2,2.89]]]),self.floor)
    def test_trim_reversible(self):
        original=copy.deepcopy(self.wall)
        mesh,cuts,dropped=cut_planes(self.wall,[self.win])
        self.assertEqual(len(cuts),1);self.assertEqual(dropped,[])
        self.assertAlmostEqual(cuts[0]['area'],1.997*1.497,5)
        self.assertAlmostEqual(cuts[0]['before'],cuts[0]['after']+cuts[0]['area'],6)
        for key in original:np.testing.assert_array_equal(self.wall[key],original[key])
        self.assertEqual(apply_reveals(self.wall,[])[1],[])
    def test_no_unsupported_cut(self):
        for field,val in [('quality','pattern_completion'),('visible',.55),('plane_mad_m',.005),('inplane_fraction',.8)]:
            item=copy.deepcopy(self.win);item['evidence'][field]=val
            self.assertEqual(cut_planes(self.wall,[item])[1],[])
            item['evidence']['recess']='trimmed exterior skin'
            with self.assertRaises(ValueError):apply_reveals(self.wall,[item])
    def test_no_two_holes_for_one_location(self):
        second=dict(self.win,candidate='overlap')
        h,x,_=cut_planes(self.wall,[self.win,second])
        self.assertEqual(x[0]['keys'],['w'])
    def test_synthetic_tank(self):
        floor=ph.Surface(dict(v=np.array([[0.,0,1],[9.,0,1],[0,9.,1]]),f=np.array([[0,1,2]])))
        a=ph.Mounted('tank',dict(frame_ids=[1,2]))
        ph.add_vertical(a,np.array([2.,2.,2.]),np.array([1.,0,0]),np.array([0.,1.,0.]),1.,1.,2.38,floor)
        o=ph.to_object(a,'unit_test','artificial',95)
        self.assertEqual(o['evidence']['contents'],'unknown')
        self.assertEqual(len(o['contacts']),4);self.assertEqual(ph.audit_contacts(o,floor),0.)
        self.assertGreater(ph.clearance(o,floor),0)
        proj.validate_object(o)
    def test_tank_rivals(self):
        t=dict(id=1,frame_ids=[101,201,301],sz=[1.,1.],height=1.25,shape_fit=dict(angular_bins=28,radial_mad=.04,outer_support=.05,central_support=.98))
        a=dict(lid=[1],cylinder_side=[2,3],base=[2],fan=[],kind='upright_tank',confidence=95,evidence='synthetic')
        v=dict(kind='tank',feature='upright_cylinder',confidence=90,depth_agreement=[1,2])
        def status(a=a,v=v):return tank('s/B001',t,a,v)['reason']
        self.assertEqual(status(),'consider')
        self.assertEqual(status(dict(a,fan=[2])),'fan_present')
        self.assertEqual(status(dict(a,cylinder_side=[1,1])),'missing_lid_side_or_support')
        self.assertEqual(status(v=dict(v,kind='vent')),'competing_vent')
        self.assertEqual(status(v={}), 'no_second_identification')
    def test_partial_evidence(self):
        m=dict(hints=[],sz=[1.,1.],height=1.,nmedian=2,spread=.12,fill=.8,area=.8)
        v=dict(kind='tank',shape='round',feature='upright_cylinder',confidence=93,frames=[1,2],depth_agreement=[1,2])
        self.assertEqual(choose_type(m,v)[0],'tank')
        with self.assertRaises(ValueError):choose_type(m,dict(v,frames=[1]))
        with self.assertRaises(ValueError):choose_type(m,dict(v,feature='fan'))
    def test_duplicate_barrier(self):
        def item(k,score,z=0):
            ob=dict(priority=score,evidence=dict(frame_ids=[0,1]),primary=dict(pixels=0),active=True)
            return dict(key=k,uid=k+'/f',wall=False,geom=ph.sh.box(0,0,2,2),area=4,z=(z,z+1),ob=ob)
        for order in (1,-1):
            a=item('s/B001',93);b=item('s/B002',101);c=item('s/B003',103,1.5)
            chosen=own.decide([a,b,c][::order])
            self.assertEqual(chosen['removed'],{a['uid']:b['uid']})
            self.assertFalse(a['ob']['active']);self.assertTrue(c['ob']['active'])
        self.assertEqual(own.decide([])['tested'],0)

class Scores(unittest.TestCase):
    def test_missing_predictions_capped(self):
        np.testing.assert_allclose(proj.err(np.array([np.inf,np.nan,1.1,8.]),np.ones(4)),[2.,2.,.1,2.])
    def test_no_zero_imputation(self):
        s=proj.Sums(3,2);s.add(np.int32([0,0,1]),[np.array([.30,.31,.6]),np.array([.21,.05,1.5])])
        self.assertEqual(s.measures(2),{'pixels':0,'views':0})
        self.assertEqual(s.row(0)['before30'],.5);self.assertEqual(s.row(0)['after30'],1.)
        self.assertAlmostEqual(s.measures(0)['mae2'][0],.305)
    def test_common_rays(self):
        z=np.array([1.,1.,1.,1.,0.,np.nan,1.]);pre=np.ones(7);d=pre.copy();d[3:6]=2
        masks=assess.mask_evaluate(z,[pre,pre,d,d],np.int32([0,0,-1,-1,0,0,-1]),np.int32([-1,0,1,-1,0,-1,-1]),np.array([True,False]))
        self.assertEqual([int(a.sum())for a in masks],[4,3,2,1,5,1,1,1])
        np.testing.assert_array_equal(masks[6]|masks[7],masks[2])
    def test_depth_guards(self):
        r=dict(pixels=345,views=3,preMAE2=.25,postMAE2=.67,before30=.8,after30=.45)
        self.assertTrue(proj.demote(r));self.assertFalse(proj.demote(dict(r,views=1)))
        self.assertTrue(proj.equipment_risk(dict(kind='hvac'),dict(pixels=0)))
        self.assertTrue(proj.equipment_risk(dict(kind='vent'),r))

if __name__=='__main__':unittest.main()
