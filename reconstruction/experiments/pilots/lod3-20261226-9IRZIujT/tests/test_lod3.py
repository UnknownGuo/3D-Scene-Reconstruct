import os,sys,json,tempfile,subprocess,unittest,collections
from pathlib import Path
import numpy as np
from survey import require_manifest
from fit3 import bounds,gridcount
from measure_refined import mesh,demote,alternate,equipment_risk
from parts import Assembly,window,heater
from vision import ask,obj,integer
A=Path(os.environ['A'])
def load(p):return json.loads(p.read_text())
def folderlist():return sorted([*A.glob('runs/*/*'),*A.glob('jobs/transfer/*/*'),*A.glob('jobs/e2e/*/*'),*A.glob('jobs/guard/*')])
class Geometry(unittest.TestCase):
 def test_box(self):
    self.assertEqual(bounds([110,100,250,300],1000,200),(110,20,250,60))
    for box in [[20,4],[250,250,2,5],[-4,6,8,12],[0,10,4,1099]]:
        with self.assertRaises(ValueError):bounds(box,90,90)
 def test_multiple_strips(self):
    x=np.full(501,55.0);x[::50]=171;self.assertEqual(gridcount(x,6,11),(10,'seams'))
 def test_solar(self):
    a=Assembly('solar_thermal',{});heater(a,np.array([2.,4.,1.8]),np.array([1.,0.,0.]),np.array([0.,1.,0.]),1.8,1.3,lambda p:.12*p[0],18)
    self.assertEqual(sum(p['name']=='tube' for p in a.parts),18)
    self.assertEqual(len(a.contacts),4)
    self.assertTrue(all(abs(c[0][2]-.12*c[0][0])<1e-6 for c in a.contacts))
    v,f,idx=mesh([dict(parts=a.parts)]);self.assertEqual(f.max(),len(v)-1)
 def test_no_floating_support(self):
    a=Assembly('hvac',{})
    with self.assertRaises(ValueError):a.support(np.zeros(3),lambda p:1.2)
 def test_window_profile(self):
    a=Assembly('window',{});window(a,np.zeros(3),np.array([3.,0.,0.]),1.,np.array([0.,-1.,0.]),4)
    self.assertEqual(sum(p['name']=='glazing' for p in a.parts),4)
    alt=alternate([dict(kind='window',parts=a.parts,evidence={})])
    self.assertLess(alt[0]['parts'][0]['size'][2],a.parts[0]['size'][2])
 def test_regression(self):
    r=dict(pixels=300,views=3,before30=.9,after30=.45,preMAE2=.2,postMAE2=.65)
    self.assertTrue(demote(r));self.assertTrue(equipment_risk({'kind':'duct'},r))
    self.assertFalse(equipment_risk({'kind':'hvac'},dict(r,postMAE2=.04,after30=.98)))
 def test_role_fail_closed(self):
    s=dict(lock='A',binding=dict(modeling_only=True,frames=1))
    for role in ['test','review','reserve',None]:
        with self.assertRaisesRegex(ValueError,'non-modeling'):
            require_manifest('fake',dict(id='fake',lock_sha256='A',frames=[{'name':'fake.tmp','role':role}]),{},s)
 def test_disabled_sources(self):
    with self.assertRaisesRegex(ValueError,'model set'):
        require_manifest('fake',dict(id='fake',lock_sha256='A',frames=[]),{},dict(lock='A',binding=dict(modeling_only=False)))
 def test_cli_bad_name(self):
    self.assertEqual(subprocess.run([str(A/'agent'),'../../fake','bad'],capture_output=True).returncode,2)
 def test_cache_hash(self):
    import unittest.mock as mock
    with tempfile.TemporaryDirectory() as t:
        p=Path(t);(p/'fake').write_text('a')
        def fake(cmd,**opts):
            Path(cmd[cmd.index('-o')+1]).write_text('{"n":3}')
            return subprocess.CompletedProcess(cmd,0)
        with mock.patch('vision.subprocess.run',side_effect=fake) as m:
            for x in ['a','a','b']:
                (p/'fake').write_text(x)
                self.assertEqual(ask(p,'mock',[p/'fake'],'image',obj({'n':integer})),{'n':3})
            self.assertEqual(m.call_count,2)
class Integration(unittest.TestCase):
 def test_all_trials(self):
    dirs=folderlist()
    self.assertTrue(dirs)
    for p in dirs:
        with self.subTest(p=p):
            s=load(p/'source.json');self.assertTrue(s['binding']['modeling_only'])
            self.assertEqual(s['role'],'modeling')
            primary={f['name']for f in s['framebook'] if f['role']=='primary'}
            review={f['name']for f in s['framebook'] if f['role']=='review'}
            self.assertFalse(primary&review);self.assertEqual(set(s['receipts']),primary)
            if (p/'side_sources.json').exists():self.assertFalse(set(load(p/'side_sources.json'))&review)
            if (p/'rescan_inputs.json').exists():self.assertFalse(set(load(p/'rescan_inputs.json'))&review)
            if not (p/'assembly.json').is_file():continue
            d=load(p/'assembly.json');m=load(p/'metrics.json')
            self.assertFalse(d['independent_acceptance'])
            self.assertEqual(m['kept'],sum(o['active'] for o in d['objects']))
            self.assertEqual(len({o['id']for o in d['objects']}),len(d['objects']))
            self.assertEqual(m['scores']['review']['pixels'],m['scores']['retained']['pixels'])
            self.assertTrue(all(t['source']=='inferred' for o in d['objects']for t in o['parts']))
            self.assertEqual({r['frame'] for r in m['frames']},{r['i'] for r in s['framebook']})
            if (p/'verified.json').exists():
                q=load(p/'verified.json')
                for k in ['Building.blend','Context.blend']:
                    self.assertTrue(q[k]['toggle'])
                    self.assertEqual(q[k]['additional_visible'],m['parts'])
 def test_reference_cases(self):
    d=load(A/'runs/village_farm/B049/assembly.json')
    self.assertEqual(sum(o['kind']=='solar_thermal' for o in d['objects']if o['active']),2)
    a=load(A/'runs/village_farm/B081/assembly.json')
    self.assertCountEqual([o['kind']for o in a['objects']if o['active']],['pv_array','solar_thermal'])
    g=load(A/'runs/industrial/B045/assembly.json')
    self.assertEqual(sum(o['kind']=='clerestory' for o in g['objects']),22)
 def test_no_site_in_detector(self):
    for py in ['vision.py','survey.py','elevations.py','rescan.py','fit3.py','parts.py','measure_refined.py']:
        self.assertNotRegex((A/'src'/py).read_text(),r'B0[0-9][0-9]|village_farm|industrial|plymouth|b_block')
if __name__=='__main__':unittest.main()
