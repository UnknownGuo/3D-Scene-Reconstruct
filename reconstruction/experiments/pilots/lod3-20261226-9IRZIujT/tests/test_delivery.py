import json,os,hashlib,unittest,subprocess
import numpy as np
from pathlib import Path
from fit3 import module_mask,Fit
from parts import Assembly,panels
from reconcile import reconcile
from foundation import clean
from collections import Counter
ROOT=Path(os.environ['A'])
def read(p):
    return json.loads(p.read_text())
class Delivery(unittest.TestCase):
    def test_grid_hole(self):
        a=np.full((60,90,3),[135,110,81],'u1');a[:30,:30]=[100,100,140]
        mask,_=module_mask(a,np.array([45.,30.]),np.array([1.,0.]),np.array([0.,1.]),90,60,3,2)
        self.assertEqual(mask.tolist(),[[False,True,True],[True,True,True]])
        b=Assembly('pv_array',{})
        panels(b,np.zeros(3),np.eye(3)[0],np.eye(3)[1],3.,3.,3,2,lambda p:0.,mask)
        self.assertEqual(sum(p['name']=='module_rim' for p in b.parts),5)
        self.assertEqual(len(b.evidence['rails']),2)
    def test_no_unanchored_rack(self):
        b=Assembly('pv_array',{})
        def ground(p):
            if abs(p[1])>1.:raise ValueError('no supporting surface')
            return 0
        with self.assertRaisesRegex(ValueError,'no supporting surface'):
            panels(b,np.zeros(3),np.eye(3)[0],np.eye(3)[1],4.,4.,2,2,ground)
    def test_flat_conflict(self):
        p=ROOT/'jobs/v3/village_farm/B061';a=Fit(p)
        f=read(p/'second.json')['objects'];g=read(p/'roof.json')['objects']
        self.assertTrue(reconcile(a,f,g))
        a.d['depth']=a.Z.copy()
        self.assertFalse(reconcile(a,f,g))
    def test_completed_resume(self):
        r=subprocess.run([ROOT/'agent','village_farm/B061','v3','--resume'],capture_output=True)
        self.assertEqual(r.returncode,3)
    def test_regression(self):
        for py in ['fit3.py','reconcile.py','parts.py','vision.py','rescan.py','measure_refined.py','survey.py','elevations.py']:
            self.assertNotRegex((ROOT/'src'/py).read_text(),r'B0[0-9][0-9]|village_farm|industrial|plymouth|b_block')
        self.assertEqual(subprocess.run(['sha256sum','--quiet','-c',str(ROOT/'freeze/core-v3.sha256')],cwd=ROOT/'freeze/v3').returncode,0)
        self.assertEqual(subprocess.run(['sha256sum','--quiet','-c',str(ROOT/'freeze/core-v3.1.sha256')],cwd=ROOT/'freeze/v3.1').returncode,0)
        self.assertEqual(subprocess.run(['sha256sum','--quiet','-c','freeze/delivery.sha256'],cwd=ROOT).returncode,0)
        for py in (ROOT/'src').glob('*.py'):
            if py.name!='report.py':self.assertEqual(py.read_bytes(),(ROOT/'freeze/v3.1/src'/py.name).read_bytes())
    def test_cases(self):
        ds=sorted((ROOT/'jobs/v3').glob('*/*'))
        self.assertEqual(len(ds),9)
        for q in ds:
            with self.subTest(scene=q.parent.name,building=q.name):
                self.check_one(q)
    def check_one(self,q):
        rec=read(q/'delivery.json')
        self.assertTrue(rec['modeling_only']);self.assertFalse(rec['formal'])
        self.assertEqual([rec['scene'],rec['target']],[q.parent.name,q.name])
        for name,hashcode in rec['outputs'].items():
            with (q/name).open('rb') as f:self.assertEqual(hashlib.file_digest(f,'sha256').hexdigest(),hashcode)
        s=read(q/'source.json');m=read(q/'metrics.json')
        review={f['name']for f in s['framebook'] if f['role']=='review'}
        primary={f['name']for f in s['framebook'] if f['role']=='primary'}
        self.assertEqual(set(s['receipts']),primary)
        self.assertEqual(review,set(read(q/'review_sources.json')))
        self.assertFalse(review&primary)
        depths=read(q/'fit_depth_sources.json')
        self.assertEqual(primary,set(depths))
        for k in primary:self.assertEqual(depths[k],{'depth':s['receipts'][k]['depth']})
        self.assertEqual(depths|read(q/'review_sources.json'),read(ROOT/'audit/original'/q.parent.name/q.name/'review_sources.json'))
        for name in ('side_sources.json','rescan_inputs.json'):
            if (q/name).is_file():self.assertFalse(review&set(read(q/name)))
        self.assertFalse(m['independent_acceptance'])
        self.assertEqual(m['scores']['review']['pixels'],m['scores']['retained']['pixels'])
        objs=read(q/'assembly.json')['objects']
        self.assertEqual(m['kept'],sum(o['active']for o in objs))
        self.assertEqual(Counter(o['kind'] for o in objs if o['active']),m['kinds'])
        self.assertEqual(len(set(o['id']for o in objs)),len(objs))
        for o in objs:
            for p in o['parts']:
                self.assertEqual(p['source'],'inferred');self.assertIn(p['basis'],['prior','image_fit'])
            for a,b in o['contacts']:
                self.assertGreaterEqual(b[2]-a[2],-.012)
                self.assertTrue(np.allclose(a[:2],b[:2]))
            if o['kind']=='pv_array':
                self.assertEqual(sum(p['name']=='module_rim'for p in o['parts']),np.sum(o['evidence']['occupied']))
        for name in ('Building.blend','Context.blend'):
            v=read(q/'verified.json')[name]
            self.assertEqual(v['additional_visible'],m['parts']);self.assertTrue(v['toggle'])
            self.assertTrue(v['external_layers_unchanged'])
            self.assertEqual(rec['outputs'][name],v['sha'])
if __name__=='__main__':unittest.main()
