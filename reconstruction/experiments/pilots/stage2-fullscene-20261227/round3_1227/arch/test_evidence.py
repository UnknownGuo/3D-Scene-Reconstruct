import unittest, numpy as np, importlib.util
from types import SimpleNamespace as NS
if importlib.util.find_spec('evidence'):
    import evidence as mod
else:mod=NS()

class Evidence(unittest.TestCase):
    def test_repeat_neutral_glazing(self):
        # Synthetic metric wall grid. Two dark, neutral reflective bays, differing
        # contrast relative to their surrounds, both visible in separated views.
        lum=np.full((3,90,80),175,np.uint8)
        for y in [26,52]:
            lum[:,y:y+14,23:45]=np.array([60,90,77])[:,None,None]
        dz=np.zeros_like(lum,dtype='f4');mask=np.ones(lum.shape[1:],'u1')
        propose=getattr(mod,'panes',lambda *a:[])
        rs=propose(lum,dz,mask)
        self.assertEqual({tuple(r['box']) for r in rs},{(23,26,45,40),(23,52,45,66)})
        # One photo only, one repeated bay missing, or a static dark pattern
        # should not generate a new material despite strong contrast.
        self.assertFalse(propose(lum[:1],dz[:1],mask))
        one=lum.copy();one[:,52:66]=175
        self.assertFalse(propose(one,dz,mask))
        self.assertFalse(propose(lum[[0,0,0]],dz,mask))
        dz[1:,26:40,:]=1.2
        self.assertFalse(propose(lum,dz,mask))

class Real(unittest.TestCase):
    def test_build_repeat_actual(self):
        # This wall was absent in D5 despite many registered repeated boundaries.
        site='b_block'
        out=getattr(mod,'derive',lambda s:{'extras':[]})(site)
        added=[x for x in out['extras'] if x['parent']=='B005' and x['kind']=='glass_panel']
        self.assertTrue(added,'no independent multi-view panes from actual B005')
        self.assertGreaterEqual(len(added),2)
        for x in added:
            q=x['evidence']
            self.assertTrue(q['peers'] and q['source']=='inferred' and q['separation_deg']>=8 and q['support_max_plane_error_m']<=.00045)
            self.assertGreaterEqual(q['common_ratio'],.49)
            self.assertGreaterEqual(len({v['camera']for v in q['views']if v['role']=='modeling'}),2)
            self.assertTrue(len(x['v'])>=8 and len(x['f'])>=10)
            self.assertLess(np.max(x['f']),len(x['v']))

    def test_center_identity_and_angular_consensus(self):
        out=mod.derive('b_block')
        self.assertEqual([(x['id'],x['group'],x['material'],len(x['faces'])) for x in out['changes'] if x['id']=='B014'],[('B014',2,'glass',15)])
        x=next(x for x in out['changes'] if x['id']=='B014')
        self.assertGreater(x['evidence']['shared_ratio'],.42)
        self.assertGreater(x['evidence']['separation_deg'],8)
        out=mod.derive('industrial')
        self.assertFalse([x for x in out['changes'] if x['id'] in ['B045','B046']])
        self.assertEqual(out['hints']['B046']['reject'],'wrong_first_hit')
        self.assertEqual(out['hints']['B045']['reject'],'unknown')

class Texture(unittest.TestCase):
    def test_metric_tile_pitch_not_color(self):
        x=np.arange(200)[None,:]*.04
        tone=105+35*np.sin(2*np.pi*x/.24)+40*x/8
        plane=np.tile(tone,(48,1)).astype('f4');mask=np.ones_like(plane,dtype=bool)
        mask[:,:8]=False;mask[10:20,80:120]=False
        periods=getattr(mod,'periods',lambda *a:[])
        result=periods(plane,mask)
        self.assertTrue(result,'no metric pitch recovered')
        self.assertAlmostEqual(result[0]['pitch'],.24,delta=.015)
        self.assertFalse(periods(np.full_like(plane,175),mask))
        self.assertFalse(periods(np.random.default_rng(3).normal(120,20,plane.shape).astype('f4'),mask))

    def test_registered_crops(self):
        d=mod.d5
        s='village_farm';cams=d.geometry(s)
        allb=list(d.buildings(s))
        # Previously reviewed controls. Any positive wavelength must be found
        # on valid modeling pixels; lack of evidence is not a new class.
        examples=[b for b in allb if b.note.get('category')=='tile']
        self.assertTrue(examples)
        measured=[]
        for b in examples:
            for g in b.groups:
                if g.role=='roof' and g.area>15 and .78<g.n[2]<.966:
                    measured.extend(getattr(mod,'spectrum',lambda *args:[])(b,g,cams))
        self.assertTrue(measured,'no resolved repeated pattern in reviewed controls')
        self.assertTrue(all(r['role']=='modeling' and r['n']>=300 for r in measured))

    def test_real_two_axis_tile_and_occlusion_veto(self):
        out=mod.derive('village_farm')
        tile=[r for r in out['changes'] if r['material']=='tile']
        self.assertIn('B062',{r['id']for r in tile},'repeated 32cm tile courses missing')
        self.assertFalse({'B044','B056','B060','B080'} & {r['id']for r in tile},'PV or one-axis sheet leakage')
        for r in tile:
            e=r['evidence'];self.assertGreaterEqual(e['shared_ratio'],.42)
            self.assertGreaterEqual(e['separation_deg'],8)
            self.assertGreaterEqual(len(e['controls']),3)
            self.assertEqual(set(x['axis'] for x in e['directions']),{0,1})
            self.assertTrue(all(len(x['cameras'])>=2 for x in e['directions']))
