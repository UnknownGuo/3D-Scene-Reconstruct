import unittest
from pathlib import Path
from topology_base import *
from ownership import gate,pair,disjoint,dissolve,assign
from identity_scan import gap_candidates
from entry_scan import sequences
class Topology(unittest.TestCase):
    def test_no_shadow_split(self):
        good=dict(lower_views=3,pass_views=3,two_sides=True,length_fraction=.98,width_m=.82,roof_fraction=.01)
        self.assertEqual(gate(good),'separate')
        for delta in [dict(lower_views=0),dict(pass_views=1),dict(two_sides=False),dict(roof_fraction=.6),dict(width_m=.23),dict(length_fraction=.3)]:
            self.assertNotEqual(gate(dict(good,**delta)),'separate')
        self.assertEqual(gate(dict(good,conflicts=True)),'rollback')
        self.assertEqual(gate(dict(good,shared_wall=True)),'roof_sections')
        self.assertEqual(gate(dict(good,shared_wall=True,wall_views=2,separation_wall=True,facade_boundary=True)),'shared_boundary')
    def test_positive_returns_required(self):
        p=sh.box(1,1,15,11)
        y,x=np.mgrid[1.:11.:.10,1.:15.:.10]
        inside=abs(x-8)<1.1
        pts=np.c_[x.ravel(),y.ravel(),np.where(inside,0.,5.).ravel()]
        src=np.ones((28,36),int);h=np.zeros_like(src,float)
        def events(X,mask):return gap_candidates(p,dict(base=0.),X,None,h,mask)[0]
        self.assertTrue(events(pts,src))
        for flag in (0,2,4):
            self.assertFalse(events(pts,src*flag))
        self.assertFalse(events(pts[~inside.ravel()],src))
    def test_join_requires_positive_bridge(self):
        q=dict(continuous_roof=True,uninterrupted_facade_views=2,same_facade_runs=2,bridge_supported=True,occluded=False)
        self.assertEqual(gate(q),'join')
        for kw in [dict(occluded=True),dict(same_facade_runs=1),dict(intervening_wall=True),dict(bridge_supported=False),dict(uninterrupted_facade_views=1)]:
            self.assertNotEqual(gate(dict(q,**kw)),'join')
    def test_identity_and_court(self):
        p=sh.box(0,0,22,14).difference(sh.box(3,3,7,7))
        a,b=disjoint(p,[(11,-1),(11,15)],2.)
        self.assertEqual(len(a.interiors),1);self.assertAlmostEqual(p.area-a.area-b.area,28.)
        self.assertTrue(p.equals(dissolve(a,b,sh.box(10,0,12,14))))
        with self.assertRaises(ValueError):dissolve(a,b,sh.box(2,0,14,14))
        with self.assertRaises(ValueError):disjoint(p,[(20,5),(21,5)],.5)
        with self.assertRaises(ValueError):dissolve(a,b,sh.box(10.1,0,11.9,14))
    def test_history(self):
        r=assign(['a','b','c','d'],[(['a'],['a1','a2']),(['c','d'],['cd']),([],['e'])])
        self.assertEqual(r['after_to_before'],dict(a1=['a'],a2=['a'],b=['b'],cd=['c','d'],e=[]))
        self.assertEqual(r['before_to_after']['a'],['a1','a2'])
        with self.assertRaises(ValueError):assign(['a','b'],[(['a'],['b'])])
        with self.assertRaises(ValueError):assign(['a','b'],[(['a'],['x']),(['a'],['y'])])
    def test_pairing_once(self):
        ref={'a':sh.box(1,1,3,3),'b':sh.box(3,1,5,3)}
        prediction={'one':sh.box(1,1,5,3)}
        self.assertEqual(pair(ref,prediction,.5)['paired'],1)
        self.assertEqual(pair(ref,prediction,.501)['paired'],0)
        self.assertEqual(pair(ref,{})['recall'],0.)
        self.assertIsNone(pair({},prediction)['recall'])
        prediction['two']=ref['a']
        self.assertEqual(pair(ref,prediction,.5)['paired'],2)
        self.assertEqual(pair(ref,prediction,.5)['pairs'][0][:2],('a','two'))
    def test_frozen_denominator_guard(self):
        d=dict(n=1024,hits=984,missing=40,within30=890,within50=919,within80=950)
        b={g:{z:d for z in ('frozen','main','old10','review11')}for g in ROLES}
        self.assertTrue(compare_to(dict.fromkeys(ROLES,d),b,True)['passed'])
        for cut in CUTS:
            reduced=dict(d);reduced['within'+str(cut)]-=1
            self.assertFalse(compare_to(dict(primary=d,review=reduced),b,True)['passed'])
        with self.assertRaises(ValueError):compare_to(dict(primary=d,review=dict(d,n=984)),b,True)
        self.assertFalse(compare_to(dict(primary=d),b)['passed'])
    def test_ambiguous_shadow_not_columns(self):
        x=np.arange(0,10,.035)
        flat=np.repeat((120+50*np.sin(x*.5))[None,:],47,axis=0)
        self.assertFalse(sequences(flat,x))
        z=np.full_like(flat,45.)
        for v in [1.5,4.5,7.5]:z[:,abs(x-v)<.16]=180
        self.assertGreater(len(sequences(z,x)),0)
        z[:,abs(x-4.5)<.16]=45
        self.assertFalse(sequences(z,x))
    def test_structural_error_kept_out(self):
        b=load(P2/'proposals/entry/village_farm/B060-0/result.json')
        self.assertIn('unconfirmed_opening',b['issues'])
        self.assertEqual(len(b['geometry']['posts']),3)
        self.assertFalse(b['observed']['strong_opening'])
        self.assertFalse(load(P2/'proposals/accessory/plymouth/B113/result.json')['independent_identity_confirmed'])
    def test_extents_not_leaked(self):
        for s in load(ROOT/'result.json')['scenes']:
            state=load(P2/'assessment'/s/'state.json');out=P2/'scenes'/s
            a=load(out/'native.json');q=load(out/'layout.json')
            self.assertTrue(a['radio_buffers_unchanged']and a['restored'])
            self.assertEqual(len(a['layers']),q['original_layers']+4)
            self.assertEqual(set(state['identity']['before_to_after']),set(control(s)))
            for k in state['selected']:
                self.assertTrue(any(m.startswith(k+'.topo.')for m in a['layers'][list(a['layers'])[-2]]))
                self.assertFalse(any(m.startswith(k+'.topo.')for m in a['layers'][list(a['layers'])[0]]))
                self.assertFalse(any(m.startswith(k+'.topo.')for m in a['layers'][list(a['layers'])[1]]))
if __name__=='__main__':unittest.main()
