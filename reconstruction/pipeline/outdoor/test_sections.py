"""Metric roof regression fixtures with no dependency on the three survey names."""
import unittest
import numpy as np
import shapely as sh
import plateaus as pa,spans
import structure_pass as sp

def factory(slope=.03,level=7.,walls=True,offset=(255.,-15.)):
    H,W=142,154
    mask=np.zeros((H,W),bool);mask[42:99,42:113]=True
    y,x=np.indices((H,W))
    grade=(x+.5)*.5*slope+(y+.5)*.003+1.2
    z=grade+level*mask
    t=mask&~pa.nd.binary_erosion(mask)
    xy=spans.centres(t);heights=grade[t]
    cloud=np.vstack([np.c_[xy+offset,heights+height]for height in (np.arange(1.,level,.5)if walls else [level])])
    vote=np.zeros((H,W,7));vote[:,:,0][mask]=.94
    d=dict(vote=vote,aux=np.zeros_like(vote,dtype='u1'),agree=np.full((H,W),3),num=np.full((H,W),6))
    p=dict(z=z.copy(),grade=grade,good=np.ones_like(mask),e=np.ones_like(mask))
    a=dict(w=np.zeros((H,W),'u1'),ambig=np.zeros_like(mask),src=np.ones((H,W),'u1'),level=np.full((H,W),np.nan),a=z.copy(),h=z.copy(),cls=np.full((H,W),2))
    return (d,p,a,cloud,np.array(offset)),mask
class Roofs(unittest.TestCase):
    def test_genuine_roof_on_grade(self):
        args,m=factory()
        roofs,d=pa.plan(*args)
        self.assertEqual(len(roofs),1)
        (r,b),key=roofs[0]
        self.assertTrue(np.array_equal(m,r['roof']))
        self.assertTrue(np.allclose(pa.profile(m,b),args[1]['grade'],atol=1.e-5))
        self.assertGreaterEqual(d['regions'][0]['wall_bins'],9)
        self.assertEqual(d['regions'][0]['exterior']['sectors'],12)
        self.assertGreater(d['regions'][0]['exterior']['test'],12)
    def test_wall_evidence_required(self):
        args,_=factory(walls=False)
        roofs,d=pa.plan(*args)
        self.assertFalse(roofs)
        self.assertEqual(d['regions'][0]['reason'],'vertical rim not observed')
    def test_semantic_false_positive_on_ground(self):
        args,_=factory(level=.2,walls=False)
        self.assertEqual(pa.plan(*args)[0],[])
    def test_canopy_and_water(self):
        for kind in ('water','disputed','woody','uncertain','missing','single'):
            (d,p,a,cloud,o),m=factory()
            if kind=='water':a['w'][m]=1
            if kind=='disputed':a['ambig'][m]=True
            if kind=='woody':d['vote'][:,:,2][m]=.95
            if kind=='uncertain':d['vote'][:,:,0][m]=.17
            if kind=='missing':p['good'][m]=False
            if kind=='single':d['agree'][m]=1
            self.assertFalse(pa.plan(d,p,a,cloud,o)[0],kind)
    def test_insufficient_external_sectors(self):
        args,m=factory();g=args[1]['grade']
        keep=(np.indices(g.shape)[1]<26)
        self.assertIsNone(pa.localfit(m,keep,g))
    def test_steep_plane_not_extrapolated(self):
        args,_=factory(slope=.6)
        self.assertFalse(pa.plan(*args)[0])
    def test_unchanged_observations_and_water(self):
        args,m=factory()
        d,p,a,_,_=args
        a['w'][5:9,4:22]=1;a['level'][a['w']==1]=2.9
        a['ambig'][12:14,12:45]=True
        ((geom,theta),key),=pa.plan(*args)[0]
        b,r=spans.generate(geom,theta,key,p['z'],d['vote'],a['w']>0,[],pa.measured_floor(a))
        self.assertTrue(r['accepted'])
        self.assertGreaterEqual(r['new_cover'],.90)
        self.assertEqual(r['low_pixels'],0)
        self.assertEqual(len(b),1)
        original={k:q.copy()for k,q in a.items()}
        revised,proof,report=sp.revise_surface(a,p,[(b,geom,theta)])
        for k in original:np.testing.assert_equal(a[k],original[k])
        for k in ['src','h','a','w','level']:np.testing.assert_equal(a[k][~m],revised[k][~m])
        self.assertTrue(np.array_equal(proof['demoted'],m))
        self.assertTrue(np.all(revised['src'][m]==4))
        self.assertTrue(np.isnan(revised['a'][m]).all())
        self.assertTrue(report['water_unchanged'])
        self.assertTrue(np.allclose(revised['h'][m],p['grade'][m]))
    def test_dont_replace_existing_good_roof(self):
        args,m=factory();d,p,a,_,_=args
        ((g,t),key),=pa.plan(*args)[0]
        old=[dict(polygon=sh.to_geojson(sh.box(21,21,56.5,49.5)),status='visible')]
        proposed,stats=spans.generate(g,t,key,p['z'],d['vote'],a['w']>0,old,~m)
        self.assertFalse(proposed)
        self.assertEqual(stats['reason'],'effective original')
    def test_no_overlapping_sections(self):
        b=[dict(polygon=sh.to_geojson(sh.box(k,1,k+4,8)))for k in [1.,3.]]
        with self.assertRaisesRegex(ValueError,'overlapping'):sp.combine([],[(b,None,None)],{})
    def test_new_section_invalidates_car_on_roof_only(self):
        b=[dict(polygon=sh.to_geojson(sh.box(1,1,4,8)),id='B12')]
        objects=[dict(status='visible',bottom=1.,id='V'+str(k),center=[k,k])for k in (2,6)]
        flags=sp.objects_away_from_roofs(objects,b,dict(h=np.ones((20,20))),np.zeros((20,20),bool),dict(sections=['B12']))
        self.assertEqual(flags,['V2']);self.assertEqual(objects[0]['status'],'candidate')
        self.assertEqual(objects[1]['status'],'visible')
if __name__=='__main__':unittest.main()
