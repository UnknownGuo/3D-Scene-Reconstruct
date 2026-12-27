"""Run after source preparation. The scene API tests run without protected camera assets."""
from pathlib import Path
import unittest,tempfile,os,sys,json,shutil
import numpy as np
import geo
import scene_tools
from core import P,sites,load,sha
from observations import SurfaceBatch,SightLines,depth,unproject
from exchange import put,read
from assemble import edges,part
from rtmodel import readmesh,storemesh,frequency_params,derive,emit_xml,validate_xml,FACETS
from contrast import split
from materials import palette
from inspect_bodies import measure,cgal
class Delivery(unittest.TestCase):
 def setUp(self):
    self.t=tempfile.TemporaryDirectory(dir=P/'work');self.p=Path(self.t.name)
    self.v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],'f8')
    self.f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],'i4')
 def tearDown(self):self.t.cleanup()
 def test_exchange_area_and_provenance(self):
    for name in ('observed','inferred','unknown','placeholder'):
        p=put(self.p,'generic','New1','building',self.v,self.f,'concrete',name,groups=[1,2,3,4])
        d=read(p);self.assertTrue((d['evidence']==name).all()and np.array_equal(d['v'],self.v))
        np.testing.assert_array_equal(d['groups'],np.arange(1,5))
 def test_exchange_strict(self):
    for name,kind,faces,mat in [('bad/b','building',self.f,'concrete'),('A','movie',self.f,'concrete'),('A','building',self.f+1,'concrete'),('A','building',self.f,'unknown_mat')]:
        with self.assertRaises(ValueError):put(self.p,'generic',name,kind,self.v,faces,mat,'observed')
 def test_sensor_batch_lidar_like(self):
    q=SurfaceBatch(self.v,np.arange(4),np.broadcast_to([0,0,1.],self.v.shape),np.full(4,.025),np.array(['asphalt']*4))
    self.assertEqual(len(q.xyz),4);self.assertEqual(q.hint[0],'asphalt')
 def test_sensor_rejects_mismatch(self):
    for args in [dict(sigma_m=-np.ones(4)),dict(xyz=self.v*np.nan),dict(normals=self.v[:,:-1]),dict(hint=['bad'])]:
        with self.assertRaises(ValueError):SurfaceBatch(**dict(dict(xyz=self.v,source_index=np.arange(4)),**args))
 def test_depth_to_sight(self):
    c=dict(role='modeling',shape=(9,5),R=np.eye(3),C=np.array([1.,2.,3.]),K=np.eye(3),sequence=0)
    r,g=unproject(c,np.array([[0.,0.],[1.,2.],[2.,1.]]),[10.,np.nan,0.],.4)
    self.assertEqual(list(g),[True,False,False]);self.assertEqual(r.hits.tolist(),[[1.,2.,13.]])
    np.testing.assert_allclose(r.free_segments()[1],[[1.,2.,12.6]])
 def test_guarded_camera(self):
    with self.assertRaisesRegex(ValueError,'protected'):depth(dict(path=self.p/'intentionally_missing',role='test'))
    with self.assertRaisesRegex(ValueError,'protected'):unproject(dict(role='reserve'),[],[])
 def test_unknown_free_interval(self):
    with self.assertRaises(ValueError):SightLines(self.v,self.v,np.arange(4),np.ones(4))
 def test_closed_orientation(self):
    a=edges(self.v,self.f);self.assertEqual(a['open_edges'],0);self.assertEqual(a['non_manifold_edges'],0)
    self.assertAlmostEqual(a['signed_volume_m3'],1/6.)
    self.assertEqual(edges(self.v,self.f[:-1])['open_edges'],3)
    self.assertEqual(edges(self.v,np.r_[self.f,self.f[:1]])['non_manifold_edges'],3)
    a=self.f.copy();a[1]=a[1][::-1];self.assertGreater(edges(self.v,a)['repeated_direction'],0)
 def test_bowtie_is_not_manifold(self):
    g=np.zeros(8,FACETS);g['role']=1
    # Two tetrahedra with a common vertex. The raw edge incidence alone is misleading.
    v=np.r_[self.v,-self.v[1:]];f=np.r_[self.f, np.array([0,4,5,6])[self.f[:,::-1]]]
    self.assertEqual(edges(v,f)['open_edges'],0)
    with self.assertRaisesRegex(ValueError,'vertex'):measure(v,f,g,['base','roof','wall','skylight','arch','parapet','tower','dormer','step','pillar'])
 def test_exact_self_intersection(self):
    k=cgal();w=np.zeros(2,'i4')
    a=self.v;b=self.f.copy()
    for v,f,pass0 in [(a,b,True),(np.r_[a,a+.1],np.r_[b,b+4],False),(np.r_[a,a+3.],np.r_[b,b+4],True)]:
        f=np.ascontiguousarray(f,dtype='i4')
        n=k(len(v),len(f),v.ctypes.data,f.ctypes.data,w.ctypes.data)
        self.assertEqual(n==0,pass0);self.assertGreaterEqual(n,0)
 def test_ply_exact(self):
    p=self.p/'test.ply';storemesh(p,self.v,self.f);v,f=readmesh(p)
    np.testing.assert_array_equal(v,self.v);np.testing.assert_array_equal(f,self.f)
    p.write_bytes(p.read_bytes()[:-2])
    with self.assertRaises(ValueError):readmesh(p)
 def test_material_partition(self):
    m=[0,2];v,f,idx=derive(self.v,self.f,m)
    np.testing.assert_array_equal(idx[f],self.f[m]);np.testing.assert_array_equal(v[f],self.v[self.f[m]])
 def test_frequency_override(self):
    a=palette();b=a['materials']['water'];orig=b['parameters']['relative_permittivity']
    b['frequency_overrides']['4900000000']=dict(relative_permittivity=68.)
    self.assertEqual(frequency_params(a,'water',3.5e9)['relative_permittivity'],orig)
    self.assertEqual(frequency_params(a,'water',4.9e9)['relative_permittivity'],68.)
    b['frequency_overrides']['4900000000']['thickness']=0.
    with self.assertRaises(ValueError):frequency_params(a,'water',4.9e9)
 def test_xml_rebinding(self):
    a=[dict(id='part',material='water',mesh='meshes/part.ply',shape_id='mesh-part',radio_material='field_water')]
    emit_xml(self.p,a,palette());validate_xml(self.p,a)
    f=self.p/'scene.xml';f.write_text(f.read_text().replace('part.ply','other.ply'))
    with self.assertRaises(ValueError):validate_xml(self.p,a)
 def test_roundtrip_and_vertical_correction(self):
    for s in sites:
        chart=load(P/'inputs'/s/'geo_transform.json')
        point=np.array([125.123,-55.401,12.65])
        llh=geo.from_local(*point,source=chart,height_correction_m=-12.12)
        xyz=geo.to_local(*llh,source=chart,height_correction_m=-12.12)
        self.assertLess(np.linalg.norm(xyz-point),.001)
        self.assertAlmostEqual(geo.to_local(*llh,source=chart)[2],12.65+12.12)
        with self.assertRaises(ValueError):geo.to_local(llh[1],llh[0],llh[2],source=chart)
 def test_enu(self):
    for s in sites:
        c=load(P/'inputs'/s/'geo_transform.json');x=np.array([-40.6,80.2,61.67])
        self.assertLess(np.linalg.norm(geo.enu_to_local(*geo.to_enu(*x,source=c),source=c)-x),.001)
 def test_family_assembly(self):
    m={'entities':{k:dict(children=[k],meta={'parent':v})for k,v in [('car',None),('w1','car'),('w2','car'),('stem','tree'),('tree',None)]}}
    self.assertEqual(scene_tools._family(m,'car'),['car','w1','w2'])
    with self.assertRaises(KeyError):scene_tools._family(m,'missing')
 def test_no_automatic_split_or_overwrite(self):
    p=self.p/'rt';p.mkdir()
    (p/'manifest.json').write_text(json.dumps(dict(mode='welded',entities=dict(B=dict(kind='building',children=['B'])))))
    (p/'materials.json').write_text(json.dumps(palette()))
    for item in [dict(roof='brick',wall='brick'),dict(roof='roof_metal',wall='brick'),dict(roof='tile',wall='brick',evidence='missing confidence')]:
        with self.assertRaises(ValueError):split({'B':item},self.p/'elsewhere',p)
        self.assertFalse((self.p/'elsewhere').exists())
    with self.assertRaises(ValueError):split({'B':{}},p,p)
if __name__=='__main__':unittest.main()
