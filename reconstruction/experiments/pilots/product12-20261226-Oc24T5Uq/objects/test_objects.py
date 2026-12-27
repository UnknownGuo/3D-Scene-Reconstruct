"""Local geometry regression including negative controls and the frozen delivery inventory."""
import unittest,tempfile
from recheck import *
from cars import orientation
def solid(x=0.,y=0.,z=0.,width=1.):return prism(sh.box(x,y,x+width,y+width),z,z+width)
class Geometry(unittest.TestCase):
 def test_closed_and_open(self):
  v,f=solid()
  self.assertAlmostEqual(verify(v,f)['volume'],1.)
  self.assertEqual(verify(v,f[:-1],False)['cgal'],3)
  with self.assertRaises(ValueError):verify(v,f[:-1])
 def test_degenerate(self):
  v,f=solid();v[f[0,2]]=v[f[0,1]]
  self.assertEqual(verify(v,f,False)['cgal'],1)
 def test_bad_winding(self):
  v,f=solid();f[0]=f[0,::-1]
  self.assertEqual(verify(v,f,False)['cgal'],2)
 def test_non_manifold_vertex(self):
  v,f=weld(*stack([solid(),solid(1,1,1)]))
  # Every undirected edge is paired, but the link of the shared vertex has two disconnected components.
  self.assertEqual(counts(f),(0,0))
  self.assertEqual(len(v),15)
  witness=np.flatnonzero((v==1).all(1));self.assertEqual(len(witness),1)
  near=f[(f==witness[0]).any(1)];links=near[near!=witness[0]].reshape(-1,2)
  a=np.unique(links)
  x=coo_matrix((np.ones(len(links)),np.searchsorted(a,links).T),shape=(len(a),len(a)))
  self.assertEqual(connected_components(x,directed=False)[0],2)
  # CGAL rejects the offending face during Surface_mesh::add_face before the later vertex pass.
  self.assertEqual(verify(v,f,False)['cgal'],2)
  with self.assertRaises(ValueError):verify(v,f)
 def test_crosses(self):
  x=solid();y=solid(.3,.4,.5)
  self.assertEqual(verify(*stack([x,y]),False)['cgal'],5)
  self.assertEqual(collide(x,y)['relation'],'facets_intersect_or_touch')
 def test_touch_and_separation(self):
  self.assertIsNotNone(collide(solid(),solid(1,0,0)))
  self.assertIsNone(collide(solid(),solid(1.00001,0,0)))
 def test_quantization(self):
  a=solid(512.);b=solid(513.000001)
  self.assertIsNone(collide(a,b))
  self.assertIsNotNone(collide(*[(v.astype('f').astype(float),f)for v,f in (a,b)]))
 def test_containment_multibody(self):
  a=solid(-1,-1,-1,4);b=stack([solid(10,10,10),solid()])
  self.assertEqual(collide(b,a)['relation'],'object_in_context')
  self.assertEqual(collide(a,b)['relation'],'context_in_object')
  self.assertIsNone(collide(solid(),stack([solid(-2,0,0),solid(2,0,0)])))
 def test_gapped_slope(self):
  # A sloped ground triangle is wholly under a large face, no object vertex lies inside its projection.
  g=np.array([[[0,0,0.],[1,0,.13],[0,1,.22]]])
  w=np.array([[[-1,-1,.26],[4,-1,.26],[-1,4,.26]]])
  self.assertAlmostEqual(gap(w,g),.04,places=9)
  w[:,:,2]-=.05;self.assertAlmostEqual(gap(w,g),-.01,places=9)
 def test_vertical_riser(self):
  v,f=solid();u=np.array([[[.5,-1.,-.2],[.5,3.,-.2],[.5,.3,2.]]])
  self.assertTrue(hit(v[f],u))
 def test_pose_rotation_scale(self):
  X=np.diag([2.,3.,1.2,1.]);R=orientation(X,np.array([.06,-.04]))
  self.assertTrue(np.allclose(R.T@R,np.diag([4.,9.,1.44])))
  self.assertGreater(np.linalg.det(R),0.)
 def test_overlay_id(self):
  self.assertEqual(merge({'B1':1,'B2':2},{'B2':4}),{'B1':1,'B2':4})
  with self.assertRaises(ValueError):merge({'B1':1},{'B2':5})
class Production(unittest.TestCase):
 def test_overlay_witnesses(self):
  # Deliberately add a closed obstacle around each class in an isolated synthetic replacement folder.
  spec=load(E/'bridges.json')[0];s=spec['site']
  base=P/'buildings/release_base/base'
  parts=load(OUT/s/'ready.json')['objects']
  ids=[x['id'] for x in load(base/s/'ready.json')['objects'] if x['kind']=='building']
  kinds=['vehicle','canopy','trunk','shrub','bridge','pier'];records=[];expected=[]
  with tempfile.TemporaryDirectory(dir=E,prefix='synthetic_') as tmp:
   folder=Path(tmp)
   for kind,key in zip(kinds,ids):
    row=next(x for x in parts if x['kind']==kind)
    item=exchange.read(OUT/s/(row['id']+'.npz'),True)
    lo,hi=BBox(item['v']);a,b=prism(sh.box(*(lo[:2]-.05),*(hi[:2]+.05)),lo[2]-.05,hi[2]+.05)
    path=exchange.put(folder,s,key,'building',a,b,'brick','inferred')
    records.append(dict(id=key,sha256=sha(path)))
    expected.append((key,row['id']))
   dump(folder/s/'ready.json',dict(site=s,objects=records))
   obs=examine(s,base,folder)
   self.assertTrue(set(expected)<={(x['context'],x['part'])for x in obs['hits']})
   self.assertEqual(set(obs['affected_replacements']),set(ids[:len(kinds)]))
   self.assertFalse(obs['affected_base'])
   for h in obs['hits']:self.assertEqual(set(h['witnesses']),{'world_f64','world_f32'})
 def test_prototypes(self):
  manifest=load(lib/'manifest.json');self.assertEqual(len(manifest),9)
  for name,q in manifest.items():
   self.assertEqual(q['sha'],sha(lib/(name+'.npz')))
   self.assertEqual(len(q['parts']),3 if name=='tracked' else 5)
   if name!='tracked':
    self.assertLess(q['wheel_vertex_max_m'],.0001)
    self.assertEqual(q['origin_sha'],sha(ASSETS/(name+'.npz')))
   self.assertEqual(verify(*stack(template(name)))['cgal'],0)
 def test_inventory_and_clearances(self):
  totals=Counter()
  self.assertEqual(len(SITES),7)
  for s in SITES:
   q=load(E/'qa/actual'/(s+'.json'));z=q['summary'];r=load(OUT/s/'ready.json')
   self.assertEqual(z['manifest'],sha(OUT/s/'ready.json'))
   self.assertEqual(z['terrain'],sha(P/'terrain/out'/s/'Terrain.npz'))
   self.assertEqual(z['buildings'],sha(P/z['building_set']/s/'ready.json'))
   self.assertFalse(z['unattached'] or z['trunk_into_crown'] or z['car_pairs'] or z['car_walls'] or z['plant_or_bridge_intersections'])
   self.assertFalse(any(r['warnings'].values()))
   self.assertEqual(len(q['vehicles']),z['n_vehicles'])
   for d in q['vehicles'].values():
    self.assertEqual(len(d['nominal_m']),4)
    self.assertEqual(len(d['support_gaps_m']),4)
    self.assertLessEqual(np.max(np.abs(d['nominal_m'])),.06)
    self.assertTrue(all(0<=g<=.06 for g in d['support_gaps_m']))
    self.assertTrue(all(not p['crossed'] and p['minimum_m']>=0 for p in d['parts']))
   self.assertTrue(all(2<=v['minimum_m']<=3 for v in q['crowns'].values()))
   self.assertTrue(all(d['inside_m']>.15 and d['worst_end_m']>0 and len(d['supported_piers'])==2 for d in z['bridge'].values()))
   totals.update(dict(vehicles=z['n_vehicles'],wheels=z['n_wheeled']*4,belts=z['track_units']*2,objects=z['denominator'],plants=r['trees'],excluded=r['source_candidates']))
  self.assertEqual(dict(totals),dict(vehicles=577,wheels=2296,belts=6,objects=7639,plants=2216,excluded=56))
 def test_settled(self):
  report=load(E/'qa/cross/settled/summary.json')
  self.assertTrue(report['clear'] and report['complete'])
  self.assertEqual(set(report['sites']),set(SITES))
  self.assertEqual(sum(r['effective_context']for r in report['sites'].values()),329)
 def test_replay(self):
  r=load(E/'replay/repeat01/result.json')
  self.assertEqual(set(r['sites']),set(SITES))
  self.assertTrue(r['identical'])
if __name__=='__main__':unittest.main()
