"""Integration test only: execute the actual hook, save a separate local copy and reopen; no D5 saves."""
import bpy,sys,json,runpy,hashlib,collections,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree as BVH
from pathlib import Path
G=Path(__file__).resolve().parent;site=bpy.context.scene['site'];original=Path(bpy.data.filepath);folder=original.parent
job=sys.argv[-1];output=G/job;output.mkdir(exist_ok=True)
load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original_hash=sha(original);md=load(folder/'rt/manifest.json');base=load(folder/'trees.json');by={x['id']:x for x in md['objects']}

def get(o):
 v=np.empty(len(o.data.vertices)*3,'f4');o.data.vertices.foreach_get('co',v)
 f=np.empty(len(o.data.loops),'i4');o.data.loops.foreach_get('vertex_index',f)
 return v.reshape(-1,3),f.reshape(-1,3)

def data(o):
 v,f=get(o);m=np.asarray(o.matrix_world,dtype='f8');return v@m[:3,:3].T+m[:3,3],f

def fingerprint(s):
 h=hashlib.sha256();seen=set()
 for o in sorted(s.objects,key=lambda x:x.name):
  if o.type!='MESH' or o.get('kind') in ('canopy','trunk'):continue
  h.update(repr((o.name,o.data.name,o.parent.name if o.parent else None,[q.material.name if q.material else None for q in o.material_slots])).encode());h.update(np.array(o.matrix_world).tobytes())
  if o.data.name not in seen:
   seen.add(o.data.name);v,f=get(o);h.update(v.tobytes());h.update(f.tobytes())
   for field in ('source_code','radio_class','region_id','surface_role'):
    if field in o.data.attributes:
     a=np.empty(len(o.data.polygons),'i4');o.data.attributes[field].data.foreach_get('value',a);h.update(a.tobytes())
 return h.hexdigest()
for view in bpy.context.scene.view_layers:view.update()
source=fingerprint(bpy.context.scene);runpy.run_path(str(G/'test_live.py'));candidate=load(output/(site+'.json'))
copy=output/(site+'.blend');assert not copy.exists() and copy.resolve().is_relative_to(G)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(copy),compress=True,copy=True)
bpy.ops.wm.open_mainfile(filepath=str(copy),load_ui=False,use_scripts=False);s=bpy.context.scene
for view in s.view_layers:view.update()
assert fingerprint(s)==source and sha(original)==original_hash
terr=np.load(folder/'upper.npz');height=terr['heights'];origin=terr['origin'];step=float(terr['step']);assert str(terr['terrain_sha'])==md['entities']['Terrain']['source_hash']
obs=[];boxes=[];cache={};trees={};support=collections.defaultdict(list)
def bbox(v):return np.stack([v.min(0),v.max(0)])
def tree(v,f):return BVH.FromPolygons(v.tolist(),f.tolist(),all_triangles=True)
for o in s.objects:
 if o.type!='MESH' or o.name.startswith(('ED_','EV_')):continue
 if o.get('kind')=='trunk':support[o.parent.name].append(o);continue
 if o.get('kind')=='canopy':trees[o.name]=o;continue
 if o.get('kind') in ('terrain','water_tone'):continue
 v,f=data(o);obs.append((o.name,v,f));boxes.append(bbox(v))
boxes=np.asarray(boxes);assert set(trees)==set(base['objects'])
def overlap(v,f):
 b=bbox(v);ii=np.where(((boxes[:,1]>b[0])&(boxes[:,0]<b[1])).all(1))[0];hits=[]
 if len(ii):
  canopy=tree(v,f)
  for i in ii:
   name,w,t=obs[i]
   if i not in cache:cache[i]=tree(w,t)
   if canopy.overlap(cache[i]):hits.append(name)
 return len(ii),hits
protos={};meshes=collections.defaultdict(set);local_trees={};report={};warnings=[];counter=collections.Counter()
for tag,o in sorted(trees.items()):
 key=o.get('display_template');new=tag in candidate['decisions'] and candidate['decisions'][tag]['status']=='display_candidate';oldrow=base['objects'][tag]
 if not key:
  assert oldrow['status']=='fallback' and not new and len(o.data.polygons)==by[tag]['faces'];counter['unmodified_fallback']+=1;continue
 assert key==(candidate['decisions'][tag] if new else oldrow)['prototype'];counter['natural']+=1
 if new:counter['added']+=1
 if key not in protos:
  p=G/'ready'/(key+'.crown.npz');m=load(p.with_suffix('.json'));assert m['sha256']==sha(p) and m['check']==dict(valid=True,closed=True,intersect=False)
  z=np.load(p);protos[key]=z['v'],z['f'];local_trees[key]=tree(*protos[key])
 meshes[key].add(o.data.name);v,f=protos[key];u,t=get(o);assert np.array_equal(v,u) and np.array_equal(f,t)
 ev=s.objects['EV_'+tag];M=np.array(o.matrix_world);assert ev.data==o.data and np.max(abs(np.array(ev.matrix_world)-M))<.0008
 assert o.get('display_geometry_source')=='inferred' and ev.modifiers.get('R2 provenance') is not None
 labels=np.empty(len(f),'i4');o.data.attributes['source_code'].data.foreach_get('value',labels);assert np.all(labels==1)
 world=v@M[:3,:3].T+M[:3,3];bb=bbox(world);prior=np.array(by[tag]['bbox_m']);ratio=np.ptp(world,axis=0)/np.ptp(prior,axis=0);sc=np.linalg.svd(M[:3,:3],compute_uv=False);dist=float(sc[0]/sc[-1]);assert np.all(ratio>=[.63,.63,.65]) and dist<=2.65 and np.all(bb[0]>=prior[0]-.0008) and np.all(bb[1]<=prior[1]+.0008)
 (x,y),(i,j)=np.floor((bb[:,:2]-origin)/step+np.array([[-1e-8],[1e-8]])).astype(int);assert min(x,y)>=0 and i<height.shape[1] and j<height.shape[0]
 clearance=float(bb[0,2]-height[y:j+1,x:i+1].max());n,hits=overlap(world,f);counter['broad_pairs']+=n
 if hits or clearance<2.:warnings.append([tag,'crown',hits,clearance])
 stem_checks=[]
 for st in support[tag]:
  w,t=data(st);bounds=bbox(w);ref=np.asarray(by[st.name]['bbox_m']);add=st.get('display_stem_extension_m',0.);assert abs(bounds[0,2]-ref[0,2])<.0008 and abs(bounds[1,2]-ref[1,2]-add)<.0008 and np.max(abs(bounds[:,:2]-ref[:,:2]))<.0008
  xy=bounds.mean(0)[:2];anchor=np.linalg.solve(M[:2,:2],xy-M[:2,3]);h=local_trees[key].ray_cast(Vector((*anchor,-.02)),Vector((0,0,1)))[0];counter['stems']+=1
  if h is None:warnings.append([tag,st.name,'no_contact']);continue
  offset=float(M[2,3]+h.z*M[2,2]-ref[1,2]);join=offset-add
  if offset<-.65 or offset>min(2.25,.4*(prior[1,2]-prior[0,2])) or join>0.:warnings.append([tag,st.name,'stem_join',offset,join])
  if add>.0008:
   extension=w.copy();extension[:,2]=np.maximum(extension[:,2],ref[1,2]);nn,bad=overlap(extension,t);counter['extended']+=1;counter['extension_broad_pairs']+=nn
   if bad:warnings.append([tag,st.name,'extension_overlap',bad])
  stem_checks.append(dict(id=st.name,hit_minus_old_tip_m=offset,hit_minus_new_tip_m=join,extension_m=add))
 assert support[tag];report[tag]=dict(prototype=key,new=new,clearance_lower_m=clearance,scale_ratio=dist,extent_ratio=ratio.tolist(),obstacle_pairs=n,stems=stem_checks)
assert all(len(v)==1 for v in meshes.values()) and counter['natural']==candidate['natural'] and counter['added']==candidate['added']
summary=dict(site=site,version=bpy.app.version_string,input_sha=original_hash,copy_sha=sha(copy),non_tree_before_after_sha=source,counts=counter,template_count=len(meshes),alerts=warnings,objects=report,apply_sha=sha(G/'apply.py'))
(output/(site+'.audit.json')).write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False));print('REOPEN',site,counter,'alerts',warnings[:10],flush=True)
assert not warnings, (site,len(warnings))
