"""Open, trace and edit this exact artifact. Check wheel heights against exported triangles."""
import sys,hashlib,time,resource
from pathlib import Path
OUTDOOR=Path(__file__).resolve().parent
sys.path.insert(0,str(OUTDOOR.parent/'src/v5p'))
from style import *
sys.path.insert(0,str(OUTDOOR))
from export_scene import shore_tiles,validate_surface
from collections import Counter
from mathutils.bvhtree import BVHTree
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def openfile(f):
 bpy.ops.wm.open_mainfile(filepath=str(f),load_ui=True);C.view_layer.update()
def snapshot():
 r={}
 for ob in C.scene.objects:
  v=np.empty((len(ob.data.vertices),3),'f');ob.data.vertices.foreach_get('co',v.ravel())
  faces=np.empty(len(ob.data.loops),'i');ob.data.loops.foreach_get('vertex_index',faces)
  r[ob['uid']]=(np.array(ob.matrix_world),hashlib.sha256(v.tobytes()+faces.tobytes()).hexdigest(),ob['source'],ob['evidence'],ob.users_collection[0].name,ob.data.name)
 return r
def verify(s,batch):
 path=OUTDOOR/'jobs'/s/batch/'assembly';f=path/'Scene.blend';sha=digest(f);start=time.monotonic();openfile(f);dt=time.monotonic()-start
 check_modes()
 assert C.scene.unit_settings.system=='METRIC' and C.scene.unit_settings.scale_length==1.0 and np.allclose(np.array(C.scene['local_to_flight_translation_m'])+np.array(C.scene['flight_to_local_translation_m']),0)
 assert C.window.workspace.name==MODES[0] and not bpy.data.texts and not bpy.data.libraries
 assert np.isfinite(np.array(C.scene['local_rect_m'])).all()
 for n,h in json.loads(C.scene['evidence_sha256']).items():assert digest(path/n)==h
 al=read(path.parent/'alignment.json')
 assert al['projection']==json.loads(C.scene['projection_json']) and al['source']==C.scene['source_digest']
 assert np.allclose(json.loads(C.scene['sfm_to_flight_sim3']),al['transform'])
 assert np.allclose(C.scene['geographic_origin'],al['projection']['latlon'],atol=1e-5)
 inv={q['id']:q for q in read(path/'inventory.json')};allowed=set(read(path/'domain.json')['views'])
 assert allowed==set(read(path.parent/'undistorted.json')['images'])
 assert allowed<={q['name'] for q in read(path.parent/'source.json')['files'] if q['role']=='model'}
 assert set(inv)==set(ob.name for ob in C.scene.objects if ob['cls'] in ['building','vehicle','tree'])
 with np.load(path/'land.npz') as land:
  a={name:land[name] for name in ('src','w','h','level','cls')}
 validate_surface(a)
 H,W=a['src'].shape
 corners=np.full((H+1,W+1),np.nan,'f')
 shores={}
 coverage=Counter();stats=Counter();geoms=[];tri=[];codes=[];clr=[];obj=[];object_ids=[];fail=[];views=Counter();ground=[];vcount=0;targets={};tree_count=0
 paint=np.array(pal)
 for ob in C.scene.objects:
  key=ob.name;me=ob.data;kind=ob['cls'];status=ob['source'];layer=G.index(ob.users_collection[0].name)
  assert key==ob['uid'] and ob.type=='MESH' and len(ob.users_collection)==1
  n=len(me.polygons);stats[kind]+=n
  if n>16000:fail.append([key,'face limit'])
  v=np.empty((len(me.vertices),3),'f');me.vertices.foreach_get('co',v.ravel());me.calc_loop_triangles()
  t=np.empty((len(me.loop_triangles),3),'i');me.loop_triangles.foreach_get('vertices',t.ravel())
  idx=np.empty(len(t),'i');me.loop_triangles.foreach_get('polygon_index',idx)
  color=np.empty(len(me.polygons),'i');me.polygons.foreach_get('material_index',color)
  rgb=np.array([paint[int(m.name[:2])] for m in me.materials],dtype='u1')[color[idx]]
  M=np.array(ob.matrix_world);V=v@M[:3,:3].T+M[:3,3];F=V[t];nn=np.cross(F[:,1]-F[:,0],F[:,2]-F[:,0])
  if not np.isfinite(V).all() or (np.linalg.norm(nn,axis=1)<1.e-9).any():fail.append([key,'geometry'])
  if kind in ['terrain','vegetation','water']:
   if (nn[:,2]<=0).any():fail.append([key,'winding'])
   coverage[layer]+=n
   if kind!='water':
    ground.append(F)
    # Recover the actual shared heights from the reopened mesh, not the exporter.
    x,y=(V[:,:2]*2).astype(int).T
    assert np.array_equal(V[:,:2],np.c_[x,y]*.5) and (x>=0).all() and (y>=0).all()
    prev=corners[y,x]
    assert (np.isnan(prev)|(prev==V[:,2])).all(),'inconsistent land corners'
    corners[y,x]=V[:,2]
   else:
    x,y=np.floor(F[:,:,:2].mean(1)*2).astype(int).T
    assert (x>=0).all() and (y>=0).all() and (a['w'][y,x]>0).all()
    assert (F[:,:,2]==a['level'][y,x,None].astype('f')).all(),'water level changed'
  elif kind=='shore':
   assert key not in shores and ob['role']=='water_land_seam' and ob['evidence']=='land.npz'
   assert n==len(F)>0 and (nn[:,2]==0).all(),'nonvertical shore'
   shores[key]=(layer,status,F)
  else:
   assert key in inv and inv[key]['status']==status and ob['evidence']=='inventory.json#'+key
   q=inv[key];refs=set(q['frames'])|set(q.get('mask_frames',[]))
   if not refs<=allowed or (status!='candidate' and len(refs)<2):fail.append([key,'view support',len(refs)])
   if np.any(np.ptp(V,axis=0)<.001):fail.append([key,'flat'])
   if kind=='tree':assert ob.pass_index==q['parent_patch']
   if kind=='vehicle':assert np.allclose(M[:3,:3],np.array(q['R'])*q.get('template_scale',[1,1,1]),atol=.00002)
   if kind=='building':
    vol=np.einsum('ij,ij->i',F[:,0],np.cross(F[:,1],F[:,2])).sum()/6.
    assert vol>1
   if status!='candidate' and kind not in targets:targets[kind]=key
   if kind=='tree' and ob['max_diameter_m']>12.001:fail.append([key,'crown'])
   views[kind+'_'+status]+=1
  if layer!=10:
   tri.append(F.astype('f'));codes.append(np.full(len(t),layer,'u1'));clr.append(rgb);obj.append(np.full(len(t),len(object_ids),'i'));object_ids.append(key)
 for k,l in [(3,1),(4,2),(5,3),(7,4),(6,2),(8,4)]:
  assert coverage[k]==int(np.sum(a['w' if k in [6,8] else 'src']==l))
 assert not np.any((a['w']>0)&(a['src']>0))
 # Sidewalls never count as ground samples or water cells.
 for key,layer,status,faces in shore_tiles(a,corners):
  assert key in shores,('missing shore',key)
  actual_layer,actual_status,actual=shores.pop(key)
  assert (actual_layer,actual_status)==(layer,status) and np.array_equal(actual,faces),('shore mismatch',key)
 assert not shores and stats['shore']==C.scene.get('shore_faces',0),'extra or missing shore faces'
 np.savez(path/'render.npz',xyz=np.concatenate(tri),layer=np.concatenate(codes),rgb=np.concatenate(clr),index=np.concatenate(obj),id=np.asarray(object_ids))
 # Terrain cell triangles are horizontal in XY, Blender chooses the final quad diagonal.
 F=np.concatenate(ground);H,W=a['src'].shape;index=np.floor(F[:,:,:2].mean(1)*2).astype(int)
 bycell=np.full((H,W,2),-1,'i');idx=np.lexsort((index[:,0],index[:,1]));assert len(idx)%2==0
 bycell[tuple(index[idx[::2]].T[::-1])]=idx.reshape(-1,2)
 def cast(xy):
  j,i=np.floor(xy*2).astype('i')
  if i<0 or j<0 or i>=H or j>=W:return None
  for r in bycell[i,j]:
   if r<0:continue
   A=F[r];u,v=np.linalg.solve((A[1:,:2]-A[:1,:2]).T,xy-A[0,:2])
   if min(u,v,1-u-v)>=-1e-4:return float(A[0,2]*(1-u-v)+A[1,2]*u+A[2,2]*v)
  return None
 wheel={};missing=0;trees_unsupported=0
 for key,q in inv.items():
  if q['status']=='candidate':continue
  if q['cls']=='tree':
   z=cast(np.array(q['center']));trees_unsupported+=int(z is None or abs(z-q['bottom'])>.4)
  if q['cls']!='vehicle':continue
  data=np.load(P/'assets/vehicles'/(q['template']+'.npz'));M=np.array(bpy.data.objects[key].matrix_world);points=data['contacts']@M[:3,:3].T+M[:3,3];wheel[key]=[]
  for p in points:
   z=cast(p[:2]);missing+=int(z is None);wheel[key].append(float(p[2]-z) if z is not None else None)
 # Even a scene without objects can be tested by moving a tile.
 if not targets:targets['surface']=next(iter(C.scene.objects)).name
 before=snapshot();assert len(before)==len(C.scene.objects);source_count=len(before)
 delta={}
 for i,(k,name) in enumerate(targets.items()):
  delta[name]=[.75,i+.25,-.3];bpy.data.objects[name].location=np.asarray(bpy.data.objects[name].location)+delta[name]
 C.view_layer.update();C.preferences.filepaths.save_version=0
 dest=path/'edit-test.blend';bpy.ops.wm.save_as_mainfile(filepath=str(dest),compress=True);openfile(dest);check_modes();after=snapshot();assert before.keys()==after.keys()
 for key,(A,*rest) in before.items():
  B,*result=after[key];assert rest==result
  A[:3,3]+=delta.get(key,[0,0,0]);assert np.allclose(A,B,atol=.0001),key
 assert sha==digest(f)
 errs=np.array([abs(e) for row in wheel.values() for e in row if e is not None]);q=np.percentile(errs,[50,90,100]).tolist() if len(errs) else []
 log=dict(sha=sha,elapsed=dt,objects=source_count,summary=dict(views),faces=dict(stats),size=f.stat().st_size,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,errors=fail,moved=targets,contact=wheel,missing=missing,over=int((errs>.15).sum()),abs_wheel=q,tree_base_open_or_gt40=trees_unsupported)
 (path/'qa.json').write_text(json.dumps(log,ensure_ascii=False,indent=1))
 print(s,fail[:6],targets,len(errs),q,missing,log['over'],trees_unsupported,flush=True)
 assert not fail,fail[:3]
verify(*sys.argv[sys.argv.index('--')+1:])
