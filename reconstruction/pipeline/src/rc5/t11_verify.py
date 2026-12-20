import bpy,sys,os,resource,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from common import *
def snapshot():
 rows={};tri=[];labels=[];fail=[]
 for ob in bpy.context.scene.objects:
  if ob.type!='MESH':continue
  m=ob.data;v=np.empty(len(m.vertices)*3,'f');m.vertices.foreach_get('co',v)
  m.calc_loop_triangles();t=np.empty(len(m.loop_triangles)*3,'i');m.loop_triangles.foreach_get('vertices',t)
  M=np.asarray(ob.matrix_world);V=v.reshape(-1,3)@M[:3,:3].T+M[:3,3]
  f=V[t.reshape(-1,3)];tri.append(f.astype('f'));labels.extend([ob.name]*len(f))
  normal=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
  if not np.isfinite(f).all() or (np.linalg.norm(normal,axis=1)<1e-10).any():fail.append([ob.name,'invalid geometry'])
  if ob['cls'] in ['terrain','vegetation','water'] and (normal[:,2]<=0).any():fail.append([ob.name,'flipped'])
  if ob['cls'] in ['building','tree','vehicle','trunk'] and np.any(np.ptp(V,axis=0)<=0):fail.append([ob.name,'empty volume'])
  rows[ob.name]=dict(location=M[:3,3].tolist(),rotation=M[:3,:3].tolist(),dims=np.ptp(v.reshape(-1,3)@M[:3,:3].T,axis=0).tolist(),digest=hashlib.sha256(v.tobytes()+t.tobytes()).hexdigest(),parent=ob.parent.name if ob.parent else None,entity=ob['entity'],cls=ob['cls'],evidence=ob['evidence'],sha=ob['sha256'],source=ob['source'],faces=len(m.polygons),data=m.name)
 return rows,np.concatenate(tri),np.array(labels),fail
def verify(out):
 src=out/'UNACCEPTED.blend';t=time.monotonic()
 def load_blend(p):
  bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.wm.open_mainfile(filepath=str(p),load_ui=False);bpy.context.view_layer.update()
 load_blend(src);dt=time.monotonic()-t;scene=bpy.context.scene
 check(np.allclose(np.array(scene['local_to_flight_translation_m'])+np.array(scene['flight_to_local_translation_m']),0) and scene.unit_settings.system=='METRIC','metric metadata')
 r,tri,names,fail=snapshot()
 index={v['id']:v for v in load(out/'objects.json')['objects']};ev={k:sha(out/k) for k in ['surface.npz','terrain.npz','objects.json','votes.npz']}
 pts=np.load(out/'votes.npz');allowed=set(pts['names'])
 affected={};classes=set();trace=0;coverage=Counter()
 for k,q in r.items():
  f,key=q['evidence'].split('#');valid=ev.get(f)==q['sha'];typ=q['cls'];en=q['entity']
  if f=='objects.json':
   a=index.get(key,{});valid=valid and en==key and len(set(a.get('frames',[])))>=2 and set(a['frames'])<=allowed
   if typ=='vehicle' and not np.allclose(q['dims'][2],a['dims'][2],atol=.001):fail.append([k,'height mismatch'])
   if typ=='trunk' and q['parent']!=en:fail.append([k,'parent'])
  else:coverage[f,key]+=q['faces']
  if valid:trace+=1
  else:fail.append([k,'source missing'])
  if typ!='trunk' and typ not in classes:
   delta=[len(classes)+.25,1.,-.5];affected[en]=delta;classes.add(typ)
   ob=bpy.data.objects[k];ob.location=np.array(ob.location)+delta
 for f in ['surface.npz','terrain.npz']:
  m=np.load(out/f)['src']
  for code in (1,2,3,4):
   if coverage[f,str(code)]!=int((m==code).sum()):fail.append([f,code,'face accounting'])
 for g in ('Terrain.Placeholder','Water.Placeholder'):
  bpy.data.collections[g].hide_viewport=True;bpy.data.collections[g].hide_render=True
 bpy.context.preferences.filepaths.save_version=0
 dst=out/'edit-copy.blend';bpy.ops.wm.save_as_mainfile(filepath=str(dst),compress=True);load_blend(dst)
 for g in ('Terrain.Placeholder','Water.Placeholder'):
  if not bpy.data.collections[g].hide_viewport or not bpy.data.collections[g].hide_render:fail.append([g,'toggle'])
  bpy.data.collections[g].hide_viewport=False
 bpy.context.view_layer.update()
 q,_,_,err=snapshot();fail+=err;check(q.keys()==r.keys(),'changed membership')
 for k,a in r.items():
  after=q[k];disp=affected.get(a['entity'],[0.,0.,0.])
  if not np.allclose(np.subtract(after['location'],a['location']),disp,atol=.0001):fail.append([k,'motion'])
  for key in a:
   if key!='location' and a[key]!=after[key]:fail.append([k,key])
 faces=sum(i['faces'] for i in r.values());peak=max(i['faces'] for i in r.values())
 if faces>1500000 or peak>20000 or src.stat().st_size>80000000:fail.append(['budget'])
 report=dict(filename=src.name,seconds_open=dt,peakKiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,bytes=src.stat().st_size,faces=faces,max_faces=peak,objects=len(r),linked=[k for k,v in Counter(a['data'] for a in r.values()).items() if v>1],traced=trace,classes=sorted(classes),moved=affected,fail=fail,missing=sorted({'building','vehicle','tree'}-classes),sha=sha(src))
 np.savez_compressed(out/'triangles.npz',xyz=tri,name=names)
 save(out/'mesh.json',r);save(out/'reopen.json',report)
 print('DEVELOPMENT',out,report['objects'],report['faces'],report['classes'],len(fail),fail[:3],flush=True)
if __name__=='__main__':
 s,b,mode=sys.argv[-3:];verify(work(s,b)/mode)
