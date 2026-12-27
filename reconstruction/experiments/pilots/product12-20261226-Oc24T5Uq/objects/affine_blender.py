"""Private Blender geometry-only transport test of the exact production matrix rule."""
import os,sys,json,ast,hashlib
from pathlib import Path
import bpy
from mathutils import Matrix
import numpy as np
P=Path(os.environ['P']);E=Path(os.environ['E'])
sys.path.insert(0,str(P/'src'))
import exchange
job,source,op=sys.argv[-3:]
folder=E/'affine'/job;src=E/'runs'/source
assert folder.parent==E/'affine' and src.parent==E/'runs'
def load(file):return json.loads(file.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,d):(folder/name).write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False))
def matrix_for(V):
    o=(.5*(V.max(0)+V.min(0))).round().astype('f4')
    o[((V-o)+o!=V).any(axis=0)]=0.
    t=np.eye(4);t[:3,3]=o
    return V-o,t
def matrixfn(file):
 return ast.dump(next(k for k in ast.parse(file.read_text()).body if isinstance(k,ast.FunctionDef)and k.name=='matrix_for'))
def fresh(v,f,key):
 m=bpy.data.meshes.new(key)
 m.vertices.add(len(v));m.vertices.foreach_set('co',np.ascontiguousarray(v,dtype=np.float32).ravel())
 m.loops.add(3*len(f));m.loops.foreach_set('vertex_index',np.ascontiguousarray(f,dtype=np.int32).ravel())
 m.polygons.add(len(f));m.polygons.foreach_set('loop_start',np.arange(0,3*len(f),3,dtype=np.int32))
 m.update(calc_edges=True)
 m.polygons.foreach_set('use_smooth',np.zeros(len(f),dtype=np.bool_))
 return m
def make():
 assert matrixfn(Path(__file__))==matrixfn(P/'src/blend.py')
 bpy.ops.wm.read_factory_settings(use_empty=True)
 sc=bpy.context.scene
 sc.unit_settings.system='METRIC';sc.unit_settings.scale_length=1.
 sc.name='PRIVATE_GEOMETRY_CHECK'
 report=load(src/'run.json');assert report['passed']
 work=[('primary',src/'out'),('base',P/report['buildings']),('replacement',P/report['overlay'])]
 objects={};links=[];canonical={};index={}
 for site in report['requested_sites']:
  for domain,folder0 in work:
   sub=folder0/site
   for row in load(sub/'ready.json')['objects']:
    name=row['id'];key=site+'_'+domain+'_'+name
    p=sub/(name+'.npz')
    assert p.stem==name and sha(p)==row['sha256']
    q=exchange.read(p,True);v=q['v'].astype('f4');v[v==0]=0.;f=q['f']
    assert not v.dtype.hasobject
    tag=q['prototype']
    if tag:
     if tag not in canonical:
      typ=q['meta']['template'];j=str(q['meta']['part_index'])
      p0=P/'objects/library'/(typ+'.npz');assert sha(p0)==sha(src/'library'/p0.name)
      with np.load(p0)as z:
       assert np.array_equal(f,z['f'+j])
       canonical[tag]=fresh(z['v'+j].astype('f4'),f,tag)
     data=canonical[tag];t=q['transform']
    else:
     a,t=matrix_for(v)
     data=fresh(a,f,key)
    ob=bpy.data.objects.new(key,data);sc.collection.objects.link(ob)
    ob.matrix_world=Matrix(t.tolist());objects[key]=ob
    pa=q['meta'].get('parent')
    pk=site+'_'+domain+'_'+pa if pa and pa!=name else None
    if pk:links.append((key,pk))
    index[key]=dict(site=site,domain=domain,name=name,path=str(p.relative_to(P)),sha=row['sha256'],parent=pk,prototype=tag,kind=q['kind'])
   print('added',site,domain,len(objects),flush=True)
 absolute={key:ob.matrix_basis.copy() for key,ob in objects.items()}
 for child,parent in links:
  ob=objects[child];ob.parent=objects[parent];ob.matrix_parent_inverse=absolute[parent].inverted()
 bpy.context.view_layer.update()
 save('index.json',dict(objects=index,version=bpy.app.version_string,prototypes=len(canonical),link_count=len(links),script_sha=sha(P/'src/blend.py'),source=source))
 bpy.ops.wm.save_as_mainfile(filepath=str(folder/'transport.blend'),compress=False,check_existing=False)
 print('SAVED',len(objects),len(links),len(canonical),flush=True)
def take(m):
 local=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',local)
 return local.reshape(-1,3)
def reread():
 meta=load(folder/'index.json');entries=meta['objects']
 assert meta['source']==source and Path(bpy.data.filepath)==folder/'transport.blend'
 bpy.context.view_layer.update()
 assert set(bpy.context.scene.objects.keys())==set(entries)
 diagnostics={};deltas={};prototypes={}
 for j,(key,e)in enumerate(entries.items()):
  ob=bpy.data.objects[key];m=ob.data
  assert (ob.parent.name if ob.parent else None)==e['parent']
  if e['prototype']:
   prev=prototypes.setdefault(e['prototype'],m.as_pointer())
   assert prev==m.as_pointer()
  p=P/e['path'];assert sha(p)==e['sha']
  q=exchange.read(p,True);v=q['v'].astype('f4');v[v==0]=0.
  f=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',f)
  assert np.array_equal(f.reshape(-1,3),q['f'])
  local=take(m);A=np.array(ob.matrix_world,dtype='f8')
  d=local.astype('f8')@A[:3,:3].T+A[:3,3]
  # Mesh.transform uses Blender's native single-precision arithmetic.
  cp=m.copy();cp.transform(ob.matrix_world);single=take(cp);bpy.data.meshes.remove(cp)
  n=float(np.max(np.linalg.norm(single.astype('f8')-v,axis=1)))
  h=float(np.max(np.linalg.norm(d-v,axis=1)))
  nonzero=(n!=0 or h!=0)
  diagnostics[key]=dict(kind=e['kind'],domain=e['domain'],template=e['prototype'],native_m=n,affine_m=h,vertices=len(v),
    translation=A[:3,3].tolist(),changed=nonzero)
  if nonzero:
   deltas[key+'_A']=A
   deltas[key+'_v']=single
   deltas[key+'_l']=local
  if j%1000==0:print('reopened',j,flush=True)
 assert len(prototypes)==meta['prototypes']
 np.savez(folder/'differences.npz',**deltas)
 save('restore.json',dict(version=bpy.app.version_string,blend_sha=sha(folder/'transport.blend'),items=diagnostics,prototypes=len(prototypes)))
 print('REOPENED',len(entries),len(deltas)//3,flush=True)
if op=='save':make()
elif op=='reopen':reread()
else:raise SystemExit('bad operation')
