from pathlib import Path
import os,sys,json,bpy,math,numpy as np,hashlib
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector, Matrix
folder,layer=sys.argv[sys.argv.index('--')+1:][:2];folder=Path(folder).resolve();rows=json.loads((folder/'registry.json').read_text());s=bpy.context.scene;cam=s.camera
rows=[t for t in rows if t['site']==s['site']];assert len(rows)>0
prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='OPTIX';prefs.refresh_devices()
for dev in prefs.devices:dev.use=(dev.type=='OPTIX')
names=[o.name for o in prefs.devices if o.use];assert len(names)==1 and 'NVIDIA' in names[0];print('GPU',names,flush=True)
s.render.engine='CYCLES';s.cycles.device='GPU';s.cycles.samples=64;s.cycles.use_denoising=False;s.cycles.use_adaptive_sampling=False;s.cycles.max_bounces=3;s.cycles.seed=75;s.render.resolution_percentage=100;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.use_border=False;s.render.film_transparent=False
s.view_settings.view_transform='Standard';s.view_settings.exposure=-.12;s.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.68
light=next(o for o in s.objects if o.type=='LIGHT');light.rotation_euler=(.85,-.45,-.52);light.data.angle=.025;light.data.energy=2.35
assert [v.use for v in s.view_layers]==[True,False,False];cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36.;cam.data.clip_start=.05;cam.data.clip_end=3000.;cam.data.dof.use_dof=False
out=folder/layer;out.mkdir(exist_ok=True);hashfile=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();h=hashfile(bpy.data.filepath)
registry_sha=hashfile(folder/'registry.json');rt_sha=hashfile(Path(bpy.data.filepath).parent/'rt/manifest.json');script=hashfile(__file__)
if layer=='after':assert rt_sha==s['radio_hash']
# Local, non-exported field test: demand byte-equal input mesh plus identical radio and provenance codes.
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R.parent/'blender'),os.environ['P']+'/src'];from model_contract import record
assert layer=='cut6' and rt_sha==s['radio_hash']
key=s['site'];base=R/'ground_d'/'out'/key/'Terrain.npz';test=R/'dry6b'/key/'Terrain.npz';meta=json.loads((test.parent/'stats.json').read_text());assert meta['source']==hashfile(base)and meta['mesh']==hashfile(test)and meta['method']==hashfile(R/'review/drape6.py');rows=[t for t in rows if t['key'] in ('shore','riser','car')];assert rows
obj=record(s.view_layers[0])['Terrain'];mesh=obj.data;U=np.load(base,allow_pickle=False);W=np.load(test,allow_pickle=False);n=len(U['f']);assert len(mesh.polygons)==n;iv=np.empty(n*3,'i4');mesh.loops.foreach_get('vertex_index',iv);assert np.array_equal(iv.reshape(-1,3),U['f']);oldidx=np.empty(n,'i4');mesh.polygons.foreach_get('material_index',oldidx)
pl={}
for a in ['source_code','radio_class','region_id','surface_role']:
 ar=np.empty(n,'i4');mesh.attributes[a].data.foreach_get('value',ar);pl[a]=ar
assert np.array_equal(pl['radio_class'],U['mat']) and np.array_equal(pl['source_code'],U['evidence']);attributes={'source_code':W['evidence'],'radio_class':W['mat'],'region_id':W['groups'],'surface_role':pl['surface_role'][W['parent']]};defmat=np.full(256,-1,'i4');defmat[pl['radio_class']*8+pl['source_code']+4*(pl['surface_role']==1)]=oldidx;assert np.array_equal(defmat[pl['radio_class']*8+pl['source_code']+4*(pl['surface_role']==1)],oldidx);newslots=defmat[attributes['radio_class']*8+attributes['source_code']+4*(attributes['surface_role']==1)];assert not np.any(newslots<0),('missing display slot',np.unique(W['mat'][newslots<0]))
oldv=np.empty(len(mesh.vertices)*3,dtype='f4');mesh.vertices.foreach_get('co',oldv);A=np.array(obj.matrix_world);assert np.array_equal(A[:3,:3],np.eye(3));assert np.array_equal(oldv.reshape(-1,3)+A[:3,3],U['v'].astype('f4'));v=W['v'].astype('f4');delta=(v-A[:3,3]).astype('f4');assert np.array_equal(delta+A[:3,3],v);ff=W['f'];m=bpy.data.meshes.new('dry6b_probe_only');m.vertices.add(len(v));m.vertices.foreach_set('co',delta.ravel());m.loops.add(3*len(ff));m.loops.foreach_set('vertex_index',np.ascontiguousarray(ff,'i4').ravel());m.polygons.add(len(ff));m.polygons.foreach_set('loop_start',np.arange(0,len(ff)*3,3,dtype='i4'));m.update(calc_edges=True)
for name,ar in attributes.items():m.attributes.new(name,'INT','FACE').data.foreach_set('value',np.ascontiguousarray(ar,'i4'))
for mat in mesh.materials:m.materials.append(mat)
m.polygons.foreach_set('material_index',np.ascontiguousarray(newslots,'i4'));m.set_sharp_from_angle(angle=math.radians(30));m.polygons.foreach_set('use_smooth',W['mat']!=6);m.update();obj.data=m;bpy.context.view_layer.update();assert len(obj.data.polygons)==meta['new_faces'];print('EXPERIMENTAL',key,len(obj.data.polygons),hashfile(test),flush=True)
for t in rows:
 assert hashfile(folder/'photo'/(t['key']+'.png'))==t['photo_sha']
 assert hashlib.sha256(json.dumps({k:t[k]for k in ['C','K','R','size']},sort_keys=True).encode()).hexdigest()==t['pose_hash']
 k=t['key'];target=out/(k+'.png');record=target.with_suffix('.json');W,H=t['size'];s.render.resolution_x=W;s.render.resolution_y=H;K,R,C=[np.array(t[q]) for q in ('K','R','C')];ratio=K[0,0]/K[1,1]
 s.render.pixel_aspect_x=max(1.,1./ratio);s.render.pixel_aspect_y=max(1.,ratio);cam.data.lens=K[0,0]*36./W;cam.data.shift_x=(W*.5-K[0,2])/W;cam.data.shift_y=(K[1,2]-H*.5)*ratio/W
 m=np.eye(4);m[:3,:3]=R.T@np.diag([1.,-1.,-1.]);m[:3,3]=C;cam.matrix_world=Matrix(m.tolist());bpy.context.view_layer.update();errors=[]
 for u,v in [(0,0),(0,H),(W,0),(W,H),(W/2,H/2),(W*.127,H*.68)]:
  at=C+R.T@np.linalg.solve(K,[u,v,1])*np.linalg.norm(C-t['xyz']);px,py,z=world_to_camera_view(s,cam,Vector(at));errors.append(math.hypot(px*W-u,(1.-py)*H-v));assert z>0
 print('POSE',k,max(errors),t['pose_hash'],flush=True);assert max(errors)<.05,(k,errors)
 if layer=='probe':continue
 if target.exists() or record.exists():
  z=json.loads(record.read_text());assert z['pose_hash']==t['pose_hash'] and z['model_sha']==h and z['sha256']==hashfile(target) and z['script']==script and z['rt_sha']==rt_sha and z['registry_sha']==registry_sha;continue
 s.render.filepath=str(target);bpy.ops.render.render(write_still=True,layer=s.view_layers[0].name);assert target.is_file()
 record.write_text(json.dumps(dict(experimental=True,terrain=hashfile(test),backend=prefs.compute_device_type,device=names,key=k,site=t['site'],rt_sha=rt_sha,script=script,registry_sha=registry_sha,denoise=s.cycles.use_denoising,pose_hash=t['pose_hash'],max_KRT_px=max(errors),engine=s.render.engine,model_sha=h,samples=s.cycles.samples,seed=s.cycles.seed,exposure=s.view_settings.exposure,matrix_world=m.tolist(),K=K.tolist(),sha256=hashfile(target)),indent=1))