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
registry_sha=hashfile(folder/'registry.json');rt_sha=None;script=hashfile(__file__)
X=Path(__file__).resolve().parents[1];expected=json.loads((X/'joined8'/s['site']/'verified.json').read_text())
if layer=='before':
 old=Path('assembled_d5',s['site']);assert Path(bpy.data.filepath).resolve()==(old/'model.blend').resolve() and h==json.loads((old/'proof.json').read_text())['sha']['blend'] and h==json.loads((X/'joined8'/s['site']/'delta.json').read_text())['baseline'];rt_sha=hashfile(old/'rt/manifest.json')
else:
 assert layer=='after' and s['edition'].startswith('Round 3') and not s.get('radio_hash') and not s.get('rt_manifest') and expected['model']==h and expected['changes']==s['r3_ledger']

assert layer in ('model','probe','before','after')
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
 record.write_text(json.dumps(dict(backend=prefs.compute_device_type,device=names,key=k,site=t['site'],rt_sha=rt_sha,script=script,registry_sha=registry_sha,denoise=s.cycles.use_denoising,pose_hash=t['pose_hash'],max_KRT_px=max(errors),engine=s.render.engine,model_sha=h,samples=s.cycles.samples,seed=s.cycles.seed,exposure=s.view_settings.exposure,matrix_world=m.tolist(),K=K.tolist(),sha256=hashfile(target)),indent=1))