"""Read-only renders of the saved model. No postprocessing or geometry changes."""
import bpy,sys,os,math
from mathutils import Matrix,Vector
from pathlib import Path
import numpy as np
from math import radians
import json
args=sys.argv[sys.argv.index('--')+1:];dest=Path(args[0]).resolve()
dest.mkdir(exist_ok=True,parents=True)
s=bpy.context.scene
md=json.loads((Path(bpy.data.filepath).parent/'rt/manifest.json').read_text())
paired=Path(os.environ['REFERENCE']) if 'REFERENCE' in os.environ else None
mx=[md]
if paired:
    other=json.loads((paired/md['site']/'rt/manifest.json').read_text())
    if other['site']!=md['site']:raise ValueError('wrong paired site')
    mx.append(other)
s.render.engine='CYCLES';s.cycles.samples=int(os.environ.get('SAMPLES','5'));s.cycles.use_denoising=True
s.cycles.max_bounces=2;s.cycles.transparent_max_bounces=1
s.render.resolution_x=int(os.environ.get('WIDTH','1400'))
s.render.resolution_y=int(s.render.resolution_x*9/16)
s.render.resolution_percentage=100;s.render.film_transparent=False
s.world.color=(.74,.81,.90);s.view_settings.view_transform='Standard'
s.view_settings.exposure=-.45
s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=1.32
sun_strength=2.05
s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.image_settings.color_depth='8'
sun=next(x for x in s.objects if x.type=='LIGHT');sun.data.energy=sun_strength;sun.data.angle=radians(8)
sun.rotation_euler=(radians(26),radians(-33),radians(-55))
camera=s.camera;camera.data.type='ORTHO'
def view(label,layer=0,target=None,is_top=False):
    for i,v in enumerate(s.view_layers):v.use=(i==layer)
    bpy.context.window.view_layer=s.view_layers[layer]
    if target is None:
        bounds=np.array([r['bbox_m']for r in mx])
        lo=bounds[:,0].min(0);hi=bounds[:,1].max(0);sizer=1.07
    else:
        ids=target.split('+');bounds=np.array([r['entities'][n]['bbox_m']for n in ids for r in mx])
        lo=bounds[:,0].min(0);hi=bounds[:,1].max(0);sizer=1.33
    center=(hi+lo)/2
    side=hi-lo
    q=Vector((0,0,-1)if is_top else ((-.45,.93,-.75)if side[0]>=side[1]else (.94,.40,-.76))).to_track_quat('-Z','Y')
    if 'VIEW' in os.environ:
        direction=tuple(map(float,os.environ['VIEW'].split(',')))
        if len(direction)!=3 or sum(x*x for x in direction)<.001:raise ValueError('direction')
        q=Vector(direction).to_track_quat('-Z','Y')
    points=np.array([[i,j,k] for i in (lo[0],hi[0])for j in (lo[1],hi[1])for k in (lo[2],hi[2])])
    sz=np.ptp((points-center)@np.array(q.to_matrix()),axis=0)
    width=max(sz[0],sz[1]*s.render.resolution_x/s.render.resolution_y)*sizer
    width*=float(os.environ.get('SCALE','1'))
    camera.rotation_euler=q.to_euler();camera.data.ortho_scale=float(width)
    camera.data.clip_start=.05;camera.data.clip_end=7000
    camera.location=Vector(center)+q@Vector((0.,0.,max(250.,width*1.6)))
    (dest/(label+'.view.json')).write_text(json.dumps(dict(orientation=list(camera.rotation_euler),location=list(camera.location),width=camera.data.ortho_scale,labels=target,layer=layer)))
    if 'LOCAL' in os.environ:camera.data.clip_start=max(.05,max(250.,width*1.6)-float(os.environ['LOCAL']))
    out=dest/(label+'.png');s.render.filepath=str(out)
    bpy.ops.render.render(write_still=True)
    if not out.is_file():raise ValueError(out)
    print('RENDER',md['site'],label,layer,target,round(width,2))
for action in args[1:]or ['overview']:
    if action=='overview':view(action)
    elif action=='top':view(action,is_top=True)
    elif action=='evidence':view(action,layer=2)
    elif action.startswith('evidence_'):view(action,2,action[9:])
    else:view(action,0,action)
