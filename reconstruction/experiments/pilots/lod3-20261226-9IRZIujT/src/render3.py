"""CPU-only views from the reopened delivery. Studio colours are explicit proxies."""
from pathlib import Path
import bpy,sys,json,math,numpy as np,os
from mathutils import Vector,Matrix
dst=Path(sys.argv[-1]).resolve();D=bpy.data;C=bpy.context
bpy.ops.wm.open_mainfile(filepath=str(dst/'Building.blend'),load_ui=False,use_scripts=False)
sc=C.scene;C.window.view_layer=sc.view_layers[0];C.view_layer.update()
sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=6;sc.cycles.use_denoising=True
sc.cycles.max_bounces=3;sc.render.threads_mode='FIXED';sc.render.threads=3
sc.render.resolution_percentage=100;sc.render.image_settings.file_format='PNG'
sc.render.film_transparent=False;sc.view_settings.view_transform='AgX'
sc.world=D.worlds.new('Studio');sc.world.use_nodes=True
bg=sc.world.node_tree.nodes.get('Background');bg.inputs['Color'].default_value=(.78,.87,1.,1);bg.inputs['Strength'].default_value=.85
# Avoid inherited render-only toggles. Only this unsaved presentation scene is changed.
for obj in sc.objects:
    if obj.type=='MESH':obj.hide_render=not obj.visible_get()
obs=[t for t in json.loads((dst/'assembly.json').read_text())['objects'] if t['active']]
light=D.lights.new('Soft','SUN');light.energy=3.4;light.angle=.17
s=D.objects.new('Soft',light);sc.collection.objects.link(s);s.rotation_euler=Vector((.7,-.54,1.2)).to_track_quat('Z','Y').to_euler()
cam=D.objects.new('View',D.cameras.new('View'));sc.collection.objects.link(cam);sc.camera=cam
def render(title):
    C.view_layer.update();sc.render.filepath=str(dst/(title+'.png'));bpy.ops.render.render(write_still=True)
def ortho(title,items,direction,margin,shape=(1080,700)):
    sc.render.resolution_x,sc.render.resolution_y=shape
    pts=[o.matrix_world@Vector(c) for o in items for c in o.bound_box]
    assert pts
    cam.data.type='ORTHO';r=Vector(direction).normalized();q=r.to_track_quat('Z','Y')
    pp=np.array([tuple(q.inverted()@p) for p in pts]);lo,hi=pp.min(0),pp.max(0)
    ctr=q@Vector((lo+hi)/2);cam.location=ctr+r*130;cam.rotation_euler=q.to_euler()
    cam.data.ortho_scale=max(hi[0]-lo[0],(hi[1]-lo[1])*shape[0]/shape[1])*margin;cam.data.clip_end=500
    render(title)
live=[o for o in sc.objects if o.type=='MESH' and o.visible_get()]
focus=[];direction=(.37,-1,.76)
for k in ('solar_thermal','clerestory','pv_array','hvac','window','vent','duct','tank','door','chimney'):
    subset=[o for o in obs if o['kind']==k]
    if not subset:continue
    o=max(subset,key=lambda q:q['review'].get('pixels',0))
    ns=[p['name']for p in o['parts']]
    def center(n):return Vector(o['parts'][ns.index(n)]['pos'])
    ids=[o['id']]
    if k=='solar_thermal':
        d=center('collector_sill')-center('reservoir');d.z=0;d.normalize();direction=(d.x-.54*d.y,d.y+.54*d.x,.68)
    elif k=='clerestory':
        d=Vector(o['evidence']['host']['normal']);direction=(d.x-.32*d.y,d.y+.32*d.x,.33)
    elif k in ('window','door'):
        d=Vector(np.array(o['parts'][0]['rotation'])[:,2]);direction=(d.x-.34*d.y,d.y+.34*d.x,.24)
    elif k=='hvac':
        center0=Vector(o['parts'][0]['pos'])
        ids=[j['id']for j in subset if (Vector(j['parts'][0]['pos'])-center0).length<3.2]
    focus=[a for a in live if a.get('lod3_id') in ids];break
if not focus:focus=live
ortho('detail',focus,direction,1.25)
r=Vector(direction);r.z=1.39
if any(o['kind']=='clerestory' for o in obs):r.z=.96
ortho('overview',live,r,1.12)
A=np.load(dst/'camera.npz');K=A['K'];h,w=map(int,A['shape'])
cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36
cam.data.lens=36*K[0,0]/w;cam.data.shift_x=(w/2-K[0,2])/w;cam.data.shift_y=(K[1,2]-h/2)/w
cam.matrix_world=Matrix.Translation(Vector(A['C']))@Matrix(A['R'].T@np.diag([1.,-1.,-1.])).to_4x4()
sc.render.resolution_x=w;sc.render.resolution_y=h
sc.render.pixel_aspect_x=1;sc.render.pixel_aspect_y=K[0,0]/K[1,1]
render('aligned')
for o in live:
    if 'lod3_id' in o:o.hide_render=True
render('before')
