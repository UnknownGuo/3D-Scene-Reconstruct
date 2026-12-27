"""Render saved model in a temporary Blender process. Cameras use the same cropped intrinsics as the development images."""
import bpy,os,json,numpy as np,sys
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
folder=Path('render');folder.mkdir(exist_ok=True)
def read(f):return json.loads(Path(f).read_text())
c=read('case.json');k=c['target'];display=read('display.json');extra=len(read('plan.json')['layers'])>7
for variant in ('main','baseline'):
    model=Path('model.blend') if variant=='main' else Path(os.environ['P'])/c['coarse']/'model.blend'
    bpy.ops.wm.open_mainfile(filepath=str(model.resolve()),load_ui=False,use_scripts=False)
    sc=bpy.context.scene;camera=sc.camera
    if camera is None:camera=next(o for o in sc.objects if o.type=='CAMERA');sc.camera=camera
    sc.render.engine='CYCLES';sc.cycles.device='CPU';sc.cycles.samples=10;sc.cycles.max_bounces=2;sc.cycles.use_denoising=True
    sc.render.image_settings.file_format='PNG'; sc.render.image_settings.color_mode='RGB'
    sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast'
    sc.render.resolution_percentage=100
    sc.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.55
    for m in bpy.data.materials:
        rgba=tuple(m.diffuse_color)
        m.use_nodes=True
        for node in m.node_tree.nodes:
            if node.type=='BSDF_PRINCIPLED':
                node.inputs['Base Color'].default_value=rgba
                node.inputs['Roughness'].default_value=.8
    sc.render.pixel_aspect_x=1.;sc.render.pixel_aspect_y=1.
    for o in sc.objects:
        if o.type=='MESH' and o.get('parent_id')==k:
            o.data.polygons.foreach_set('use_smooth',np.zeros(len(o.data.polygons),dtype=bool))
            o.data.update()
        if o.type=='LIGHT' and o.data.type=='SUN':
            o.data.energy=3.25;o.rotation_euler=Vector((-.42,.95,-.76)).to_track_quat("-Z","Y").to_euler()
    def snap(tag,index=0):
        for i,vl in enumerate(sc.view_layers):vl.use=i==index
        bpy.context.window.view_layer=sc.view_layers[index]
        sc.render.filepath=str((folder/(tag+'.png')).resolve())
        bpy.ops.render.render(write_still=True)
    # Fixed overview of the subject. Other buildings remain present in all photogrammetric views.
    camera.data.type='ORTHO';camera.data.ortho_scale=display['scale']
    camera.rotation_mode='QUATERNION'
    rot=Quaternion((0,0,1),float(np.deg2rad(display['az'])))@Quaternion((1,0,0),float(np.deg2rad(90.-display['el'])))
    camera.rotation_quaternion=rot;camera.location=Vector(display['centre'])+rot@Vector((0,0,display['scale']*3))
    camera.data.clip_end=max(2500.,display['scale']*5)
    sc.render.resolution_x=1460;sc.render.resolution_y=960
    for o in sc.objects:
        if o.type=='MESH' and o.get('parent_id')!=k:o.hide_render=True
    sc.render.film_transparent=True;sc.render.image_settings.color_mode='RGBA'
    snap('overview_'+variant)
    if variant=='main' and extra:snap('overview_enabled',7)
    sc.render.film_transparent=False;sc.render.image_settings.color_mode='RGB'
    for o in sc.objects:
        if o.type=='MESH':o.hide_render=False
    for ident in display['frames']:
        row=next(r for r in read('frames.json')['frames'] if r['id']==ident)
        d=np.load('frames/'+row['role']+'/'+ident+'.npz');h,w=map(int,d['shape'])
        K=d['K'];aspect=float(K[0,0]/K[1,1])
        assert .90<aspect<1.1
        sc.render.pixel_aspect_x=max(1.,1./aspect);sc.render.pixel_aspect_y=max(1.,aspect)
        sc.render.resolution_x=w;sc.render.resolution_y=h
        camera.data.type='PERSP';camera.data.sensor_fit='HORIZONTAL';camera.data.sensor_width=36.
        camera.data.lens=float(K[0,0]*36./w)
        camera.data.shift_x=float((w*.5-K[0,2])/w)
        camera.data.shift_y=float((K[1,2]-h*.5)*aspect/w)
        rm=Matrix((d['R'].T@np.diag([1.,-1.,-1.])).tolist()).to_4x4();rm.translation=Vector(d['C'])
        camera.matrix_world=rm
        snap(ident+'_'+variant)
        if variant=='main' and extra:snap(ident+'_enabled',7)
