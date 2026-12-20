"""Insert exactly one accepted detail into a COPY of the landscape. No linked assets and no handlers."""
import sys,os,json,hashlib,numpy as np,bpy
from pathlib import Path
from mathutils import Vector,Quaternion
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'src/v5p'))
from style import G,MODES,check_modes,frame_all
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text())
def viewspace(i):
    return next(a.spaces.active for a in bpy.data.workspaces[MODES[i]].screens[0].areas if a.type=='VIEW_3D')
def geometry(o):
    data=o.data;v=np.empty((len(data.vertices),3),'f');data.vertices.foreach_get('co',v.ravel())
    tri=np.empty(len(data.loops),'i');data.loops.foreach_get('vertex_index',tri)
    return (list(o.location),list(o.scale),list(o.rotation_quaternion),o.users_collection[0].name,hashlib.sha256(v.tobytes()+tri.tobytes()).hexdigest())
def make(root,source,dest):
    C=bpy.context;dest.mkdir(exist_ok=True,parents=True)
    f=root/'assembly/Scene.blend';single=source/'Building.blend'
    conf=load(source/'decision.json');name=conf['id'];detail=load(source/'asset-check.json')
    require=(sha(single)==detail['sha256'] and sha(f)==conf['coarse_sha'])
    if not require:raise ValueError('Different geometry fingerprints')
    bpy.ops.wm.open_mainfile(filepath=str(f),load_ui=True);C.view_layer.update();check_modes()
    old=bpy.data.objects[name];offset=old.location.copy();group=old.users_collection[0].name
    assert old['exists_confirmed'] and old['source']!='candidate' and old['cls']=='building'
    unchanged={o.name:geometry(o) for o in C.scene.objects if o!=old}
    with bpy.data.libraries.load(str(single),link=False) as (inp,outp):
        assert detail['name'] in inp.objects
        outp.objects=[detail['name']]
    new=outp.objects[0];bpy.data.collections[group].objects.link(new)
    for k in list(old.keys()):
        if k not in new.keys():new[k]=old[k]
    assert np.allclose(new.location,offset,atol=.0001)
    new['refinement_source_sha256']=detail['sha256'];new['uid']=name;new['exists_confirmed']=True
    new.color=old.color
    bpy.data.objects.remove(old,do_unlink=True)
    new.name=name
    C.scene['refined_id']=name;C.scene['standalone_reference']=detail['sha256']
    C.scene['focus_note']='01 以精修建筑为中心，滚轮缩小查看全景。02 与 03 仍为全域。'
    C.view_layer.update()
    C.view_layer.objects.active=new;new.select_set(True)
    frame_all()
    sp=viewspace(0);sp.shading.color_type='TEXTURE'
    sp.shading.light='STUDIO';sp.shading.studio_light='paint.sl'
    az,el=np.radians(conf['angle'])
    rot=Quaternion((0,0,1),float(az))@Quaternion((1,0,0),float(np.pi/2-el))
    rv=sp.region_3d;rv.view_rotation=rot
    corners=np.array([tuple(new.matrix_world@Vector(c)) for c in new.bound_box])
    rv.view_location=Vector(np.mean(corners,0));size=np.ptp(corners@np.array(rot.to_matrix()),0)
    rv.view_distance=max(19.,max(size[0],size[1]*1.6)*1.12)
    C.preferences.filepaths.save_version=0;C.view_layer.update()
    path=dest/'Context.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True,check_existing=False)
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=True);C.view_layer.update();check_modes()
    assert C.window.workspace.name==MODES[0] and not bpy.data.texts and not bpy.data.libraries
    assert C.scene['refined_id']==name and C.scene.unit_settings.system=='METRIC'
    assert viewspace(0).shading.color_type=='TEXTURE'
    placed=bpy.data.objects[name]
    assert placed.users_collection[0].name==group and placed.visible_get(view_layer=C.view_layer,viewport=viewspace(0))
    assert len(C.scene.objects)==1+len(unchanged)
    for ob in C.scene.objects:
        if ob.name!=name:
            values=geometry(ob);reference=unchanged[ob.name]
            assert values[3:]==reference[3:] and np.allclose(values[:2],reference[:2]) and np.allclose(values[2],reference[2]),ob.name
    v=np.array([list(placed.matrix_world@p.co) for p in placed.data.vertices])
    assert np.allclose(v,np.load(source/'final/mesh.npz')['v'],rtol=0,atol=.0002)
    images=[im for im in bpy.data.images if im.packed_file]
    assert len(images)==len(detail['packed'])
    assert sha(single)==detail['sha256'] and sha(f)==conf['coarse_sha']
    data=dict(sha=sha(path),target=name,others_checked=len(unchanged),images=len(images),placement=True,source=detail['sha256'],location=list(placed.location),visible=len([ob for ob in C.scene.objects if ob.visible_get(view_layer=C.view_layer,viewport=viewspace(0))]))
    (dest/'placement.json').write_text(json.dumps(data,indent=1))
    print('Context',data)
make(*map(Path,sys.argv[sys.argv.index('--')+1:]))
