"""Blender-side UI and part selection. Reuse the existing CPU-only writer unchanged."""
import bpy,runpy,os,json,numpy as np
from pathlib import Path
from mathutils import Quaternion,Vector
# The frozen writer groups every roof of a common source together. When the alternate
# boundary occupies the same coordinates, isolate the subject from its neighbours in view 08.
writer=Path(os.environ['CORE'])/'pack.py'
code=writer.read_text()
keyline='g = collection(name, d["layers"])'
assert code.count(keyline)==1
code=code.replace(keyline,'g = collection(name + (" · "+u if len(p["layers"])>7 and d["parent_id"]==p.get("focus") else ""), d["layers"])')
exec(compile(code,str(writer),'exec'),dict(__name__="__main__"))
p=json.loads(Path('plan.json').read_text());key=p['focus'];c=bpy.context;sc=c.scene
obj=bpy.data.objects[key+'.roof'];m=obj.data
labels=m.attributes['auto_segment'];ids=np.empty(len(m.polygons),dtype='i');labels.data.foreach_get('value',ids)
f=np.empty(len(m.loops),dtype='i');m.loops.foreach_get('vertex_index',f);f=f.reshape(-1,3)
for num in np.unique(ids):
    inside=np.setdiff1d(np.unique(f[ids==num]),np.unique(f[ids!=num]))
    if len(inside):
        prefix='采光与屋面起伏' if 100<=num<500 else ('屋段' if num<100 else '边缘')
        vg=obj.vertex_groups.new(name=prefix+'_%03d'%num);vg.add(inside.tolist(),1.,'REPLACE')
sc.name=key+' · 建筑验证'
sc['quality']='development only / observed support and inferred geometry distinguished'
sc['subject']=key
txt=bpy.data.texts.new('01 建筑试点说明')
txt.write(key+'  |  米制建筑开发版\n01 主模型。02 为电磁场景的实际几何。03 揭开屋盖。\n')
txt.write('屋盖网格按 auto_segment 区分屋段。物体数据中的顶点组保留分区内部点，便于单独编辑。拟合网格来源为 inferred。\n')
if p['numbers'].get('boundary_candidate'):
    txt.write('08 将主模型中本栋替换为独立边界候选。09 仅看该候选。原模型、场景其他对象和电磁包保持隔离。橙色为待核屋盖，墙体同属推断。\n')
elif len(p['layers'])>7:
    txt.write('08 在主模型上叠加橙色推断。09 仅看补全建议。这些部位未进入电磁导出或实测精度。\n')
txt.write('本轮未启封独立测试照片。主模型精度、投影覆盖和未验证区域请查看随附报告。\n')
ctr=np.array([tuple(obj.matrix_world@Vector(q))for q in obj.bound_box])
floor=bpy.data.objects[key+'.core']['detail_json']
C=ctr.mean(0);C[2]=.57*ctr[:,2].max()+.43*json.loads(floor)['nominal_base_m']
rad=max(np.ptp(ctr,axis=0).max(),ctr[:,2].max()-json.loads(floor)['nominal_base_m'])
disp=json.loads(Path('display.json').read_text())
rot=Quaternion((0,0,1),float(np.radians(disp['az'])))@Quaternion((1,0,0),float(np.radians(90.-disp['el'])))
for mat in bpy.data.materials:
    color=tuple(mat.diffuse_color)
    mat.use_nodes=True
    for node in mat.node_tree.nodes:
        if node.type=='BSDF_PRINCIPLED':
            node.inputs['Base Color'].default_value=color
            node.inputs['Roughness'].default_value=.8

for screen in bpy.data.screens:
    for ar in screen.areas:
        if ar.type=='VIEW_3D':
            v=ar.spaces.active
            v.region_3d.view_distance=float(rad*1.44)
            v.region_3d.view_location=Vector(C);v.region_3d.view_rotation=rot
            v.shading.show_cavity=True;v.shading.cavity_type='BOTH'
            v.shading.show_object_outline=False
cam=sc.camera
if cam:
    sc.camera.data.ortho_scale=float(rad*1.82)
    sc.camera.rotation_mode='QUATERNION';sc.camera.rotation_quaternion=rot
    sc.camera.location=Vector(C)+rot@Vector((0,0,float(rad*2.8)))
for o in sc.objects:
    if o.type=='MESH' and o.get('parent_id')==key:
        o.data.polygons.foreach_set('use_smooth',np.zeros(len(o.data.polygons),dtype=bool))
        o.data.update()
c.view_layer.objects.active=obj
c.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(Path("model.blend").resolve()),check_existing=False,compress=True,relative_remap=False)
print('FOCUS',key, len(obj.vertex_groups))
