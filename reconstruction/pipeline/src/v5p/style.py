import bpy,sys,os,json,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion
P=Path(__file__).resolve().parents[2]
C=bpy.context
G=['01  建筑','02  车辆','03  树木与树群','04  地面 · 观测','05  地面 · 推算','06  植被表层','07  水面 · 推算','08  地面 · 浏览补齐','09  水面 · 临时','10  已确认 · 属性待核','11  疑似 · 存在待核']
MODES=['01 完整浏览','02 工程编辑','03 证据核查']
hidden=[{10},{7,8,9,10},set()]
pal=[(0,0,0)]+[c['rgb'] for c in json.loads((P/'configs/scene_vocab_macro7.json').read_text())['classes']]
names=['未判表面','建筑','硬质地面','树木','草地','裸土','水面','车辆']
def lin(rgb):return [((v/255+.055)/1.055)**2.4 if v/255>.04045 else v/(255*12.92) for v in rgb]+[1.]
def mat():
 a=[]
 for i,v in enumerate(pal):
  m=bpy.data.materials.new(f'{i:02} · {names[i]}');m.diffuse_color=lin(v);a.append(m)
 return a
def evidence(k):
 return lin([(16,126,119),(16,126,119),(16,126,119),(16,126,119),(235,177,62),(72,175,75),(47,150,195),(215,76,148),(215,76,148),(255,116,29),(141,80,211)][k])
def check_modes():
 C.view_layer.update()
 for i,n in enumerate(MODES):
  sp=next(a.spaces.active for a in bpy.data.workspaces[n].screens[0].areas if a.type=='VIEW_3D')
  for k,g in enumerate(G):
   for ob in bpy.data.collections[g].objects:
    if ob.visible_get(view_layer=C.view_layer,viewport=sp)!=(k not in hidden[i]):raise ValueError((i,k,ob.name,sp.use_local_collections))
def frame_all():
 C.view_layer.update();ang,el=np.radians(C.scene['overview_degrees'])
 rot=Quaternion((0,0,1),float(ang))@Quaternion((1,0,0),float(np.pi/2-el))
 bb=np.array([tuple(ob.matrix_world@Vector(v)) for ob in C.scene.objects if ob.type=='MESH' and ob.users_collection[0].name!=G[-1] for v in ob.bound_box])
 B=np.array(rot.to_matrix());uv=bb@B;ext=np.ptp(uv,axis=0);ctr=(uv.min(0)+uv.max(0))*.5@B.T
 distance=max(ext[0],ext[1]*1.73)*.757
 for i,n in enumerate(MODES):
  for ar in bpy.data.workspaces[n].screens[0].areas:
   if ar.type!='VIEW_3D':continue
   sp=ar.spaces.active;rv=sp.region_3d;sp.clip_start=.06;sp.clip_end=3000;sp.lens=50
   rv.view_distance=distance;rv.view_location=Vector(ctr);rv.view_perspective='ORTHO';rv.view_rotation=rot
   sp.shading.type='SOLID';sh=sp.shading;sh.light='STUDIO';sh.studio_light='paint.sl';sh.color_type='OBJECT' if i==2 else 'MATERIAL'
   sh.show_object_outline=i==1;sh.show_shadows=False;sh.show_cavity=False;sh.show_specular_highlight=False
   sh.background_type='VIEWPORT';sh.background_color=(.937,.953,.958)
   sp.overlay.show_overlays=i==1;sp.show_gizmo=True;sp.show_gizmo_object_translate=i==1
   sp.overlay.show_floor=False;sp.overlay.show_axis_x=False;sp.overlay.show_axis_y=False;sp.overlay.show_cursor=False
 C.scene.view_settings.view_transform='Standard';C.scene.unit_settings.system='METRIC';C.scene.unit_settings.scale_length=1
 C.preferences.filepaths.save_version=0
 C.scene['evidence_legend']='青绿 观测与确认 · 黄 推算 · 绿 可见植被 · 蓝 水 · 粉 占位 · 橙 属性待核 · 紫 疑似'
 check_modes()
def write(path):
 frame_all()
 bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True,check_existing=False)
