"""Build a fresh scene from the exact matched RT meshes, unified edit ground and face ledger."""
import bpy,sys,os,json,time,gc,math
import numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from collections import Counter
sys.path.insert(0,str(Path(__file__).parent))
from rtmodel import FACETS,readmesh,digest
here=Path(sys.argv[-1]).resolve()
rt=here/'rt'
def j(p):return json.loads((rt/p).read_text())
md=j('manifest.json');lib=j('materials.json')
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene;s.name=md['title']+' · '+('无缝底座'if md['stage']==1 else 'LoD2.2')
s.unit_settings.system='METRIC';s.unit_settings.scale_length=1.;s.unit_settings.length_unit='METERS'
s['site']=md['site'];s['stage']=md['stage'];s['export_scope']=md['export_scope'];s['rt_manifest']='//rt/manifest.json'
s['source_codes']=' | '.join(str(i)+' '+v for i,v in enumerate(md['source_labels']))
s['surface_roles']=' | '.join(str(i)+' '+v for i,v in enumerate(md['roles']))
s['radio_material_codes']=' | '.join(str(i)+' '+v for i,v in enumerate(md['material_names']))
s['scene_origin']=j('geo_transform.json')['local_zero_lat_lon_h']
s['engineering_status']='副本。实测、推断、占位和未知分开记录。电磁参数为工程初值。验收见随附报告。'
layers=['01 完整浏览','02 对象工程编辑','03 四级证据来源']
label={'building':'建筑主体','terrain':'地形与水面','canopy':'树冠','trunk':'树干','shrub':'灌木','bridge':'桥身','pier':'桥墩','other':'其他构筑物','vehicle':'车辆'}
def collection(parent,name):
    c=bpy.data.collections.new(name);parent.children.link(c);return c
bases=[collection(s.collection,n)for n in ('00 ｜ 两层共用实体','01 ｜ 浏览与 RT 对照','02 ｜ 编辑独立副本','03 ｜ 来源着色')]
cats={}
def bucket(layer,kind):
    k=(layer,kind)
    if k not in cats:cats[k]=collection(bases[layer],'%02d · %s'%(layer,label[kind]))
    return cats[k]
def lin(rgb):
    def l(v):return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
    return tuple(l(a/255.)for a in bytes.fromhex(rgb))+(1.,)
def make(n,col,metallic=0.,rough=.65):
    m=bpy.data.materials.new(n);m.diffuse_color=lin(col);m.metallic=metallic;m.roughness=rough
    if not m.node_tree:m.use_nodes=True
    nt=m.node_tree
    bs=next((x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'),None)
    if bs is None:
        bs=nt.nodes.new('ShaderNodeBsdfPrincipled')
        output=next((x for x in nt.nodes if x.type=='OUTPUT_MATERIAL'),None)or nt.nodes.new('ShaderNodeOutputMaterial')
        nt.links.new(bs.outputs[0],output.inputs['Surface'])
    bs.inputs['Base Color'].default_value=m.diffuse_color
    bs.inputs['Metallic'].default_value=metallic
    bs.inputs['Roughness'].default_value=rough
    return m
regular={}
evm=[make('来源 %d · '%k+ev,lib['evidence_srgb'][ev])for k,ev in enumerate(md['source_labels'])]
def material(code):
    mid=md['material_names'][code//8]
    tier=(code//4)%2
    if code not in regular:
        row=lib['materials'][mid];c=row['srgb']
        if tier and mid in ('concrete','brick'):c='a69481'
        m=make(('屋面 · 'if tier else '')+row['label_zh']+' · '+str(code%4),c,.52 if mid in ('metal','roof_metal')else .0,.17 if mid=='water'else .69)
        m['radio_material']='field_'+mid;m['evidence_code']=int(code%4);m['display_only']=True
        regular[code]=m
    return regular[code]
def embed(name,text):
    t=bpy.data.texts.new(name);t.write(text);t.use_module=False
def select_group():
    import bpy,bmesh
    ob=bpy.context.active_object
    if ob is None or ob.type!='MESH' or ob.mode!='EDIT':raise ValueError('请进入网格编辑模式并选择一个面')
    mesh=bmesh.from_edit_mesh(ob.data)
    key=mesh.faces.layers.int.get('region_id')
    if key is None:raise ValueError('该网格没有面组')
    ids={x[key]for x in mesh.faces if x.select}
    if not ids:raise ValueError('请先点选一个面')
    for face in mesh.faces:
        if face[key]in ids:face.select_set(True)
    bmesh.update_edit_mesh(ob.data)
import inspect
embed('按当前屋段扩选.py',inspect.getsource(select_group)+'\nselect_group()\n')
embed('00 阅读说明.txt','''三维重建 · 私有工程
右上角切换视图层。三层是同一导出时刻的不同用途副本，请勿叠加或从三层一起导出。
01 完整浏览对齐 rt/manifest.json 中全部形状，车辆组件共享同型原型。地面按物性分组，边界位置完全重合。
02 对象工程编辑使用单张焊接地形 Terrain，车辆可独立修改，每只轮胎跟随车身。编辑副本不会自动写回已导出的 RT 包或共用车模。
03 四级证据来源使用面来源着色。蓝绿 observed、蓝紫 inferred、橙色 placeholder、灰色 unknown。切回实体模式，颜色选材质。实体闭合或几何拟合不代表当地材料已实测。
建筑可独立选中。数据属性 region_id 标出屋段等面组，surface_role 区分屋顶、墙与底面，source_code 标明来源，radio_class 对应材质库。各字段索引见场景自定义属性。
在编辑模式点选一个面后，可从文本编辑器打开“按当前屋段扩选.py”手动运行，按当前 region_id 选中相同面组。脚本不自动执行。
坐标与 rt/geo_transform.json 一致。单件名称、组件和面分组见 rt/manifest.json。场景未包含原始照片或设备身份。''')
def matrix_for(V):
    o=(.5*(V.max(0)+V.min(0))).round().astype('f4')
    o[((V-o)+o!=V).any(axis=0)]=0.
    t=np.eye(4);t[:3,3]=o
    return V-o,t
def mesh_for(key,v,f,attrs):
    m=bpy.data.meshes.new(key)
    m.vertices.add(len(v));m.vertices.foreach_set('co',np.ascontiguousarray(v,dtype=np.float32).ravel())
    m.loops.add(3*len(f));m.loops.foreach_set('vertex_index',np.ascontiguousarray(f,dtype=np.int32).ravel())
    m.polygons.add(len(f));m.polygons.foreach_set('loop_start',np.arange(0,3*len(f),3,dtype=np.int32))
    m.update(calc_edges=True)
    m.polygons.foreach_set('use_smooth',np.zeros(len(f),dtype=np.bool_))
    if len(m.polygons)!=len(attrs)or len(m.loops)!=len(f)*3:raise ValueError(key+' corrupted mesh')
    for fld,name in [('region_id','group'),('source_code','evidence'),('surface_role','role'),('radio_class','material')]:
        a=m.attributes.new(fld,'INT','FACE')
        a.data.foreach_set('value',np.ascontiguousarray(attrs[name],np.int32))
    values=attrs['material']*8+(attrs['role']==1).astype('u1')*4+attrs['evidence']
    slots=np.flatnonzero(np.bincount(values,minlength=256))
    remap=np.zeros(256,np.int32)
    for i,c in enumerate(slots):
        remap[c]=i;m.materials.append(material(int(c)))
    m.polygons.foreach_set('material_index',remap[values])
    m['evidence_slots']=[int(c%4)for c in slots]
    m['face_labels_sha256']=digest(attrs)
    return m
def bind(key,data,t,domain,item,entity,evidence=False):
    category=item['kind'];ob=bpy.data.objects.new(key,data);bucket(domain,category).objects.link(ob)
    ob.matrix_world=Matrix(t.tolist())
    ob['stable_id']=item['id'];ob['entity_id']=item['entity'];ob['kind']=category;ob['source_role']=domain;ob['physical_material']=item['material']
    ob['version']=item['assembly'];ob['face_labels']='region_id,source_code,surface_role,radio_class'
    for k in ['parent','assembly','template','part','subtype','method','construction_type','source_key','group_identifier']:
        val=entity['meta'].get(k)
        if isinstance(val,(str,int,float)):ob['info_'+k]=val
    if item.get('prototype'):ob['prototype']=item['prototype']
    if 'group_names'in entity['meta']:ob['group_ledger']='rt/manifest.json # entities.'+item['entity']+'.meta.group_names'
    if evidence:
        for m,c in zip(ob.material_slots,data['evidence_slots'],strict=True):
            m.link='OBJECT';m.material=evm[int(c)]
    return ob
def setup():
    src=np.memmap(rt/'faces.bin',mode='r',dtype=FACETS)
    canonical={};families={};links=[];obs=[{}, {}, {}, {}]
    for i,it in enumerate(md['objects']):
        key=it['id'];prec=it['prototype'];kind=it['kind'];entity=md['entities'][it['entity']];v,f=readmesh(rt/it['mesh'])
        if len(f)!=it['faces']or digest(f)!=it['tri_sha256']or digest(v)!=it['xyz_sha256']:raise ValueError(key)
        u=it['face_start'];attrs=src[u:u+it['faces']]
        if digest(attrs)!=it['face_labels_sha256']:raise ValueError('face data mismatch')
        if prec:
            t=np.asarray(it['transform'])
            if prec not in canonical:
                with np.load(rt/'topology/prototypes.npz') as proto:
                    canonical[prec]=mesh_for(prec,proto[prec],f,attrs)
            data=canonical[prec]
        else:
            local,t=matrix_for(v);data=mesh_for('M_'+key,local,f,attrs)
        if kind=='terrain':
            obs[1][key]=bind(key,data,t,1,it,entity)
        else:
            if prec:
                obs[1][key]=bind(key,data,t,1,it,entity)
                edit=data.copy();edit.name='ED_'+key
                obs[2][key]=bind('ED_'+key,edit,t,2,it,entity)
            else:
                edit=data;obs[0][key]=bind(key,data,t,0,it,entity)
            obs[3][key]=bind('EV_'+key,edit,t,3,it,entity,True)
            parent=entity['meta'].get('parent')
            if parent and key!=parent:links.append((key,parent))
        if i%500==0:print('mesh',i,key,flush=True)
    # Parent world transforms are preserved when individual wheel poses differ from the chassis.
    # The same matrix is used before/after binding by setting the inverse explicitly.
    absolute={o.name:o.matrix_basis.copy() for group in obs for o in group.values()}
    for key,parent in links:
        for group in obs:
            child=group.get(key)
            if child is None:continue
            obj=group.get(parent)or obs[0].get(parent)
            if obj is None:raise ValueError(('missing parent',key,parent))
            child.parent=obj;child.matrix_parent_inverse=absolute[obj.name].inverted()
    v,f=readmesh(rt/md['terrain']['file'])
    with np.load(rt/'topology/surface.npz')as z:
        a=np.empty(len(f),FACETS)
        for field in a.dtype.names:a[field]=z['groups'if field=='group'else field]
    entity=md['entities']['Terrain'];u=dict(id='Terrain',entity='Terrain',kind='terrain',material='per_face',assembly='inherited')
    loc,t=matrix_for(v);m=mesh_for('Terrain_Welded',loc,f,a);bind('Terrain',m,t,2,u,entity);bind('EV_Terrain',m,t,3,u,entity,True)
    print('made',len(md['objects']),len(canonical),'shared meshes',flush=True)
setup()
s.view_layers[0].name=layers[0]
for t in layers[1:]:s.view_layers.new(t)
for i,view in enumerate(s.view_layers):
    for j,col in enumerate(bases):
        view.layer_collection.children[col.name].exclude=j not in [(0,1),(0,2),(3,)][i]
    view.use=(i==0)
bpy.context.window.view_layer=s.view_layers[0]
lo,hi=np.asarray(md['bbox_m']);origin=Vector(((lo+hi)*.5).tolist())
size=float(np.linalg.norm((hi-lo)[:2]))
rot=Vector((-0.66,1.,-.89)).to_track_quat('-Z','Y')
for sc in bpy.data.screens:
    for a in sc.areas:
        if a.type!='VIEW_3D':continue
        v=a.spaces.active;v.clip_start=.12;v.clip_end=max(5000.,size*10)
        v.overlay.show_floor=False;v.overlay.show_axis_x=False;v.overlay.show_axis_y=False;v.overlay.show_cursor=False
        v.region_3d.view_rotation=rot;v.region_3d.view_location=origin;v.region_3d.view_distance=size*1.08;v.region_3d.view_perspective='ORTHO'
        v.shading.type='SOLID';v.shading.color_type='MATERIAL';v.shading.show_cavity=True;v.shading.cavity_type='BOTH'
        v.shading.light='STUDIO';v.shading.show_shadows=True;v.shading.show_specular_highlight=False
s.view_settings.view_transform='Standard'
s.render.resolution_x=1600;s.render.resolution_y=1050;s.render.resolution_percentage=100
s.render.image_settings.file_format='PNG'
s.render.engine='CYCLES';s.cycles.samples=12;s.cycles.use_denoising=True
w=bpy.data.worlds.new('柔和天空');s.world=w;w.color=(.76,.81,.88)
if not w.node_tree:w.use_nodes=True
nt=w.node_tree
bg=next((x for x in nt.nodes if x.type=='BACKGROUND'),None)
if bg is None:
    bg=nt.nodes.new('ShaderNodeBackground')
    skyout=nt.nodes.new('ShaderNodeOutputWorld');nt.links.new(bg.outputs['Background'],skyout.inputs['Surface'])
bg.inputs['Color'].default_value=(.83,.9,.99,1.)
bg.inputs['Strength'].default_value=.72
sun=bpy.data.lights.new('日光','SUN');sun.energy=2.1;sun.angle=.12
sun_ob=bpy.data.objects.new('日光',sun);s.collection.objects.link(sun_ob);sun_ob.rotation_euler=(.62,-.42,-.28);sun_ob.hide_viewport=True
cam=bpy.data.cameras.new('全域视角');cam.type='ORTHO';cam.ortho_scale=size*1.35;cam.clip_end=size*6.
ob=bpy.data.objects.new('全域视角',cam);s.collection.objects.link(ob);ob.rotation_euler=rot.to_euler();ob.location=origin+rot@Vector((0.,0.,size*1.7));ob.hide_viewport=True;s.camera=ob
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(here/'model.blend'),compress=True)
print('EXPORTED',md['site'],len(s.objects),len(bpy.data.meshes),flush=True)
