"""Self-contained editable single buildings and registered site scenes with two independent views."""
import sys,os
sys.path.insert(0,os.path.join(os.environ['V4'],'src'))
from bcommon4 import *
COLORS=dict(concrete='C7BCA9',enamel='E8EBEC',steel='8FA0A6',aluminium='D8DFDC',tube='20405D',dark='323F4D',brass='C79352',pv='17375A',grid='496781',glass='32657E',metal='BBC5BE',wood='896C54')
def linear(c):return tuple(((int(c[i:i+2],16)/255+.055)/1.055)**2.4 for i in (0,2,4))+(1.,)
def paints():
    mats={}
    for name,h in COLORS.items():
        m=B.materials.new('LoD3 · '+name);m.diffuse_color=linear(h);m.use_nodes=True
        n=m.node_tree.nodes.get('Principled BSDF')
        if n:
            n.inputs['Base Color'].default_value=linear(h)
            n.inputs['Roughness'].default_value=.26 if name in ['tube','pv','glass'] else .54
            n.inputs['Metallic'].default_value=.32 if name in ['steel','aluminium','metal'] else .05
        mats[name]=m
    return mats
def group(parent,n):
    c=B.collections.new(n);parent.children.link(c);return c
def mesh(name,v,f):
    m=B.meshes.new(name)
    m.from_pydata(np.asarray(v).tolist(),[],f);m.update()
    need(not m.validate(),name+' required correction')
    return m
def surface_copy(obname,host,component,change,collection):
    proto=B.objects[obname]
    ob=proto.copy()
    ob.name='V4.'+obname
    if change:
        split=int(host['wall_count'])
        section=slice(0,split) if component=='wall'else slice(split,None)
        ids=host['f'][section];mats=host['mat'][section]
        idx,f=np.unique(ids.ravel(),return_inverse=True);v=host['v'][idx]
        M=np.linalg.inv(np.asarray(proto.matrix_world))
        m=mesh(ob.name,v@M[:3,:3].T+M[:3,3],f.reshape(-1,3).tolist())
        for mat in proto.data.materials:m.materials.append(mat)
        need(mats.min()>=0 and mats.max()<len(m.materials),'unrecognized base mat')
        m.polygons.foreach_set('material_index',np.ascontiguousarray(mats,dtype='i'))
        ob.data=m;ob['source']='inferred';ob['v4_edit']='apertures'if component=='wall'else'terrace'
    else:ob.data=proto.data.copy()
    ob['v4_host']=obname;ob['baseline_unchanged']=not change
    collection.objects.link(ob);ob.hide_viewport=False
    return ob
def insert(root,paints,k,m,h):
    scene,bid=k.split('/')
    g=group(root,bid+' · '+('保留基线'if not m['group_count']else str(m['group_count'])+' 组'))
    host=group(g,bid+' · 显示外壳')
    for part,changed in [('wall',bool(m['cuts'])),('roof',bool(m['deck']))]:
        o=surface_copy(bid+'.'+part,h,part,changed,host)
        o['v4_primary']=True;o['em_eligible']=False
    sections={}
    for o in m['objects']:
        if not o['active']:continue
        name=bid+'_'+o['id']+'_'+o['kind']
        label=o['kind']
        if label not in sections:sections[label]=group(g,bid+' · '+label)
        cc=group(sections[label],name)
        p0=Vector(o['parts'][0]['pos'])
        owner=B.objects.new(name,None);owner.location=p0;owner.empty_display_type='PLAIN_AXES';owner.empty_display_size=.15
        owner['parent_id']=bid;owner['lod3_id']=o['id'];owner['kind']=label;owner['source']='inferred'
        owner['status']=o['state'];owner['em_eligible']=False
        owner['evidence']=json.dumps(serialized(k,o),ensure_ascii=False,separators=(',',':'))
        cc.objects.link(owner)
        for i,p in enumerate(o['parts']):
            n=name+'_%03d_'%i+p['name'];v,f=exact(p)
            data=mesh(n,v,f)
            data.materials.append(paints[p['mat']])
            if p['shape']=='cylinder':
                for face in list(data.polygons)[2:]:face.use_smooth=True
            part=B.objects.new(n,data)
            part.parent=owner;part.location=Vector(p['pos'])-p0
            part.rotation_mode='QUATERNION';part.rotation_quaternion=Matrix(p['rotation']).to_quaternion()
            part['role']=p['name'];part['basis']=p['basis'];part['source']='inferred';part['material_label']=p['mat']
            part['lod3_id']=o['id'];part['parent_id']=bid;part['part_index']=i;part['em_eligible']=False
            cc.objects.link(part)
    return g
def focus(pts,direction):
    low=Vector(np.min(pts,axis=0));high=Vector(np.max(pts,axis=0))
    for screen in B.screens:
        for area in screen.areas:
            if area.type!='VIEW_3D':continue
            sp=area.spaces.active;rv=sp.region_3d
            rv.view_location=(low+high)*.5;rv.view_distance=(high-low).length*1.04
            rv.view_rotation=Vector(direction).to_track_quat('Z','Y');rv.view_perspective='ORTHO'
            sp.overlay.show_overlays=False;sp.shading.type='SOLID';sp.shading.color_type='MATERIAL'
            sp.shading.show_cavity=True;sp.shading.cavity_type='BOTH';sp.clip_end=5000
def angle(m):
    for typ in ('solar_thermal','window','door','shutter'):
        for o in m['objects']:
            if o['kind']!=typ or not o['active']:continue
            if typ=='solar_thermal':
                sill=next((p for p in o['parts']if p['name']=='collector_sill'),None)
                if not sill:continue
                d=np.array(sill['pos'])[:2]-o['parts'][0]['pos'][:2]
            else:d=np.array(o['evidence']['plane_normal'])[:2]
            d=d/max(1.e-6,np.linalg.norm(d))
            return (d[0]+.54*d[1],d[1]-.54*d[0],.93 if typ=='solar_thermal'else .60)
    return (.47,-1.,1.14)
def save(path,sc,site,keys,pts,direction,lock):
    C.window.scene=sc;C.window.view_layer=sc.view_layers[0]
    sc.unit_settings.system='METRIC';sc.unit_settings.scale_length=1.
    sc['lod3_site']=site;sc['lod3_buildings']=json.dumps(keys,ensure_ascii=False)
    sc['formal']=False;sc['registered_source_sha']=cohort['sites'][site]['blend']
    sc['decision_sha']=lock
    txt=B.texts.new('LoD3 · 阅读说明')
    txt.write('离线开发候选，单位为米。原始项目保持不变。\n场景选择器可在 01 构件候选、02 原始基线之间切换。当前显示外壳来自墙面及屋面。仅在可验证的位置改孔或改动露台，其他窗框作为外接件。\n按建筑、类别和组编号组织。移动组的空物体可移动整件设备，子件是可独立编辑的网格。空物体的 evidence 保存观测编号和推断依据。inferred 表示几何推断，image_fit 表示用图像定位或定尺，prior 表示细部先验，二者都不等同于实测。颜色用于区分零件，不提供材质实测值。\n无可采纳构件的建筑保持原外壳。未入选提案保存在同一批的 assembly.json。模型不等同于完整的室内外通孔、材质或结构工程模型，未经过正式验收。')
    C.view_layer.update();focus(pts,direction)
    path.parent.mkdir(exist_ok=True,parents=True)
    C.preferences.filepaths.save_version=0
    need(str(path.resolve()).startswith(str(root)+'/'),'write outside run')
    tmp=path.with_name(path.stem+'.pending.blend')
    code=bpy.ops.wm.save_as_mainfile(filepath=str(tmp),compress=True,check_existing=False,relative_remap=False)
    need('FINISHED'in code and tmp.exists(),'save failed')
    tmp.replace(path);print('SAVED',path.relative_to(root),len(sc.objects),flush=True)
    archive(path.with_suffix('.receipt.json'),dict(file=path.name,sha=digest(path),lock=lock,objects=len(sc.objects)))
def completed(path,lock):
    f=path.with_suffix('.receipt.json')
    if path.exists()and f.exists():
        a=parse(f);return a['lock']==lock and digest(path)==a['sha']
    return False
def individual(loc,seal,k,identity):
    scene,bid=k.split('/');dest=loc/k/'Building.blend'
    if completed(dest,identity):return
    m,h=spec(loc,seal,k)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=C.scene;sc.name=NEW
    ref=B.scenes.new(OLD)
    ref.unit_settings.system='METRIC';ref.unit_settings.scale_length=1.
    wanted=[bid+'.wall',bid+'.roof']
    with B.libraries.load(str(input_file(scene)),link=False)as (s,t):t.objects=wanted.copy()
    for obj in t.objects:
        need(obj is not None and obj.parent is None,'unexpected host')
        ref.collection.objects.link(obj)
    ref.view_layers[0].update()
    insert(sc.collection,paints(),k,m,h)
    pts=h['v'][np.unique(h['f'])]
    save(dest,sc,scene,[k],pts,angle(m),identity)
def context(loc,seal,site,keys,identity):
    dest=loc/site/'Scene.blend'
    if completed(dest,identity):return
    open_blend(input_file(site))
    old=C.scene;old.name=OLD
    sc=B.scenes.new(NEW);sc.world=old.world
    context=group(sc.collection,'00 · 场景环境')
    base_names={k.split('/')[1]+'.'+p for k in keys for p in ('roof','wall')}
    before=views(old);need(base_names<=before,'target originally hidden '+str(base_names-before))
    for name in sorted(before-base_names):context.objects.link(B.objects[name])
    instances=group(sc.collection,'01 · 建筑构件精修')
    palette=paints();bounds=[]
    for k in keys:
        m,h=spec(loc,seal,k);insert(instances,palette,k,m,h)
        v=h['v'][np.unique(h['f'])];bounds.extend([np.min(v,axis=0),np.max(v,axis=0)])
    save(dest,sc,site,keys,np.array(bounds),(.36,-.83,1.18),identity)
def process():
    mode,loc,seal,keys=rootargs()
    final=digest(loc/'locked.json')if seal else None
    for site in sorted({k.split('/')[0]for k in keys}):
        need(digest(input_file(site))==cohort['sites'][site]['blend'],'source drift')
        entries=[k for k in keys if k.split('/')[0]==site]
        if 'scene'not in mode:
            for k in entries:
                individual(loc,seal,k,final or digest(loc/k/'plan.json'))
        if 'single'not in mode:
            if seal:need(set(entries)=={k for k in seal['keys']if k.split('/')[0]==site},'scene subset')
            context(loc,seal,site,entries,final or 'sample')
    print('EXPORTED',mode,len(keys))
if __name__=='__main__':process()
