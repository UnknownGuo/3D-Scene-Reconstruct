"""Run with --factory-startup -b --disable-autoexec. Only write scenes inside a run directory."""
import bpy,sys,json,os,math,hashlib
from pathlib import Path
from mathutils import Matrix,Vector
D=bpy.data;C=bpy.context
dst=Path(sys.argv[-1]).resolve()
def load(f):return json.loads((dst/f).read_text())
meta=load('source.json');result=load('assembly.json');bid=meta['bid']
path=Path(os.environ['L'])/'batch'/meta['site']/'model.blend'
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(path)==meta['blend']
bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
sc=C.scene;C.preferences.filepaths.save_version=0
host=[D.objects[bid+'.roof'],D.objects[bid+'.wall']]
baseline={o.name for o in sc.objects}
def col(name,parent):
    a=D.collections.new(name);parent.children.link(a);return a
root=col('LoD3 · 推断构件 · inferred',sc.collection)
off=col('LoD3 · 未采纳 · review',sc.collection)
colors=dict(enamel='E8EBEC',steel='8FA0A6',aluminium='D8DFDC',tube='20405D',dark='323F4D',brass='C79352',pv='17375A',grid='496781',glass='32657E',metal='BBC5BE',wood='896C54')
def linear(c):return tuple(((int(c[i:i+2],16)/255+.055)/1.055)**2.4 for i in (0,2,4))+(1.,)
mats={}
for k,h in colors.items():
    m=D.materials.new('LoD3 · '+k);m.diffuse_color=linear(h);m.use_nodes=True
    n=m.node_tree.nodes.get('Principled BSDF')
    if n:
        n.inputs['Base Color'].default_value=linear(h)
        n.inputs['Roughness'].default_value=.26 if k in ['tube','pv','glass'] else .54
        n.inputs['Metallic'].default_value=.32 if k in ['steel','aluminium','metal'] else .05
    mats[k]=m
def primitive(k,p,group):
    if p['shape']=='box':xy=[(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    else:xy=[(.5*math.cos(i*math.pi/12),.5*math.sin(i*math.pi/12)) for i in range(24)]
    a,b,c=p['size'];vertices=[(x*a,y*b,z*c)for z in [-.5,.5] for x,y in xy];n=len(xy)
    faces=[tuple(reversed(range(n))),tuple(range(n,n*2))]+[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]
    mesh=D.meshes.new(k);mesh.from_pydata(vertices,[],faces);mesh.update()
    assert not mesh.validate()
    mesh.materials.append(mats[p['mat']]);ob=D.objects.new(k,mesh);group.objects.link(ob)
    if p['shape']=='cylinder':
        for f in list(mesh.polygons)[2:]:f.use_smooth=True
    return ob
for item in result['objects']:
    k=bid+'_'+item['id']+'_'+item['kind'];parent=col(k,root if item['active']else off)
    base=Vector(item['parts'][0]['pos'])
    empty=D.objects.new(k,None);empty.location=base;empty.empty_display_type='PLAIN_AXES';empty.empty_display_size=.16
    parent.objects.link(empty);empty['parent_id']=bid;empty['lod3_id']=item['id'];empty['kind']=item['kind']
    empty['evidence']=json.dumps(item['evidence'],ensure_ascii=False);empty['source']='inferred';empty['review']=json.dumps(item['review'])
    empty['state']=item['state'];empty['not_surveyed']=True
    for i,p in enumerate(item['parts']):
        obj=primitive(k+'_'+p['name']+'_%03d'%i,p,parent)
        obj.parent=empty;obj.location=Vector(p['pos'])-base;obj.rotation_mode='QUATERNION'
        obj.rotation_quaternion=Matrix(p['rotation']).to_quaternion()
        obj['source']='inferred';obj['basis']=p['basis'];obj['role']=p['name'];obj['lod3_id']=item['id'];obj['parent_id']=bid
        obj['part_index']=i;obj['em_eligible']=False
for i,vl in enumerate(sc.view_layers):
    vl.layer_collection.children[root.name].exclude=i!=0
    vl.layer_collection.children[off.name].exclude=True
C.window.view_layer=sc.view_layers[0];C.view_layer.update()
sc['lod3_building']=bid;sc['lod3_development']=True
sc['lod3_baseline_sha']=meta['blend']
txt=D.texts.new('LoD3 · 阅读说明')
txt.write('开发候选 · 米制 · 不含正式验收。每个 E 编号可独立隐藏，选中对应空物体可移动整组，子件为独立网格。推断集合关闭后恢复原显示几何。未采纳集合默认排除。新增外窗相对窗框内退，宿主墙未贯通。材料仅供辨识。\\n'.replace('\\n','\n'))
txt.write(json.dumps(result,ensure_ascii=False,indent=1))
def focus():
    pts=[o.matrix_world@Vector(c)for o in host for c in o.bound_box]
    low=Vector(map(min,zip(*pts)));high=Vector(map(max,zip(*pts)))
    for screen in D.screens:
        for a in screen.areas:
            if a.type=='VIEW_3D':
                sp=a.spaces.active;rv=sp.region_3d;rv.view_location=(low+high)/2;rv.view_distance=(high-low).length*1.01;rv.view_perspective='ORTHO'
                rv.view_rotation=Vector((.27,.64,.92)).to_track_quat('Z','Y')
                sp.overlay.show_overlays=False;sp.shading.type='SOLID';sp.shading.color_type='MATERIAL';sp.shading.show_cavity=True
def save(name):
    C.view_layer.update();focus()
    assert 'FINISHED' in bpy.ops.wm.save_as_mainfile(filepath=str(dst/name),check_existing=False,compress=True,relative_remap=False)
save('Context.blend')
for vl in list(sc.view_layers)[1:]:sc.view_layers.remove(vl)
for name in baseline-{o.name for o in host}:D.objects.remove(D.objects[name],do_unlink=True)
for coll in list(sc.collection.children):
    if coll not in [root,off] and len(coll.all_objects)==0:D.collections.remove(coll)
save('Building.blend')
print('CREATED',bid,len(sc.objects),flush=True)
