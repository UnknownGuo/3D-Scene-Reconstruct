"""Change only explicitly registered meshes in a deduplicated first-round display copy."""
import bpy,sys,os,math,hashlib,json,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector
from collections import Counter,defaultdict
R=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(R/'src'),os.environ['P']+'/src',str(R.parent/'blender')]
from rtmodel import FACETS,digest,readmesh
from model_contract import get,attribute,file_hash,record,require,evidence_colors,regular_colors
import trees_fit
here=Path(sys.argv[-1]).resolve();rt=here/'rt';load=lambda p:json.loads(p.read_text());md=load(rt/'manifest.json');lib=load(rt/'materials.json');patch=load(here/'display.json');s=bpy.context.scene
require(s['site']==md['site']==patch['site'],'site mismatch')
require(file_hash(here/'display.json')==md['display_receipt_sha'],'display hash')
s['radio_material_codes']=' | '.join(str(i)+' '+v for i,v in enumerate(md['material_names'])); s['rt_manifest']='//rt/manifest.json';s['edition']='Round 2';s['radio_hash']=file_hash(rt/'manifest.json');s.name=md['title']+' · LoD2.2–2.3 / 02'
full,edit,ev=map(record,s.view_layers)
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
evm=[bpy.data.materials.get('来源 %d · '%k+ev) or make('来源 %d · '%k+ev,lib['evidence_srgb'][ev])for k,ev in enumerate(md['source_labels'])]
def material(code):
    mid=md['material_names'][code//8]
    tier=(code//4)%2
    if code not in regular:
        row=lib['materials'][mid];c=row['srgb']
        if tier and mid in ('concrete','brick'):c='a69481'
        m=make(('屋面 · 'if tier else '')+row['label_zh']+' · '+str(code%4),c,.52 if mid in ('metal','roof_metal')else .0,.17 if mid in ('glass','water') else .34 if mid in ('metal','roof_metal') else .69)
        m['radio_material']='field_'+mid;m['evidence_code']=int(code%4);m['display_only']=True
        if mid=='glass':
            glass=m.node_tree.nodes.get('Principled BSDF');glass.inputs['Transmission Weight'].default_value=.23;glass.inputs['IOR'].default_value=1.5
        regular[code]=m
    return regular[code]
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
    # The optically rectified glazing is now a raised physical assembly. Do not
    # draw the older saw-tooth glass proxy and concrete triangles as a second curb.
    # Retain the RF map, and expose the backing independently in the display data.
    visual=attrs['material'].copy()
    supports=[x for x in patch['extras'] if x['kind']=='mullion' and 'R2_'+x['parent']==key]
    if supports:
        for part in supports:
            ev=part['evidence'];require(part['rt_omit'] and ev['seated'] and ev['agreement']>ev['prior_agreement'],'no grounded superstructure')
            require(any(a['kind']=='skylight' and a.get('parent')==part['parent'] and a.get('rt_omit') and a['evidence']['raw']==ev['raw'] for a in patch['extras']),'detached frame')
        roof=(attrs['role']==md['roles'].index('roof'));metal=md['material_names'].index('roof_metal');b=v[f[roof]].astype('f8');areas=np.linalg.norm(np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]),axis=1)
        require(areas[visual[roof]==metal].sum()>.8*areas.sum(),'no dominant metal field')
        visual[roof]=metal
        m['visual_backing']='inferred continuous metal folded roof; glazing on raised assembly; radio_class holds the projected EM aperture'
        display=m.attributes.new('display_class','INT','FACE');display.data.foreach_set('value',visual.astype('i4'))
    values=visual*8+(attrs['role']==1).astype('u1')*4+attrs['evidence']
    slots=np.flatnonzero(np.bincount(values,minlength=256))
    remap=np.zeros(256,np.int32)
    for i,c in enumerate(slots):
        remap[c]=i;m.materials.append(material(int(c)))
    m.polygons.foreach_set('material_index',remap[values])
    m['evidence_slots']=[int(c%4)for c in slots]
    m['face_labels_sha256']=digest(attrs)
    return m

def source_link(o):
 for slot,c in zip(o.material_slots,o.data['evidence_slots'],strict=True): slot.link='OBJECT';slot.material=evm[int(c)]

def rebind(key,v,f,attrs):
 local,t=matrix_for(v);mesh=mesh_for('R2_'+key,local,f,attrs);o=full[key];q=ev[key];require(o==edit[key] and o.data==q.data,'shared base expected');old=o.data
 for a in (o,q):
  a.data=mesh;a.matrix_world=Matrix(t.tolist());a['version']='R2';a['physical_material']=md['entities'][key]['primary'];a['binding_source']='inferred' if key!='Terrain' else 'per face'
 source_link(q)
 if old.users==0:bpy.data.meshes.remove(old)
 return mesh

def land():
 v,f=readmesh(rt/md['terrain']['file']);z=np.load(rt/'topology/surface.npz');a=np.empty(len(f),FACETS)
 for name in a.dtype.names:a[name]=z['groups'if name=='group'else name]
 m=rebind('Terrain',v,f,a);full['Terrain']['rt_partitions']=json.dumps({x['id']:dict(material=x['material'],faces=x['faces'])for x in md['objects'] if x['kind']=='terrain'},sort_keys=True)
 ev['Terrain']['rt_partitions']=full['Terrain']['rt_partitions'];wet=a['material']==md['material_names'].index('water');m.set_sharp_from_angle(angle=math.radians(30));m.polygons.foreach_set('use_smooth',~wet);m.update();print('LAND',len(v),len(f),'water',wet.sum(),flush=True)
land()

def architecture():
 oldrt=R.parent/'candidate_v2'/md['site']/'rt';table={x['id']:x for x in load(oldrt/'manifest.json')['objects']};bank=np.memmap(oldrt/'faces.bin',mode='r',dtype=FACETS);groups=defaultdict(list)
 for x in patch['assignments']:groups[x['id']].append(x)
 for k,chosen in groups.items():
  o=table[k];v,f=readmesh(oldrt/o['mesh']);a=bank[o['face_start']:o['face_start']+len(f)].copy();require(np.array_equal(get(full[k].data.loops,'vertex_index',np.int32).reshape(-1,3),f),'face drift '+k)
  for x in chosen:a['material'][x['faces']]=md['material_names'].index(x['material'])
  mesh=rebind(k,v,f,a);full[k]['material_regions']=json.dumps({md['material_names'][i]:int(n) for i,n in Counter(a['material']).items()},sort_keys=True);full[k]['material_evidence']='inferred, see display.json'
architecture()
by_layer=list(s.collection.children);decor={};solid_boxes=[]
def bucket(group,kind):
 key=(group,kind)
 if key not in decor:
  c=bpy.data.collections.new(('03' if group==3 else '00')+' · inferred / '+kind);by_layer[group].children.link(c);decor[key]=c
 return decor[key]
for x in patch['extras']:
 p=Path(x['mesh']);require(file_hash(p)==x['mesh_sha'],'mesh mutation');z=np.load(p);v=np.array(z['v'],dtype='f4');f=np.array(z['f'],dtype='i4');tag=x['id'];kind=x['kind'];mat=x['material'];a=np.zeros(len(f),FACETS);a['group']=1;a['material']=md['material_names'].index(mat);a['evidence']=1;a['role']=md['roles'].index(kind) if kind in md['roles'] else 0
 local,t=matrix_for(v);mesh=mesh_for('R2_'+tag,local,f,a);require(tag not in s.objects,'duplicate extra');
 if kind=='water_tone':
  col='748f53' if x['evidence']['hypothesis']=='floating_vegetation'else '9c8959'
  tone=make('水面色区 · 多视纹理候选，非水深 '+tag,col,.0,.27);tone['radio_material']='field_water';tone['evidence_code']=1;mesh.materials[0]=tone
 else:solid_boxes.append([v.min(0),v.max(0)])
 for domain,prefix in [(0,''),(3,'EV_')]:
  ob=bpy.data.objects.new(prefix+tag,mesh);bucket(domain,kind).objects.link(ob);ob.matrix_world=Matrix(t.tolist());ob['stable_id']=tag;ob['entity_id']=tag;ob['kind']=kind;ob['source_role']=domain;ob['geom_source']='inferred';ob['physical_material']=mat;ob['version']='R2';ob['origin_sha']=x['mesh_sha'];ob['radio_scope']='display_only' if x.get('rt_omit')else 'envelope' if x.get('rt_mesh')else 'same';ob['inference']=json.dumps(x['evidence'],ensure_ascii=False,sort_keys=True)[:1400]
  if domain:source_link(ob)
  if x.get('parent'):
   parent=s.objects[prefix+x['parent']];ob.parent=parent;ob.matrix_parent_inverse=parent.matrix_world.inverted()
for view in s.view_layers:view.update()
info=trees_fit.replace(s,md,here,R,solid_boxes)
# Provenance layer only: globally shared non-destructive face filter; no terrain cloning.
def switches():
 g=bpy.data.node_groups.new('R2 · 来源分层开关','GeometryNodeTree');nodes=g.nodes;link=g.links.new
 g.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry');g.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
 def node(kind,x,y):
  n=nodes.new(kind);n.location=(x,y);return n
 a=node('NodeGroupInput',-700,300);b=node('NodeGroupOutput',900,300);attr=node('GeometryNodeInputNamedAttribute',-1250,0);attr.data_type='INT';attr.inputs['Name'].default_value='source_code';geo=a.outputs[0]
 for i,src in enumerate(md['source_labels']):
  x=i*380-640;c=node('FunctionNodeCompare',x,-170);c.data_type='INT';c.operation='EQUAL';link(attr.outputs['Attribute'],c.inputs['A']);c.inputs['B'].default_value=i
  v=node('FunctionNodeInputBool',x,-490);v.boolean=False;v.name='hide_'+src;v.label='隐藏 '+src
  both=node('FunctionNodeBooleanMath',x+160,-150);both.operation='AND';link(c.outputs[0],both.inputs[0]);link(v.outputs[0],both.inputs[1]);d=node('GeometryNodeDeleteGeometry',x+190,300);d.domain='FACE';link(geo,d.inputs['Geometry']);link(both.outputs[0],d.inputs['Selection']);geo=d.outputs[0]
 link(geo,b.inputs[0]);
 for o in record(s.view_layers[2]).values():o.modifiers.new('R2 provenance','NODES').node_group=g
 for source in [*md['source_labels'],'reset']:
  text=bpy.data.texts.new('来源开关 · '+source+'.py');text.write("import bpy\nbpy.context.window.view_layer=bpy.context.scene.view_layers[2]\ng=bpy.data.node_groups['R2 · 来源分层开关']\n"+("for n in g.nodes:\n if n.name.startswith('hide_'): n.boolean=False\n"if source=='reset' else "n=g.nodes['hide_"+source+"'];n.boolean=not n.boolean\n"))
switches()
s['crown_shapes']=json.dumps(info['usage']);s['engineering_status']='本轮候选，材料、模具及补全均为推断；详情见本地核查报告。'
bpy.data.texts['00 阅读说明.txt'].write('\n第二轮：新增部件在 inferred 分组；03 来源层共享一个来源分层开关。文本编辑器选 来源开关 · observed.py / inferred.py 手动运行切换，reset 恢复。默认不执行。对象改形前如为实例请先设单用户。RT 保留焊接对照，分材与展示几何分流，勿视作现场测量。\n树冠：Poly Haven CC0，按外廓拟合，非树种鉴定。')
s.view_layers[0].update();bpy.context.window.view_layer=s.view_layers[0];require(set(record(s.view_layers[0]))==set(md['entities']),'entity ID set');bpy.context.preferences.filepaths.save_version=0;require(not (here/'model.blend').exists(),'refuse overwrite');bpy.ops.wm.save_as_mainfile(filepath=str(here/'model.blend'),compress=True);print('SAVED',md['site'],len(s.objects),flush=True)