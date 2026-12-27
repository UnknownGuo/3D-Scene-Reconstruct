"""Rebind a separate developmental display, including the linked evidence mesh."""
from pathlib import Path
import json,sys,hashlib,bpy,numpy as np,os
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_text())
X=Path(__file__).resolve().parents[1];B=X.parent/'round2'
def field(s,site,folder):
 d=X/folder/site;t=np.load(d/'interp.npz');z=load(d/'metrics.json');assert H(d/'interp.npz')==z['sha'] and z['field']['sha']==H(d/'field.png')
 o=s.objects['Terrain'];q=s.objects['EV_Terrain'];m=o.data;assert q.data==m;vl=bpy.context.window.view_layer;bpy.context.window.view_layer=s.view_layers[2];bpy.context.view_layer.update();bpy.context.window.view_layer=vl;bpy.context.view_layer.update();assert np.array_equal(np.array(o.matrix_world),np.array(q.matrix_world)) and np.array_equal(np.array(o.matrix_world)[:3,:3],np.eye(3));center=np.asarray(o.location,'f4')
 raw=np.empty(len(m.vertices)*3,'f4');m.vertices.foreach_get('co',raw);old=raw.reshape(-1,3)+center;assert hashlib.sha256(old.tobytes()).hexdigest()==str(t['source'])
 ix=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',ix);assert hashlib.sha256(ix.tobytes()).hexdigest()==str(t['faces']);v=t['v'];changed=t['moved'];wet=t['vertical'];local=v-center;assert np.array_equal(local+center,v);m.vertices.foreach_set('co',local.ravel());m.name='R3_Terrain'
 m.attributes.new('inferred_surface','BOOLEAN','FACE').data.foreach_set('value',changed);code=np.empty(len(m.polygons),'i4');m.attributes['source_code'].data.foreach_get('value',code);code[changed&(code==0)]=1;m.attributes['source_code'].data.foreach_set('value',code)
 index=np.empty(len(code),'i4');m.polygons.foreach_get('material_index',index);original=index.copy();ev=list(m['evidence_slots']);pal=list(m.materials);em=bpy.data.materials['来源 1 · inferred']
 for j,mat in enumerate(pal):
  if ev[j]!=0:continue
  change=(original==j)&changed
  if not change.any():continue
  dst=next((k for k,tone in enumerate(pal)if tone.get('radio_material')==mat.get('radio_material')and ev[k]==1),None)
  if dst is None:
   dst=len(m.materials);clone=mat.copy();clone['evidence_code']=1;clone.name='插值地表 · '+mat.name;m.materials.append(clone);ev.append(1);q.material_slots[dst].link='OBJECT';q.material_slots[dst].material=em
  index[change]=dst
 # Retain D5 concrete albedo on vertical retaining faces tied to hard support, including their incident riser ring.
 # Plan-view colours are valid for shoulders, not for the exposed shaft of a structural wall.
 faces=ix.reshape(-1,3);locked=np.any(t['fixed'][faces],axis=1)&wet;protected=np.zeros(len(v),bool);protected[faces[locked]]=True;rigid=wet&np.any(protected[faces],axis=1)
 for j,mat in enumerate(list(m.materials)):
  if mat.get('radio_material')!='field_concrete':continue
  hit=rigid&(index==j)
  if not hit.any():continue
  dst=len(m.materials);clone=mat.copy();clone.name='保留竖面 · '+mat.name;clone['retaining']=True;m.materials.append(clone);ev.append(ev[j]);q.material_slots[dst].link='OBJECT';q.material_slots[dst].material=q.material_slots[j].material;index[hit]=dst
 m['protected_riser_count']=int(rigid.sum())
 m.polygons.foreach_set('material_index',index);m['evidence_slots']=ev;assert np.array_equal(np.array(ev)[index],code)
 m['baseline_attribute_digest']=m['face_labels_sha256'];del m['face_labels_sha256'];m['r3_sources_sha256']=hashlib.sha256(code.tobytes()).hexdigest()
 for ob in (o,q):ob['origin_sha']=z['sha'];ob['version']='R3';ob['binding_source']='inferred_surface 可查修改面，radio_class 仅为旧址索引';ob['radio_scope']='display_only'
 pic=bpy.data.images.load(str(d/'field.png'),check_existing=False);pic.name='SURFACE_R3';pic.pack();pic.filepath_raw='//SURFACE_R3.png'
 lo,hi=np.split(t['bounds'],2);uv=((v[:,:2]-lo)/(hi-lo)).astype('f4');assert uv.min()>=-.00001 and uv.max()<=1.00001
 layer=m.uv_layers.new(name='cover',do_init=False);layer.uv.foreach_set('vector',np.ascontiguousarray(uv[ix]).ravel())
 for k,mat in enumerate(list(m.materials)):
  if mat.get('retaining') or mat.get('radio_material') in ('field_water','field_stone'):continue
  # Material colours for other objects must not change.
  mat=mat.copy();mat.name='地表插值 · '+mat.name;m.materials[k]=mat
  nodes=mat.node_tree.nodes;link=mat.node_tree.links;img=nodes.new('ShaderNodeTexImage');img.image=pic;img.interpolation='Linear';img.extension='EXTEND';img.location=(-600,200);bsdf=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');link.new(img.outputs['Color'],bsdf.inputs['Base Color']);nodes.active=img;mat['inferred_colour']=True
 m.update();s['display_inferred_surface']='R3';s['surface_sha256']=z['sha'];s['display_source']=folder;s['base_rt_hash']=s.get('radio_hash','');s['rt_manifest']='';s['radio_hash']='';s['edition']='Round 3 | visual trial';s['engineering_status']='显示试验，非配套仿真包。地表插值与视觉判读为推断，物理材质保留历史索引。';s.name=s.name.split(' / ')[0]+' / R3'
 for screen in bpy.data.screens:
  for a in screen.areas:
   if a.type=='VIEW_3D' and a.spaces.active.shading.type=='SOLID':a.spaces.active.shading.color_type='TEXTURE'
 return int(changed.sum())
def water(s):
 path=X/'vision/zones.json';rule=load(path);waterpath=X/'vision/water.json';assert H(waterpath)==rule['old'];old=load(waterpath);digest=H(path);ev=bpy.data.materials['来源 1 · inferred'];pairs=[next(x for x in s.view_layers[i].objects if x.get('kind')=='water_tone')for i in (0,2)];groups=[]
 assert H(X/'private/slabs/bound.json')==rule['bound'] and H(X/'private/slabs/records.json')==rule['registry']
 for i,seed in enumerate(pairs):
  col=bpy.data.collections.new(('03' if i else '00')+' · 水面植被分区 · 推断');seed.users_collection[0].children.link(col);groups.append(col)
 for x in s.objects:
  if x.get('kind')=='water_tone':
   x['spectral_only']=True;x['sample_decision']=old['rows'][x['stable_id']]['decision'];x['evidence_index']=H(waterpath);x['d5_inference']=x.get('inference','');x['inference']='底色只表明光谱差异。附加分区来自同一水面两组三视判读，形态非定种。';x['version']='R3'
 colors={'leaf':('浮叶簇',(.245,.348,.061,1.)),'tuft':('细枝水草',(.121,.236,.068,1.)),'plant':('水生植被待分',(.18,.245,.095,1.))};mats={}
 for t in rule['groups']:
  k=t['kind'];tag=t['id'];label,c=colors[k]
  if k not in mats:
   mat=pairs[0].data.materials[0].copy();mat.name='推断水面分区 · '+label;mat.diffuse_color=c;mat['display_only']=True;next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'].default_value=c;mats[k]=mat
  m=bpy.data.meshes.new('R3_'+tag);m.from_pydata([(x,y,0.)for x,y in t['xy']],[],t['tri']);m.update();assert all(p.normal.z>.99 for p in m.polygons);m.materials.append(mats[k]);m['evidence_slots']=[1];m.attributes.new('source_code','INT','FACE').data.foreach_set('value',np.ones(len(m.polygons),'i4'))
  for j,cg in enumerate(groups):
   ob=bpy.data.objects.new(('EV_' if j else '')+tag,m);cg.objects.link(ob);ob.location=tuple(t['anchor']);ob['stable_id']=tag;ob['entity_id']=tag;ob['kind']='water_patch';ob['geom_source']='inferred';ob['version']='R3';ob['physical_material']='not_assigned';ob['radio_scope']='omitted';ob['origin_sha']=digest;ob['morphology']=k;ob['cells']=json.dumps(t['rc']);ob['cell_count']=len(t['rc']);ob['scope']='两组三视共同判定 · 水面植被分区示意，非物种与测量边界';ob['source_role']=3 if j else 0
   if j:
    ob.material_slots[0].link='OBJECT';ob.material_slots[0].material=ev;ob.modifiers.new('R3 provenance','NODES').node_group=bpy.data.node_groups['R2 · 来源分层开关']
 s['water_overlay_cells']=rule['drawn'];s['water_overlay_evidence']=digest;return len(rule['groups'])
def bind(s,folder):
 site=s['site'];n=field(s,site,folder);samples=water(s) if any(ob.get('kind')=='water_tone' for ob in s.objects)else 0;print('DISPLAY',site,n,samples,flush=True)
def keep(s,d):
 d.mkdir(parents=True,exist_ok=True);p=d/'model.blend';assert not p.exists();bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True);print('SAVED',s['site'],p.stat().st_size,H(p),flush=True)
if __name__=='__main__':
 s=bpy.context.scene;site=s['site'];folder,dest=sys.argv[sys.argv.index('--')+1:][:2];assert H(bpy.data.filepath)==load(X/folder/site/'metrics.json')['model'];bind(s,folder);keep(s,X/dest/site)
