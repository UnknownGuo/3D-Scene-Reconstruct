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
 path=X/'vision/water.json';w=load(path);rows=w['rows'];digest=H(path);ev=bpy.data.materials['来源 1 · inferred'];pairs=[next(x for x in s.view_layers[i].objects if x.get('kind')=='water_tone')for i in (0,2)];groups=[]
 photo=X/'private/initial/complement';reread=load(photo/'morphology.json');role={x['request']['id']:x for x in reread};records={r['id']:r for r in load(photo/'records.json')};old={r['id']:r for r in load(photo.parent/'survey/records.json')};assert set(role)==set(records)
 for k,r in records.items():
  assert r['xyz']==old[k]['xyz'] and len({z['sensor']for z in old[k]['images']+r['images']})==6;assert H(photo/r['file'])==r['sha256']==role[k]['request']['photos'][0]['sha256'];assert role[k]['exit']==0 and role[k]['model_line']=='gpt-6.2-sol'
 for i,seed in enumerate(pairs):
  col=bpy.data.collections.new(('03' if i else '00')+' · 水面植被样点 · 推断，非范围');seed.users_collection[0].children.link(col);groups.append(col)
 for x in s.objects:
  if x.get('kind')=='water_tone':
   x['spectral_only']=True;x['sample_decision']=rows[x['stable_id']]['decision'];x['evidence_index']=digest;x['d5_inference']=x.get('inference','');x['inference']='底色只表明光谱差异，判读只对中心采样有效。';x['version']='R3'
 mat=pairs[0].data.materials[0].copy();mat.name='浮叶或水草 · 推断样点 · 非物种或边界';c=(.135,.259,.059,1.);mat.diffuse_color=c;next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color'].default_value=c
 for k,v in rows.items():
  if not v['place_layer']:continue
  tag='plant_'+k;x,y,h=v['xyz'];ring=[(a-x,b-y,0.)for a,b in v['footprint_xy']];m=bpy.data.meshes.new('R3_'+tag);m.from_pydata(ring,[],[list(range(len(ring)))]);m.update();assert m.polygons[0].normal.z>.99;m.materials.append(mat);m['evidence_slots']=[1];m.attributes.new('source_code','INT','FACE').data[0].value=1
  for j,cg in enumerate(groups):
   ob=bpy.data.objects.new(('EV_' if j else '')+tag,m);cg.objects.link(ob);ob.location=(x,y,h+v['offset']);ob['stable_id']=tag;ob['entity_id']=tag;ob['kind']='plant_sample';ob['geom_source']='inferred';ob['version']='R3';ob['physical_material']='not_assigned';ob['radio_scope']='omitted';ob['origin_sha']=digest;ob['evidence_key']=v['single_ticket'];ob['scope']='水草或浮叶采样标记，非植被范围、物种、实体柱或实测高程'
   ob['source_role']=3 if j else 0;ob['morph_candidate']=role[k]['answer'];ob['morph_ticket']=role[k]['key'];ob['photo_scope']='3+3 distinct modeling photos; same estimator; sample evidence only; no species.'
   if j:
    ob.material_slots[0].link='OBJECT';ob.material_slots[0].material=ev;ob.modifiers.new('R3 provenance','NODES').node_group=bpy.data.node_groups['R2 · 来源分层开关']
 return sum(q['place_layer']for q in rows.values())
def bind(s,folder):
 site=s['site'];n=field(s,site,folder);samples=water(s) if any(ob.get('kind')=='water_tone' for ob in s.objects)else 0;print('DISPLAY',site,n,samples,flush=True)
def keep(s,d):
 d.mkdir(parents=True,exist_ok=True);p=d/'model.blend';assert not p.exists();bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True);print('SAVED',s['site'],p.stat().st_size,H(p),flush=True)
if __name__=='__main__':
 s=bpy.context.scene;site=s['site'];folder,dest=sys.argv[sys.argv.index('--')+1:][:2];assert H(bpy.data.filepath)==load(X/folder/site/'metrics.json')['model'];bind(s,folder);keep(s,X/dest/site)
