"""Read the actual .blend, hash geometry and labels in stable-ID order, test provenance graph and move-save-reopen."""
import os,sys,json,bpy,numpy as np,hashlib,collections
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R.parent/'blender'),os.environ['P']+'/src']
from rtmodel import FACETS,digest,readmesh
from model_contract import *
p=Path(bpy.data.filepath).resolve();root=p.parent;rt=root/'rt';load=lambda path:json.loads(path.read_text());md=load(rt/'manifest.json');extra={r['id']:r for r in load(root/'display.json')['extras']};trees=load(root/'trees.json');s=bpy.context.scene
require(bpy.app.version[:2]==(5,2) and s['site']==md['site']==root.name and s['radio_hash']==file_hash(rt/'manifest.json'),'binding')
require(not bpy.data.libraries and not any(i.source=='FILE' and not i.packed_file for i in bpy.data.images),'external image or library')
for view in s.view_layers:view.update()
allobj,edit,ev=map(record,s.view_layers);keys=set(md['entities']);require(set(allobj)==set(edit)==set(ev)==keys,'stable ID set changed')
by={o['id']:o for o in md['objects']};bank=np.memmap(rt/'faces.bin',mode='r',dtype=FACETS);cars=set();prototypes=set();errors=[];out={};mdig=hashlib.sha256();loss=0.;coverage=collections.defaultdict(collections.Counter);samples={};counts=collections.Counter();n=0
split=np.load(rt/'topology/split_membership.npz');tt=np.load(rt/'topology/surface.npz')
for key in sorted(keys):
 ob=allobj[key];other=ev[key];m=ob.data;row=md['entities'][key];kind=row['kind'];counts[kind]+=1;require((ob!=edit[key] and edit[key].data==m and edit[key].matrix_world==ob.matrix_world and edit[key].name=="ED_"+key if kind=="vehicle" else ob==edit[key]) and ob!=other and other.data==m and ob['kind']==kind and not ob.hide_render and not ob.hide_viewport,(key,'identity'))
 v=get(m.vertices,'co','<f4',3);f=get(m.loops,'vertex_index','<i4').reshape(-1,3);T=np.asarray(ob.matrix_world,dtype='f4');xyz=v@T[:3,:3].T+T[:3,3];xyz[xyz==0]=0
 require(np.isfinite(xyz).all() and len(f)==len(m.polygons)>0 and np.max(np.abs(np.array(other.matrix_world)-T))<.0008,(key,'bad transform'))
 tags=np.empty(len(f),dtype=FACETS)
 for att,label in LABELS.items():tags[label]=attribute(m,att)
 mdig.update(key.encode()+b'\0'+xyz.tobytes()+f.tobytes()+tags.tobytes());regular_colors(ob,md);evidence_colors(other);hist=np.bincount(tags['evidence'],minlength=4);coverage[kind].update(dict(zip(md['source_labels'],hist.tolist())))
 require(np.all(tags['evidence']<len(md['source_labels']))and np.all(tags['role']<len(md['roles']))and np.all(tags['material']<len(md['material_names'])),(key,'unknown code'))
 if key=='Terrain':
  q=md['terrain'];ok=(digest(xyz)==q['xyz_sha256']and digest(f)==q['tri_sha256']);require(ok,'terrain readback');require(all(np.array_equal(tags[x],tt['groups' if x=='group'else x])for x in tags.dtype.names),'terrain labels');require(np.array_equal(get(m.polygons,'use_smooth',np.bool_),tags['material']!=md['material_names'].index('water')),'land normals');out.update(active_terrain_unique=bool(len({o.data for o in s.objects if o.type=='MESH'and o.get('kind')=='terrain'})==1),terrain_bitwise=ok,land_faces=len(f),sharp_edges=int(attribute(m,'sharp_edge','EDGE','BOOLEAN').sum()) if 'sharp_edge' in m.attributes else 0)
 elif key in extra:
  x=extra[key];q=np.load(x['mesh']);require(np.array_equal(f,q['f'])and abs(xyz-q['v']).max()<.0008 and np.all(tags['evidence']==1)and np.all(tags['material']==md['material_names'].index(x['material'])),(key,'extra mismatch'));require(not x.get('parent') or ob.parent==allobj[x['parent']],(key,'broken attachment'))
 elif kind=='building':
  seen=np.zeros(len(f),'i4')
  for name in row['children']:
   o=by[name];ix=split[name+'_face'] if name!=key else np.arange(len(f));u,g=readmesh(rt/o['mesh']);seen[ix]+=1
   if not np.array_equal(xyz[f[ix]],u[g])or not np.array_equal(tags[ix],bank[o['face_start']:o['face_start']+o['faces']]):errors.append([key,name])
  require(np.all(seen==1),(key,'coverage'))
 elif kind=='canopy' and ob.get('display_template'):
  a=trees['objects'][key];tile=np.load(R/'trees/ready'/(a['prototype']+'.crown.npz'));require(np.array_equal(tile['v'],v) and np.array_equal(tile['f'],f)and np.all(tags['evidence']==1)and np.max(abs(np.array(a['matrix'])-T))<.0008 and xyz[:,2].min()-a['terrain_upper_bound_m']>=a['target_clearance_m']-.0008,(key,'crown readback'));n+=1
 else:
  o=by[key];u,g=readmesh(rt/o['mesh']);err=float(np.max(abs(xyz-u))) if xyz.shape==u.shape else 1e8
  if kind=='trunk'and ob.get('display_stem_extension_m'):
   require(abs(xyz[:,2].min()-u[:,2].min())<.0008 and np.max(abs(xyz[:,:2]-u[:,:2]))<.0008 and abs(xyz[:,2].max()-u[:,2].max()-ob['display_stem_extension_m'])<.0008,(key,'stem extension'))
  else:require(err<.0008,(key,'readback',err));loss=max(loss,err)
  require(np.array_equal(f,g) and np.array_equal(tags,bank[o['face_start']:o['face_start']+o['faces']]),(key,'unchanged part'))
  if kind=='vehicle':cars.add(m);prototypes.add(o['prototype'])
 samples.setdefault(kind,key)
require(n==trees['summary']['replaced']and not errors and len(cars)==len(prototypes),'cold readback mismatch '+str(errors[:5]))
require(out['active_terrain_unique'],'duplicate terrain')
canopies={o.data for o in allobj.values()if o.get('display_template')and o.get('kind')=='canopy'};require(len(canopies)==len(trees['summary']['usage']),'duplicated crown prototype');out['crown_meshes']=len(canopies)
def mesh_proof(groups):
 h=hashlib.sha256();used={}
 for layer in groups:
  require(set(layer)==keys,'stable IDs after editing')
  for tag,o in sorted(layer.items()):
   m=o.data;h.update(json.dumps((tag,o.get('kind'),[slot.material.name for slot in o.material_slots]),ensure_ascii=False).encode())
   if m.name not in used:
    g=hashlib.sha256();g.update(get(m.vertices,'co','<f4',3).tobytes());g.update(get(m.loops,'vertex_index','<i4').tobytes());g.update(get(m.polygons,'material_index','<i4').tobytes())
    for att in LABELS:g.update(attribute(m,att).tobytes())
    used[m.name]=g.digest()
   h.update(used[m.name])
 return h.hexdigest()
first_digest=mesh_proof([allobj,edit,ev]);out['first_digest']=first_digest
# Toggle each source independently, all meshes on the evidence layer share one selector.
bpy.context.window.view_layer=s.view_layers[2];view=bpy.context.view_layer;g=bpy.data.node_groups['R2 · 来源分层开关'];require(all(o.modifiers['R2 provenance'].node_group==g for o in ev.values()),'missing switch')
target=ev['Terrain'];labels=attribute(target.data,'source_code');test={}
for code,t in enumerate(md['source_labels']):
 n0=g.nodes['hide_'+t];require(not n0.boolean,'nondefault switch');n0.boolean=True;view.update();ng=bpy.context.evaluated_depsgraph_get();actual=len(target.evaluated_get(ng).data.polygons);expected=int((labels!=code).sum());test[t]=[actual,expected];require(actual==expected,('switch',t,actual,expected));
 for cat,tag in samples.items():
  obj=ev[tag];expected_n=int(np.count_nonzero(attribute(obj.data,'source_code')!=code));actual_n=len(obj.evaluated_get(ng).data.polygons);require(actual_n==expected_n,('per-kind switch',tag,cat,t,actual_n,expected_n))
 n0.boolean=False
view.update();bpy.context.window.view_layer=s.view_layers[0];s.view_layers[0].update();require(len(labels)==len(ev['Terrain'].data.polygons),'source mutated')
out.update(site=md['site'],version=bpy.app.version_string,entities=len(keys),compared=len(allobj),coverage=coverage,counts=counts,sha=file_hash(p),digest=mdig.hexdigest(),vehicle_prototypes=len(prototypes),vehicle_meshes=len(cars),source_switches=test,missing=[],split_errors=errors,max_unchanged_drift=loss,trees=n)
# Test local moves on one representative per kind, retaining local transforms of all neighbours, including children.
copy=root/'edit-check.blend';require(not copy.exists(),'refuse overwrite')
def positions(obs):return {k:[o.location[:],o.rotation_euler[:],o.scale[:],o.parent.name if o.parent else None,o['kind'],o.data.name]for k,o in obs.items()}
before=positions(allobj)
for key in samples.values():allobj[key].location.x+=.75
s.view_layers[0].update();expected=positions(allobj);require({k for k in before if before[k]!=expected[k]}==set(samples.values()),'move interference')
bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(copy),compress=True,copy=True);bpy.ops.wm.open_mainfile(filepath=str(copy),load_ui=False,use_scripts=False);re=record(bpy.context.scene.view_layers[0]);require(positions(re)==expected,'roundtrip move');require(all(all(a in re[k].data.attributes for a in LABELS) for k in re),'lost labels');groups=list(map(record,bpy.context.scene.view_layers));changed=[tag for tag in sorted(keys)if groups[2][tag].data!=groups[0][tag].data];require(not changed,'source sharing lost');copied=mesh_proof(groups);require(copied==first_digest,'copy geometry/material/label mismatch');out.update(copy_labels_verified=copied==first_digest,copy_digest=copied,provenance_cache_mismatch=changed,switch_probe_ids=samples);copy.unlink()
out.update(motion_roundtrip=True,edit_samples=samples);dump_json(root/'cold.json',out);print('COLD OK',root.name,len(keys),out['digest'],flush=True)
