"""Frozen welded input -> disjoint material partitions. No changes to the original releases."""
from pathlib import Path
import numpy as np, sys, os, json, shutil, collections,re
from core import load, save, req, sha, P
from rtmodel import FACETS,digest,stats_of_area,derive,storemesh,readmesh,emit_xml,validate_xml
from fork_ground import evidence
X=Path(__file__).resolve().parents[1];R=X.parent/'round2'

def materials(src):
 lib=load(src/'materials.json');tbl=load(R/'audit/itu.json');req(tbl['hz']==lib['reference_frequency_hz'],'inconsistent ITU reference frequency')
 import copy
 sets=lib['materials'];sets['glass']=copy.deepcopy(sets['concrete']);sets['glass'].update(label_zh='采光玻璃',srgb='3a91ad');sets['glass']['parameters'].update(thickness=.012,scattering_coefficient=.01,xpd_coefficient=0.)
 for mat,itu in list(zip(tbl['itu'],tbl['itu']))+[('roof_metal','metal')]:
  eps,sigma=tbl['itu'][itu];row=sets[mat];row['parameters'].update(relative_permittivity=eps,conductivity=sigma);row.update(itu_type=itu,measurement='ITU-R P.2040 via Sionna RT '+tbl['sionna']+'; thickness/scattering engineering assumptions, not measured')
 lib['note']='ITU keys sampled at 3.5 GHz. Use scene_tools.load at other frequencies. Water, roof tiles, foliage and other unlisted classes use explicit engineering proxies.'
 return lib

def read_patch(site,files):
 assignments=[];extras=[];receipts=[]
 for path in files:
  data=load(path);req(data['site']==site,'patch cross-site');receipts.append([str(path),sha(path)])
  for x in data.get('assignments',[]):
   req(x.get('evidence'),'no material evidence');assignments.append(x)
  for x in data.get('extras',[]):
   if 'topology'not in x:
    surface=x['evidence'].get('surface_class');x['topology']={'open_attached':'open_surface','open_rail':'open_railing'}.get(surface,'closed')
   req(x.get('evidence') and re.fullmatch(r'[A-Za-z0-9_.-]+',x['id']),'invalid or untraceable fixture')
   for fld in ('mesh','rt_mesh'):
    if not x.get(fld):continue
    p=(path.parent/x[fld]).resolve();req(p.is_file() and (p.is_relative_to(R) or p.is_relative_to(path.parent.resolve())),'unscoped geometry');x[fld]=str(p);x[fld+'_sha']=sha(p)
   extras.append(x)
 return assignments,extras,receipts

def checked(p):
 with np.load(p,allow_pickle=False) as z:v,f=z['v'].astype('<f4'),z['f'].astype('<i4')
 req(v.ndim==f.ndim==2 and v.shape[1]==f.shape[1]==3 and np.isfinite(v).all() and len(f)>0 and f.min()>=0 and f.max()<len(v) and np.all(stats_of_area(v,f)>0),'invalid geometry: '+str(p));v[v==0]=0;return v,f

def build(src,dest,patches,trial=False):
 m=load(src/'manifest.json');site=m['site'];req(m['mode']=='welded' and not dest.exists(),'keep welded immutable; empty target required');lib=materials(src);names=m['material_names'];req('glass' not in names,'duplicate glass');names.append('glass')
 specs,extras,sources=read_patch(site,patches);todo=collections.defaultdict(list)
 for row in specs:todo[row['id']].append(row)
 req(set(todo)<={r['id'] for r in m['objects'] if r['kind']=='building'},'unknown buildings')
 dest.mkdir(parents=True);(dest/'meshes').mkdir();shutil.copytree(src/'topology',dest/'topology')
 for item in ['__init__.py','geo_transform.json','geo.py','scene_tools.py','rtmodel.py','contrast.py']:shutil.copyfile(src/item,dest/item)
 # Keep the XML self contained. Make overrides at a non-reference frequency use the same ITU source.
 adapter=dest/'rtmodel.py';s=adapter.read_text();needle="    p=section['parameters'].copy()";req(s.count(needle)==1,'frequency adapter drift')
 adapter.write_text(s.replace(needle,needle+"\n    if 'itu_type' in section and freq!=config['reference_frequency_hz']:\n        from sionna.rt.radio_materials.itu import itu_material\n        p['relative_permittivity'],p['conductivity']=map(float,itu_material(section['itu_type'],freq))"))
 save(dest/'materials.json',lib);save(dest.parent/'display.json',dict(site=site,sources=sources,assignments=specs,extras=extras,trial=trial))
 bank=np.memmap(src/'faces.bin',mode='r',dtype=FACETS);req(sha(src/'faces.bin')==m['face_hash'],'input hash');parts={};orig={};items=[];cursor=0;ev=m['source_labels'];used=set(m['entities']);audit=[]
 def append(w,s,t):
  nonlocal cursor
  t.tofile(w);items.append(dict(s,face_start=cursor,face_labels_sha256=digest(t)));cursor+=len(t)
 def write_mesh(w,s,key,v,f,t,mat,split):
  path='meshes/'+key+'.ply';desc=storemesh(dest/path,v,f);area=stats_of_area(v,f);bbox=[v.min(0).tolist(),v.max(0).tolist()];info=evidence(area,t['evidence'],ev)
  append(w,dict(s,**desc,id=key,shape_id='mesh-'+key,material=mat,radio_material='field_'+mat,mesh=path,bbox_m=bbox,evidence=info,surface_m2=float(area.sum()),edge_diffraction=split),t)
 with (dest/'faces.bin').open('xb') as w:
  for s in m['objects']:
   oid=s['id'];t=bank[s['face_start']:s['face_start']+s['faces']];req(digest(t)==s['face_labels_sha256'],'face hash drift')
   if oid not in todo:
    shutil.copyfile(src/s['mesh'],dest/s['mesh']);append(w,s,t);continue
   v,f=readmesh(src/s['mesh']);req(digest(f)==s['tri_sha256'] and digest(v)==s['xyz_sha256'],'stale parent');assigned=t.copy();marks=np.zeros(len(f),bool)
   for x in todo[oid]:
    req(x['evidence'].get('tri_sha256',s['tri_sha256'])==s['tri_sha256'],'stale membership');ix=np.asarray(x['faces']);req(ix.ndim==1 and len(ix)>0 and ix.dtype.kind in 'iu' and ix.min()>=0 and ix.max()<len(f) and not marks[ix].any() and len(np.unique(ix))==len(ix),'invalid or overlapping selector '+oid);marks[ix]=True;assigned['material'][ix]=names.index(x['material'])
   req(len(names)<=256 and len(m['roles'])<=256 and int(t['role'].max())<256,'label stride');req(trial or np.all(marks),'incomplete parent mapping');group=t['group'].astype(np.int64)*256+t['role'];mixed=np.unique(group*256+assigned['material']).size-np.unique(group).size
   req(not mixed,('fragmented role/group',oid,mixed)); mats=np.unique(assigned['material']);split=len(mats)>1;entity=m['entities'][oid];entity.update(children=[],primary='multi' if split else names[mats[0]],edge_diffraction=split,solid_scope='welded parent, exact disjoint oriented partition',source_welded_mesh=s['xyz_sha256'],source_welded_triangles=s['tri_sha256'])
   rec=dict(id=oid,groups=len(np.unique(group)),mixed=int(mixed),material_faces={},material_area_m2={});cover=np.zeros(len(f),int)
   for code in mats:
    ix=np.flatnonzero(assigned['material']==code);mat=names[code];key=oid+'__'+mat if split else oid
    if split:
     vv,ff,vert=derive(v,f,ix);req(np.array_equal(vv[ff],v[f[ix]]),'partition triangle loss');parts[key+'_face']=ix.astype('i4');parts[key+'_vertex']=vert
    else:vv,ff=v,f
    write_mesh(w,s,key,vv,ff,assigned[ix],mat,split);cover[ix]+=1;entity['children'].append(key);rec['material_faces'][mat]=len(ix);rec['material_area_m2'][mat]=items[-1]['surface_m2']
   req(np.all(cover==1),'not a partition');audit.append(rec)
   if split:orig[oid]=dict(shape_ids=entity['children'],edge_diffraction=True,materials=rec['material_faces'])
  req(cursor==len(bank),'upstream accounting');base_count=cursor
  for x in extras:
   key=x['id'];req(key not in used and len(key)<60,'extra id collision');used.add(key);mat=x['material'];kind=x['kind'];req(mat in names,'unregistered material');p=x.get('rt_mesh') or x['mesh'];v,f=checked(p);omit=bool(x.get('rt_omit'));par=x.get('parent'); req(not par or par in used,'orphan attachment')
   entity=dict(kind=kind,children=[] if omit else [key],primary=mat,assembly='inferred',bbox_m=[v.min(0).tolist(),v.max(0).tolist()],meta=dict(method='standardized inferred geometry',topology=x['topology'],evidence=x['evidence'],parent=par,rt_omitted=omit,rt_envelope=bool(x.get('rt_mesh')),source_sha256=sha(p)))
   m['entities'][key]=entity
   if omit:continue
   t=np.zeros(len(f),FACETS);t['evidence']=ev.index('inferred');t['material']=names.index(mat);t['group']=1;t['role']=m['roles'].index(kind) if kind in m['roles'] else 0
   write_mesh(w,dict(kind=kind,prototype=None,assembly='inferred',entity=key),key,v,f,t,mat,False);entity.update(vertices=len(v),faces=len(f),evidence=items[-1]['evidence'])
   if x['topology']=='closed' or x['evidence'].get('rt_check',{}).get('closed'):m['solid_counts'][kind]=m['solid_counts'].get(kind,0)+1
 np.savez(dest/'topology/split_membership.npz',**parts); bb=np.array([s['bbox_m'] for s in items]);m.update(objects=items,mode='material_split' if orig else 'welded',object_count=len(items),entity_count=len(m['entities']),faces=cursor,face_count=cursor,face_hash=sha(dest/'faces.bin'),split_entities=orig,split_membership_sha256=sha(dest/'topology/split_membership.npz'),solver_options=dict(diffraction=True,edge_diffraction=bool(orig)),parent_manifest_sha256=sha(src/'manifest.json'),display_receipt_sha=sha(dest.parent/'display.json'),bbox_m=[bb[:,0].min(0).tolist(),bb[:,1].max(0).tolist()],free_edge_note='Global option is not per-object. Use paired solves and scoped_mask for single-bounce diagnostics. Diagnostic field strengths are not measured.',acceptance='R3 candidate; no acceptance implicit')
 if trial:m['export_scope']='test_hypothesis'
 emit_xml(dest,items,lib);validate_xml(dest,items);save(dest/'manifest.json',m);save(dest.parent/'split.json',dict(rows=audit,site=site,welded_faces=base_count,rt_faces=cursor,partitions=len(orig),extras=len(extras)));save(dest.parent/'load_options.json',dict(xml='rt/scene.xml',merge_shapes=False,path_solver=m['solver_options'],scene_sha256=sha(dest/'scene.xml'),manifest_sha256=sha(dest/'manifest.json')))
 print(site,'RT',len(items),cursor,'split',len(orig),'extras',len(extras),flush=True)
if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]),[Path(f)for f in sys.argv[3:] if f!='--trial'],'--trial'in sys.argv)