from core import *
from collections import Counter,defaultdict
from rtmodel import FACETS,readmesh,digest,stats_of_area
from inspect_bodies import cgal,measure
from curate import cgal as template_check
from geo import from_local,to_local
import sys,trimesh
R=Path(__file__).resolve().parents[1]

def components(f,roles,mats,areas):
 from scipy.sparse.csgraph import connected_components
 from scipy.sparse import coo_matrix
 n=len(f)
 if not n:return dict(components=0,single_triangles=0,single_area_m2=0.)
 ids=np.tile(np.arange(n),3);pairs=np.sort(np.vstack((f[:,(0,1)],f[:,(1,2)],f[:,(2,0)])),axis=1);seq=np.lexsort(pairs.T);a=ids[seq[:-1]];b=ids[seq[1:]];active=np.all(pairs[seq[1:]]==pairs[seq[:-1]],axis=1)&(mats[a]==mats[b])&(roles[a]==roles[b]);i,j=a[active],b[active];matrix=coo_matrix((np.ones(len(i),int),(i,j)),shape=(n,n)).tocsr();tot,label=connected_components(matrix,directed=False);size=np.bincount(label);isolated=(size[label]==1);return dict(components=int(tot),single_triangles=int(isolated.sum()),single_area_m2=float(areas[isolated].sum()))

def status(folder):
 rt=folder/'rt';scene=folder.name;md=load(rt/'manifest.json');src=R.parent/'integrated'/scene;ref=load(src/'rt/manifest.json');display=load(folder/'display.json');cold=load(folder/'cold.json');engine=load(folder/'rt_check.json');wheel=load(folder/'contact.json');trees=load(folder/'trees.json');split=load(folder/'split.json');water=load(folder/'height.json');src5=P/'revision2/takeover_r5/release/extracted'/scene/'stage2';old=load(src5/'rt/manifest.json');materials=load(rt/'materials.json')
 req(scene==md['site']==cold['site']==engine['site']==wheel['site'],'cold receipt mismatch');req(engine['status']=='pass' and engine['all_positions_bitwise']and engine['all_indices_bitwise'] and engine['mesh_id_count']==md['object_count'] and not engine['merge_shapes'] and not cold['cold_errors'],'cold load')
 req(engine['file_sha256']['manifest.json']==sha(rt/'manifest.json')==wheel['rt_sha'] and cold['sha']==sha(folder/'model.blend') and sha(folder/'display.json')==md['display_receipt_sha'],'file binding');req(sha(rt/'faces.bin')==md['face_hash'] and sha(rt/'topology/surface.npz')==md['terrain_index_sha256'] and water['sha']==md['entities']['Terrain']['source_hash'],'component binding')
 req(sha(rt/'geo_transform.json')==sha(src5/'rt/geo_transform.json'),'geographic metadata drift');geo=rt/'geo_transform.json';bounds=np.array(md['bbox_m']);coords=np.array([bounds[0],bounds[1],bounds.mean(0),np.zeros(3)]);geo_max=max(np.linalg.norm(np.array(to_local(*from_local(*t,source=geo),source=geo))-t)for t in coords)
 req(set(old['entities'])==set(ref['entities']) and not (set(ref['entities'])&{x['id'] for x in display['extras']}),'changed source IDs');missing=sorted(set(ref['entities'])-set(md['entities']));req(set(md['entities'])==set(ref['entities'])|{x['id'] for x in display['extras']},'unaccounted objects')
 fn=cgal();taken=Counter();rows=[];by={o['id']:o for o in md['objects']};first={o['id']:o for o in ref['objects']};bank=np.memmap(rt/'faces.bin',dtype=FACETS,mode='r');prior=np.memmap(src/'rt/faces.bin',dtype=FACETS,mode='r');indices=np.load(rt/'topology/split_membership.npz');pieces=defaultdict(list);errors=[];first_mixed=0;roof_mixed=0
 for it in display['assignments']:pieces[it['id']].append(it)
 prior_a={t['id']:t for t in load(R.parent/'buildings/materials_v2'/scene/'receipt.json')['rows'] if t['status']=='evidence_backed_candidate'}
 for key,row in first.items():
  if row['kind']=='terrain':continue
  if row['kind']!='building':
   req(all(row[k]==by[key][k]for k in ('xyz_sha256','tri_sha256','face_labels_sha256')),('changed RT carrier',key));continue
  v,f=readmesh(src/'rt'/row['mesh']);t=prior[row['face_start']:row['face_start']+len(f)];expected=t.copy();prev=t.copy();cover=np.zeros(len(f),int);now=t.copy();req(digest(t)==row['face_labels_sha256'],'baseline labels')
  for z in pieces[key]:expected['material'][z['faces']]=md['material_names'].index(z['material'])
  if key in prior_a:prev['material'][prior_a[key]['face_indices']]=md['material_names'].index(prior_a[key]['material'])
  for name in md['entities'][key]['children']:
   o=by[name];u,g=readmesh(rt/o['mesh']);ix=indices[name+'_face']if name!=key else np.arange(len(f));cover[ix]+=1;now[ix]=bank[o['face_start']:o['face_start']+o['faces']];req(np.all(now[ix]['material']==md['material_names'].index(o['material'])),(key,'radio class'))
   if not np.array_equal(v[f[ix]],u[g]):errors.append(key)
  req(np.all(cover==1)and np.array_equal(now,expected),(key,'parent space'))
  gr=t['group'].astype('int64')*256+t['role'];n=np.unique(gr).size
  def mixed(a):return int(np.sum(np.unique(np.unique(gr*256+a['material'])//256,return_counts=True)[1]>1))
  bef=mixed(prev);aft=mixed(now);first_mixed+=bef;roof_mixed+=aft
  vertices=np.ascontiguousarray(v,'f8');pair=np.full(2,-1,'i4');selfx=fn(len(v),len(f),vertices.ctypes.data,f.ctypes.data,pair.ctypes.data);req(selfx>=0,'no exact test');checked=measure(vertices,f,t,ref['roles']);req(min(checked['volume_m3'])>0,'inverted shell');areas=stats_of_area(v,f)
  def sums(i):return {md['material_names'][c]:float(areas[i&(now['material']==c)].sum())for c in np.unique(now['material'][i])}
  roof=np.isin(t['role'],[md['roles'].index(z)for z in ('roof','arch','skylight')]);wall=t['role']==md['roles'].index('wall');ev=np.bincount(t['evidence'],weights=areas,minlength=len(md['source_labels']));detail=dict(id=key,group_count=n,old_mixed=bef,mixed=aft,faces=len(f),surface_m2=areas.sum(),self_crossings=selfx,open=checked['open'],nonmanifold=checked['nonmanifold'],components=checked['components'],sloped_m2=checked['sloped_m2'],eaves=checked['eave_edges'],sources_m2=dict(zip(md['source_labels'],ev)),roof=sums(roof),wall=sums(wall),all=sums(np.ones(len(f),bool)),assigned=bool(pieces[key]),previous_material=key in prior_a,method=md['entities'][key]['meta'].get('method'))
  detail.update(roof_islands_before=components(f[roof],t['role'][roof],prev['material'][roof],areas[roof]),roof_islands_after=components(f[roof],t['role'][roof],now['material'][roof],areas[roof]))
  rows.append(detail)
 extras=[];bad=[]
 for x in display['extras']:
  entry=dict(id=x['id'],kind=x['kind'],material=x['material'],inferred=True,topology=x.get('topology','not_registered'),shapes={});key=x['id'];req(sha(x['mesh'])==x['mesh_sha'],'extra input drift')
  for mode in ('display','radio'):
   if mode=='display':z=np.load(x['mesh']);v,f=z['v'].astype('f4'),z['f'].astype('i4')
   else:
    if x.get('rt_omit'):req(key not in by,'unexpected RT accessory');continue
    o=by[key];v,f=readmesh(rt/o['mesh']);req(o['material']==x['material']and o['radio_material']=='field_'+x['material'],'fixture material');z=np.load(x.get('rt_mesh') or x['mesh']);req(np.array_equal(z['v'].astype('f4'),v)and np.array_equal(z['f'],f),'changed envelope')
   edges=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1);ids,n=np.unique(edges,axis=0,return_counts=True);z=template_check(v,f);z.update(vertices=len(v),faces=len(f),open_edges=int((n==1).sum()),non_manifold=int((n>2).sum()),min_area_m2=float(stats_of_area(v,f).min()),bbox=[v.min(0),v.max(0)])
   if not z.get('valid') or z.get('intersect') or z['non_manifold'] or (z['open_edges'] and entry['topology'] not in ('visual_decal','open_surface','open_railing','sheet','open_template')):bad.append([key,mode])
   entry['shapes'][mode]=z
  extras.append(entry)
 frozen=np.load(R/'audit/floor'/scene/'wall_contacts.npz');new=np.load(folder/'wall_contacts.npz');req(all(np.array_equal(frozen[k],new[k]) for k in ('id','base')),'wall roster');a=frozen['gap'];b=new['gap'];opened=(a<=.005)&(b>.005);shifted=np.maximum(b,0)-np.maximum(a,0)
 header=dict(scene=scene,scope=md['export_scope'],trial=display['trial'],sha=dict(blend=sha(folder/'model.blend'),radio=sha(rt/'manifest.json'),xml=sha(rt/'scene.xml'),labels=sha(rt/'faces.bin'),cold_scene=cold['digest'],material=sha(rt/'materials.json'),base=sha(src5/'rt/manifest.json'),prior=sha(src/'rt/manifest.json')),missing=missing,objects=len(md['entities']),geo_max_m=geo_max,face_counts=[x['terrain']['faces'] for x in (old,ref,md)],blend_bytes=[(p/'model.blend').stat().st_size for p in (src5,src,folder)],building_count=len(rows),buildings=rows,split_errors=errors,old_mixed=first_mixed,roof_mixed=roof_mixed,open=sum(t['open']for t in rows),nonmanifold=sum(t['nonmanifold']for t in rows),self_intersecting=sum(t['self_crossings']>0 for t in rows),extras=extras,major_shape_errors=bad,provenance=cold['coverage'],trees=trees['summary'],wheels=wheel['supports'],vehicle_count=len(wheel['cars']),car_failures=wheel['failures'],warn=wheel['warnings'],walls_total=len(a),old_wall_positive_5mm=int((a>.005).sum()),wall_positive_5mm=int((b>.005).sum()),new_positive_5mm=int(opened.sum()),new_positive_ids=sorted(set(new['id'][opened].tolist())),worse_positive_5mm=int((shifted>.005).sum()),max_extra_gap_m=shifted.max(initial=0),split_count=len(md['split_entities']),water_over2m=water['high_interior'],uncovered_height=water['missing_upper'],certainty='program and identity checks only, no inferred semantic or RF acceptance')
 save(folder/'proof.json',header);print(scene,'read back',len(rows),'bldgs',len(extras),'extras; old/new mixed',first_mixed,roof_mixed,'new base gap',opened.sum(),'topology flags',len(bad),flush=True)
if __name__=='__main__':status(Path(sys.argv[1]))
