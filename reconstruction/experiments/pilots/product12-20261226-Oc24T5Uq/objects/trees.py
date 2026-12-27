from green_geometry import *
from trim import crop
import argparse,traceback
def build(site,root):
 d,z=raw(site);canopies=rows(d,'T');H=Surface(site,os.environ.get('SURFACE'))
 solids=collection(CONTEXT/site)
 solids.update(collection(root/site,{'vehicle','pier','bridge'}))
 obs=Context(solids)
 joint=obs
 if OVERLAY is not None:
  import dual
  alt=collection(OVERLAY/site)
  primary={**solids}
  context_files={key:OVERLAY/site/(key+'.npz') for key in alt}
  for path in BRANCHES[1:]:
   settled=collection(path/site)
   alt.update({'settled/'+k:mesh for k,mesh in settled.items()})
   context_files.update({'settled/'+k:path/site/(k+'.npz') for k in settled})
  alt_index=dual.close_index(alt);primary_index=dual.close_index(primary)
  joint=Context({**primary,**{'updated/'+k:x for k,x in alt.items()}})
  dual_record={}
 tree_record={};failed={}
 for x in canopies:
  k=oid(x)
  try:
   crown,stem=split_tree(x,z)
   v,f,method=closed_crown(crown)
   props=provenance(x)
   result=dict(source=k,components_in=len(crown),shape_method=method,parts=[],stems=[],issues=[])
   if not stem:
    v,f,meta=make_shrub(v,H)
    bad=joint.overlaps(v[f])
    if bad:result['issues'].append('shrub_collision')
    result.update(kind='shrub',foot=meta,other_hits=bad)
    todo=[(k,'shrub',v,f,'shrub',dict(**props,**meta,assembly=k))]
   else:
    v,adjust=seat(v,f,H)
    if not acceptable(v,f):
     v,f=hull(v);v,adjust=seat(v,f,H)
     method='convex_after_float_roundoff';result['shape_method']=method
    tri=v[f]
    bad=obs.overlaps(tri)
    if bad:
     v,f,change=crop(v,f,bad,solids,obs,H)
     tri=v[f]
     result['crop']=change;props['crop']=change
     adjust['clearance_m']=H.local(tri)
     bad=obs.overlaps(tri)
    crown_props=dict(props)
    if OVERLAY is not None:
     mesh=v,f
     required=dual.nearby(mesh,alt_index,alt)
     hits=dual.conflict(mesh,required)
     if hits:
      anchors=dual.nearby(mesh,primary_index,primary)
      (v,f),change=dual.subtract(mesh,hits,required,anchors,H)
      change['context_sha256']={j:sha(context_files[j]) for j in hits}
      change['prior_stage_fraction']=float(result.get('crop',{}).get('volume_retained',1.))
      change['cumulative_fraction']=float(change['prior_stage_fraction']*change.get('retained_fraction',1.))
      change['original_faces']=int(len(mesh[1]));change['updated_faces']=int(len(f))
      change['surface_evidence']='inferred'
      dual_record[k]=change;result['dual_crop']=change
      if change['status']!='subtracted':result['issues'].append('unresolved_replacement')
      else:
       crown_props['dual_crop']={u:t for u,t in change.items()if u!='attempts'}
       if change['before_components']!=change['after_components']:result['issues'].append('changed_component_count_review')
       if change['added_m3']>1.e-7:result['issues'].append('unexpected_volume_added')
      tri=v[f]
      adjust['clearance_m']=H.local(tri)
      bad=joint.overlaps(tri)
    if bad:result['issues'].append('canopy_collision')
    result.update(kind='canopy',seat=adjust,other_hits=bad)
    todo=[(k,'canopy',v,f,'canopy',dict(**crown_props,method=method,assembly=k,clearance=adjust,stem_count=len(stem)))]
    previous=[]
    for j,t in enumerate(stem):
     xy,rad=root_offset(t)
     a,g,r=make_stem(tri,xy,rad,H,joint,previous)
     previous.append((np.asarray(r['xy']),rad))
     n=k+'_S'+str(j+1)
     todo.append((n,'trunk',a,g,'wood',dict(**props,parent=k,assembly=k,stem_index=j+1,**r)))
     result['stems'].append(dict(oid=n,**r))
     if r['other_hits']:result['issues'].append('stem_collision')
   for name,kind,a,b,mat,prop in todo:
    record=verify(a,b);verify(a.astype('f'),b)
    result['parts'].append(dict(id=name,kind=kind,physical=record))
    prop.update(group_names={1:kind},qa_issues=result['issues'])
    exchange.put(root,site,name,kind,a,b,mat,'inferred',1,prop)
   tree_record[k]=result
  except Exception as e:
   failed[k]=str(e)
   print('ERROR',site,k,e,traceback.format_exc()[-600:],flush=True)
 summary=dict(n=len(canopies),succeeded=len(tree_record),terrain_sha=H.version,scene_sha=d['sha256'],
   failures=failed,methods=Counter(x['shape_method']for x in tree_record.values()),kinds=Counter(y['kind']for x in tree_record.values()for y in x['parts']),
   issue_counts=Counter(e for x in tree_record.values() for e in x['issues']))
 if OVERLAY is not None:
  audit=dual.account(dual_record)
  summary['additional_trims']=audit
  dump(root.parent/'qa'/(site+'_dual.json'),dict(summary=audit,objects=dual_record))
 print(site,summary,flush=True)
 dump(root.parent/'qa'/(site+'_trees.json'),dict(summary=summary,objects=tree_record))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=OUT);p.add_argument('sites',nargs='*');a=p.parse_args()
 for s in a.sites or SITES:build(s,a.root)
