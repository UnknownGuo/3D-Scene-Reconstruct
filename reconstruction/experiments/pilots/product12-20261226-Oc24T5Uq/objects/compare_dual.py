"""Audit net shape changes against a preregistered baseline cross-run, by exact object identity.
This only compares runs with the same terrain and stage 1/2 context hashes.
"""
from recheck import *
from build_library import csg
def delta(old,new):
 v,f=old['v'],old['f'];a,g=new['v'],new['f']
 identical=np.array_equal(v,a) and np.array_equal(f,g)
 common_tags=all(set(old[k])==set(new[k])for k in ('mat','evidence','groups'))
 x=vol(v[f]);y=vol(a[g])
 return dict(kind=old['kind'],identical_geometry=identical,before_m3=x,after_m3=y,removed_net_m3=x-y,
    retained=y/x,attribute_vocabularies_equal=common_tags,
    component_counts=[len(connected(v,f)),len(connected(a,g))],
    same_source=all(old['meta'].get(k)==new['meta'].get(k)for k in ('source','source_key','source_mesh','assembly')),
    bbox_change_m=BBox(a)-BBox(v))
def inspect(site,before,today):
 old=load(before/'qa/cross/lod22'/(site+'.json'))
 new=load(today/'qa/cross/lod22'/(site+'.json'))
 base_old=load(before/'qa/cross/settled'/(site+'.json'))
 base_new=load(today/'qa/cross/settled'/(site+'.json'))
 assert not (base_old['hits'] or base_new['hits'] or new['hits'])
 assert old['source_base']==new['source_base'] and old['source_replacement']==new['source_replacement']
 assert new['source_objects']==base_new['source_objects']
 old_dir=P/load(before/'run.json')['objects'];new_dir=today/'out'
 x,sig=inventory(old_dir,site,True);y,nig=inventory(new_dir,site,True)
 assert sig==old['source_objects']and nig==new['source_objects']
 assert set(x)==set(y)
 required=sorted(set(h['part']for h in old['hits']))
 diffs={};collateral=[];targets=[]
 for k,p in x.items():
  if sha(p)==sha(y[k]):continue
  a=checked(p,site,k);b=checked(y[k],site,k)
  d=delta(a,b);diffs[k]=d
  if k not in required:collateral.append(k);continue
  targets.append(k)
  info=b['meta']['dual_crop']
  assert d['same_source']and d['attribute_vocabularies_equal']
  assert d['component_counts'][0]==d['component_counts'][1]
  d.update(conflicting_ids=sorted(h['context']for h in old['hits']if h['part']==k),
      gap_f32_m=info['min_distance_to_replacements_f32_m'],necessary_m3=info['overlap_m3'],
      additional_buffer_m3=info['extra_buffer_m3'])
  assert d['gap_f32_m']>0 and d['necessary_m3']>0
  assert set(d['conflicting_ids'])==set(info['replacements'])
  d['added_m3']=float((csg(a['v'],a['f'])^csg(b['v'],b['f'])).volume())
  d['added_m3']=max(0.,d['after_m3']-d['added_m3'])
  assert d['added_m3']<1.e-7
  d['prior_rebuild_delta_m3']=d['removed_net_m3']-info['removed_m3']
 assert set(targets)==set(required)
 return dict(packet_count=len(x),old_pairs=len(old['hits']),changes=len(diffs),original_conflicts=required,
             changed=diffs,collateral=collateral,collateral_net_volume_loss_m3=sum(diffs[k]['removed_net_m3'] for k in collateral),
             targeted_volume_loss_m3=sum(diffs[k]['removed_net_m3']for k in targets))
def audit(before,current):
 r=load(current/'run.json')
 assert r['complete'] and r['settled_clear'] and r['lod22_clear']
 records={s:inspect(s,before,current)for s in r['requested_sites']}
 total={k:sum(w[k]for w in records.values())for k in ('packet_count','old_pairs','changes','targeted_volume_loss_m3','collateral_net_volume_loss_m3')}
 total['unchanged_packets']=total['packet_count']-total['changes']
 total['collateral_count']=sum(len(w['collateral'])for w in records.values())
 total['prior_rebuild_mismatches']=[s+'/'+k for s,w in records.items()for k in w['original_conflicts']if abs(w['changed'][k]['prior_rebuild_delta_m3'])>=1.e-7]
 total['unchanged_except_targets']=total['collateral_count']==0 and not total['prior_rebuild_mismatches']
 total['changed_shapes']=sum(not d['identical_geometry']for w in records.values()for d in w['changed'].values())
 total['unchanged_shapes']=total['packet_count']-total['changed_shapes']
 total['target_min_volume_fraction']=min((w['changed'][k]['retained']for w in records.values()for k in w['original_conflicts']),default=None)
 return dict(summary=total,sites=records)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('old_cross');p.add_argument('new_build');p.add_argument('--require-targets-only',action='store_true')
 args=p.parse_args()
 run=E/'runs'
 before=(run/args.old_cross).resolve();current=(run/args.new_build).resolve()
 assert before.parent==run and current.parent==run
 result=audit(before,current)
 output=current/'qa/target_audit.json'
 if output.exists():assert load(output)==json.loads(json.dumps(result,default=exchange.default))
 else:dump(output,result)
 print(result['summary'])
 assert not result['summary']['prior_rebuild_mismatches'],result['summary']['prior_rebuild_mismatches']
 if args.require_targets_only:assert result['summary']['unchanged_except_targets']
