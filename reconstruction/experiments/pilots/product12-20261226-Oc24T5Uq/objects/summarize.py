"""Produce machine-readable local assembly evidence from the immutable snapshots."""
from verify_all import *
import csv
def make_summary(comparison=None):
 root=OUT.parent/'qa';manifest=load(lib/'manifest.json')
 cross=load(root/'cross/settled/summary.json')
 replay=load(E/'replay/repeat01/result.json') if comparison is None else comparison
 allparts=Counter();allkind=Counter();alternates=Counter();trees=Counter();trims=Counter()
 wheel_m=Counter();wheel_ev=Counter();root_m=Counter();root_ev=Counter()
 shifts={};problems=Counter();outliers={};summary=[];shaft=[];top=[];scale=[];crop=[];vehicles=[];crown_gap=[];sampler=[];susp=[];zmov=[]
 grouped={};site_data={};truck_gap=[];tyre_gap=[];nom=[];stem_to_crown=[];cross_pairs=0;site_pairs=0;inside_pairs=0;changed=0
 for s in SITES:
  d=load(root/'actual'/(s+'.json'));w=d['summary'];o=load(OUT/s/'ready.json')
  a=load(root/(s+'_alternates.json'))['records'];alternates.update(x['name'][0]for x in a)
  x=load(root/(s+'_trees.json'));v=load(root/(s+'_cars.json'))['cars']
  allkind.update(r['kind']for r in v.values());allparts.update(o['counts']);trees.update(x['summary']['methods'])
  stems=[];outside=[];mask=load(root/'within'/(s+'.json'))
  total=sum(mask['examined'].values());inside_pairs+=total
  problems.update(mask['groups'])
  cov=cross['sites'][s];cross_pairs+=cov['pairs_after_xy_bbox'];site_pairs+=cov['pairs_total']
  grouped[s]={}
  foot=Surface(s);k=0
  for key,r in v.items():
   if np.linalg.norm(r['offset_m'])>1.e-6:shifts[s+'/'+key]=r['offset_m']
   wheel_m.update(r['ground']['mat']);wheel_ev.update(r['ground']['evidence'])
   record=d['vehicles'][key]
   if r['kind']=='tracked':truck_gap.extend(record['support_gaps_m'])
   else:tyre_gap.extend(record['support_gaps_m'])
   nom.extend(record['nominal_m'])
   sampler.append(record['max_interpolation_delta_m']);susp.append(r['suspension_m']);zmov.append(r['shift_z'])
   vehicles.append(dict(site=s,id=key,kind=r['kind'],ground_evidence='|'.join(r['ground']['evidence']),
      xy_m=float(np.linalg.norm(r['offset_m'])),z_m=r['shift_z'],suspension_m=r['suspension_m'],
      min_support_m=min(record['support_gaps_m']),max_support_m=max(record['support_gaps_m']),
      max_nominal_m=max(record['nominal_m']),checks=4))
   assert not r['issues']
  for key,t in x['objects'].items():
   if 'seat'in t:
    top.append(t['seat']['top_delta_m']);scale.append(t['seat']['height_scale'])
    if abs(t['seat']['top_delta_m'])>.0001 or abs(t['seat']['height_scale']-1)>.0001:changed+=1
   if 'crop'in t:
    k+=1;crop.append(t['crop']['volume_retained']);trims[t['crop']['strategy']]+=1
   for r in t['stems']:
    assert not r['other_hits'];stems.append(r['xy']);shaft.append(r['offset_m'])
   if key in d['crowns']:
    y=d['crowns'][key]
    if y['outer_vertices']:outside.append(key)
    crown_gap.append(y['minimum_m'])
  outliers[s]=outside
  stem_to_crown.extend(q['shaft_top_gap_m']for q in d['roots'].values())
  if stems:
   support=foot.query(stems);root_m.update(support['mat'].tolist());root_ev.update(support['evidence'].tolist())
  item=dict(site=s,parts=o['n'],vehicles=w['n_vehicles'],wheeled=w['n_wheeled'],tracked=w['track_units'],
      supports=w['nominal_m']['n'],max_nominal_m=w['nominal_m'].get('max'),max_physical_m=w['tire_and_track_m'].get('max'),
      canopies=w['crown_m']['n'],shafts=w['trunk_n'],shrubs=w['shrub_n'],crown_min_m=w['crown_m']['min'],
      crown_max_m=w['crown_m']['max'],trimmed=k,outside=len(outside),vehicle_or_plant_candidates=len(a),
      bridges=len(w['bridge']),piers=sum(len(u['supported_piers'])for u in w['bridge'].values()),
      context=cov['effective_context'],context_xy_candidates=cov['pairs_after_xy_bbox'],context_hits=cov['hits'],
      internal_xy_candidates=total,internal_hits=len(mask['hits']))
  summary.append(item)
  site_data[s]=dict(**item,terrain_sha=w['terrain'],object_sha=w['manifest'],context_sha=w['buildings'],
      bridge=w['bridge'],replay_identical=replay['sites'][s].get('byte_match',not replay['sites'][s]['different']),outside_ids=outside)
 t=dict(sites=site_data,parts=allparts,total_parts=sum(allparts.values()),registered_alternates=alternates,vehicles=allkind,
  vehicles_total=len(vehicles),wheel_count=len(tyre_gap),track_belt_count=len(truck_gap)//2,
  contacts=dict(whole_tire_m=stats(tyre_gap),track_end_m=stats(truck_gap),nominal_m=stats(nom),
      max_sampler_error_m=max(sampler),nominal_material=wheel_m,nominal_terrain_evidence=wheel_ev),
  vehicle_changes=dict(shift_xy_m=shifts,shift_z_m=stats(zmov),suspension_m=stats(susp),
     wheel_suspension_adjusted=sum(r['suspension_m']>1e-6 and r['kind']!='tracked'for r in vehicles),
     track_contact_adjusted=sum(r['suspension_m']>1e-6 and r['kind']=='tracked'for r in vehicles)),
  library=dict(sha256=sha(lib/'manifest.json'),actual_wheel_vertex_set_max_difference_m=max(x.get('wheel_vertex_max_m',0)for x in manifest.values())),
  trees=dict(registered_plants=sum(trees.values()),shape_methods=trees,crown_clearance_m=stats(crown_gap),trimmed=len(crop),trim_methods=trims,
     retained_volume_fraction=stats(crop),outside_terrain=sum(map(len,outliers.values())),
     n_seat_adjusted=changed,seat_stage_top_delta_m=stats(top),seat_stage_z_scale=stats(scale),
     root_displaced=int(np.sum(np.array(shaft)>.0001)),stem_horizontal_displacement_m=stats(shaft),
     stem_crown_clearance_m=stats(stem_to_crown),root_material=root_m,root_evidence=root_ev),
  cross=dict(context_all_pairs=site_pairs,context_xy_candidates=cross_pairs,context_clear=cross['clear'],internal_xy_candidates=inside_pairs,
       internal_collisions=problems,scope='Float64 + float32 world geometry vs settled V3 structures. Float32 between parts, excluding natural crown/crown overlaps and same-car pairs checked by CGAL separately.'),
  replay_identical=replay['identical'],scope='Component-level geometry, not absolute geolocation, survey height accuracy, channel simulation or individual downstream export verification.')
 dump(root/'summary.json',t)
 for filename,rows in [('sites.csv',summary),('vehicles.csv',vehicles)]:
  with (root/filename).open('w',encoding='utf-8',newline='')as stream:
   w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 print(json.dumps({k:x for k,x in t.items()if k!='sites'},indent=2,default=exchange.default))
if __name__=='__main__':make_summary()
