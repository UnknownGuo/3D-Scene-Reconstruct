"""Final cross-terrain audit; preserve the original registration frame and compare all modified objects."""
from verify_all import *
from recheck import inventory
from compare_dual import delta
import argparse
def audit(root):
 r=load(root/'run.json')
 assert r['complete'] and r['passed']
 assert set(r['requested_sites'])==set(SITES)
 old=P/r['compare'];new=P/r['objects']
 result={};totals=Counter();oldchanges=[];movements=[];roots=[];outside=[];oldvol=[];newvol=[]
 dual=load(root/'qa/dual.json')
 v=load(root/'qa/summary.json')
 assert v['cross']['context_clear'] and not v['cross']['internal_collisions']
 stores={}
 for s in SITES:
  a,ma=inventory(old,s,True);b,mb=inventory(new,s,True)
  assert set(a)==set(b)
  t=P/r['terrain'];base=P/r['buildings'];lod=P/r['overlay']
  h=Surface(s,t)
  assert sha(t/s/'Terrain.npz')==h.version==load(new/s/'ready.json')['terrain_sha']
  c1=load(root/'qa/cross/settled'/(s+'.json'));c2=load(root/'qa/cross/lod22'/(s+'.json'))
  assert c1['source_objects']==c2['source_objects']==mb and not c1['hits'] and not c2['hits']
  assert c1['source_base']==c2['source_base']==sha(base/s/'ready.json') and c2['source_replacement']==sha(lod/s/'ready.json')
  oldcars=load(old.parent/'qa'/(s+'_cars.json'))['cars'];newcars=load(new.parent/'qa'/(s+'_cars.json'))['cars']
  assert set(oldcars)==set(newcars)
  for key,j in oldcars.items():
   x=newcars[key]
   assert x['ids']==j['ids'] and x['original_transform']==j['original_transform']
   movements.append(float(np.max(np.linalg.norm(np.array(x['contacts'])-np.array(j['contacts']),axis=1))))
  changed={};restored=set(load(old.parent/'qa/summary.json')['sites'][s]['outside_ids'])
  terr=load(E/'qa'/(t.parent.name+'.json'))[s]
  assert h.version==terr['terrain_sha']
  for key,oldpath in a.items():
   newpath=b[key]
   code=sha(newpath)
   if key in restored:
    xyz=exchange.read(newpath,True)['v'].astype('f')[:,:2]
    if np.isnan(h(xyz)).any():outside.append(s+'/'+key)
   if code==sha(oldpath):continue
   x=exchange.read(oldpath,True);y=exchange.read(newpath,True)
   d=delta(x,y)
   assert d['same_source']and d['attribute_vocabularies_equal']
   assert x['kind']==y['kind'] and np.all(y['evidence']==exchange.EV.index('inferred'))
   if d['kind']=='trunk':
    roots.append(float(np.linalg.norm(np.array(y['meta']['xy'])-np.array(x['meta']['xy']))))
   if d['kind']=='canopy':
    oldvol.append(d['before_m3']);newvol.append(d['after_m3'])
    d.update(previous_delta=x['meta'].get('dual_crop',{}).get('removed_m3',0.),
       current_delta=y['meta'].get('dual_crop',{}).get('removed_m3',0.),
       previous_ground_min=x['meta']['clearance']['clearance_m'],
       current_ground_min=y['meta']['clearance']['clearance_m'])
    if not d['identical_geometry']:oldchanges.append((s,key,d['removed_net_m3']))
   changed[key]=d
  assert not v['sites'][s]['outside']
  data=dict(parts=len(a),unchanged_packages=len(a)-len(changed),
    geometry_changed=sum(not d['identical_geometry']for d in changed.values()),
    target_inventory_sha=mb,old_inventory_sha=ma,base=c1['effective_context'],replacements=len(c2['replacements']),
    primary_hits=len(c1['hits']),secondary_hits=len(c2['hits']),recovered=len(restored),changed=changed)
  totals.update({k:q for k,q in data.items()if isinstance(q,int)})
  result[s]=data
  print(s,'unchanged packets',data['unchanged_packages'],'geometry changes',data['geometry_changed'],flush=True)
 assert not outside
 summary=dict(**totals,uncovered_again=outside,vehicle_world_contact_changes_m=stats(movements),trunk_horizontal_change_m=stats(roots),
   changed_crown_count=len(oldchanges),net_crown_reduction_m3=sum(oldvol)-sum(newvol),changed_crown_net_volumes_m3=oldchanges,
   dual=dual['summary'],source='Independent source/identity and metric continuity audit. V4 relative to V3 with prior dual-stage trims.')
 dump(root/'qa/transitions.json',dict(summary=summary,sites=result))
 print(summary)
if __name__=='__main__':
 root=E/'runs'/sys.argv[1]
 assert root.parent==E/'runs' and not (root/'qa/transitions.json').exists()
 audit(root)
