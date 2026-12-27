from core import *
from collections import Counter
from pathlib import Path
import numpy as np
X=Path(__file__).resolve().parents[1]; A=X/'assess8';A.mkdir(exist_ok=True);by={};tot=Counter(bench=0,chair=0,gate=0,picnic_table=0);flat=[];housing=[]
for s in sites:
 d=X/'joined8'/s;a=load(d/'delta.json');v=load(d/'verified.json');rt=load(d/'rt/manifest.json');rad=sha(d/'rt/manifest.json');assert rad==load(d/'load_options.json')['manifest_sha256'];assert v['model']==sha(d/'model.blend')==rt['bundle']['display'] and sha(d/'delta.json')==v['changes']==rt['bundle']['delta'];assert load(d/'rt_check.json')['all_positions_bitwise'] and load(d/'rt_check.json')['all_indices_bitwise'];pr=load(d/'proxy.json');assert rt['bundle']['proxy']==sha(d/'proxy.json');m=load(d/'patches/plan.json');assert sha(d/'patches/plan.json')==rt['bundle']['patch'];extras=Counter(o['kind'] for o in m['extras']);tot.update(extras);objs={o['id']:o for o in rt['objects']};assert all(objs[o['id']]['kind']==o['kind'] for o in m['extras']if not o.get('rt_omit'));r=v['n'];t=a['tree']['decisions'];n=Counter(q['prototype'] for q in t.values()if q.get('prototype'));assert sum(n.values())==r['added'];assert len(t)==r['added']+r['fallback'];tot.update(tree=r['tree'],oldshape=len(t),replaced=sum(n.values()),recovered=r['changed']);rows=a['lamp']['records'];assert len(set(q['id']for q in rows))==len(rows)==r['lamps']+r['poles'];rejected=Counter();beam=[]
 for z in rows:
  k=z['id'];assert objs[k]['kind']==z['kind'];item=dict(site=s,id=k,kind=z['kind'],decision=z['reason'],mixed=z['classification']['mixed'],changed=z['changed']);flat.append(item)
  if not z['changed']:
   assert k not in pr
   if z['kind']=='lamp':rejected[z['reason']]+=1
   continue
  assert z['kind']=='lamp' and pr[k]['kind']=='lamp' and z['after']['direction_source']=='inferred';q=z['rays'];b=dict(id=k,middle=q[0]['clear'],clear=sum(x['clear']for x in q),tested=len(q));beam.append(b);assert all(not x['clear']or (x['asphalt']and x['obstacle'] is None)for x in q);item.update(offset=z['offset_m'],residual=z['after']['error_deg'],turn=z['yaw_delta_deg'],hits=b['clear']);assert abs(pr[k]['max_offset']-item['offset'])<.0001
 chairs={k:x for k,x in pr.items()if x['kind']=='bench'};tot['chair']+=len(chairs);assert all(0<=x['minimum']<.005 for x in chairs.values());assert len(beam)==r['changed'];by[s]=dict(display=v['model'],radio=rad,lamps=r['lamps'],poles=r['poles'],asserted=len(beam),rejected=dict(rejected),rt_aimed=sum(x['kind']=='lamp' for x in pr.values()),beam=beam,visible=r['ids'],old_fallback=len(t),old_left=r['fallback'],new=r['added'],choices=dict(n),chairs=chairs,extras=dict(extras))
 for k,x in v['shells'].items():housing.append(dict(site=s,id=k,record=x))
box=X/'green/sandbox';sandbox=load(box/'receipt.json');assert sha(box/'test_only.blend')==sandbox['blend_sha256'] and sandbox['live_added']==0 and all(row['reopened'] and row['min_z_m']==0. and row['uniform_scale']==1. and sha(X/'green'/row['mesh']) for row in sandbox['mounted'].values());save(A/'placed.json',dict(totals=dict(tot),by=by,fixtures=flat,sandbox=sandbox['mounted'],buildings=housing));print('PLACED',dict(tot),Counter(x['decision'] for x in flat),Counter(x['hits']for x in flat if x['changed']))
