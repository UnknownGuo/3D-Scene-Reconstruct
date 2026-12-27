"""Merge the validated D5 records; reject any ID, count or digest mismatch."""
import csv, json, math, hashlib
from pathlib import Path as P
from collections import Counter
import numpy as np

L=P(__file__).resolve().parent
root=L/'checked'
load=lambda p:json.loads(p.read_text())
receipt=load(root/'PASS.json')
assert receipt['apply_sha256']==hashlib.sha256((L/'apply.py').read_bytes()).hexdigest()
assert all((L/(s+'.exit')).read_text().strip()=='0' for s in ('checked','audit_checked'))
independent=load(root/'independent.json')
ledger=[]; records=[];checks=[];sites={};all_objects=unchanged=0;time=0.

def key(d):return (d['site'],d['id'])
def deg(x):return round(math.degrees(math.atan2(x[1],x[0]))%360.,5)
def stat(a):return [float(v) for v in np.percentile(a,[0,50,90,100])]
for p in sorted(root.glob('*/result.json')):
    d=load(p);s=d['site']; c=load(p.parent/'checks.json');Site=d['records'];time+=c['apply_seconds']
    assert c['reopened'] and not c['errors'] and c['site']==s==p.parent.name
    assert {x['id'] for x in Site if x['changed']}=={x['id'] for x in c['checked']}
    checks+=c['checked']; all_objects+=c['all_objects']; unchanged+=c['untouched']
    sites[s]=dict(lamp=d['lamps'],pole=d['poles'],changed=d['changed'],unresolved=d['unresolved'],
                  mixed_lamp=sum(q['classification']['mixed'] and q['kind']=='lamp' for q in Site),
                  mixed_pole=sum(q['classification']['mixed'] and q['kind']=='pole' for q in Site))
    for q in Site:
        q['site']=s;records.append(q);a=q['classification'];r=q.get('road');b=q['before'];h=q['after']
        nearby=[x['id'] for x in Site if x['id']!=q['id'] and np.linalg.norm(np.subtract(x['foot_world'][:2],q['foot_world'][:2]))<2.]
        row=dict(site=s,id=q['id'],kind=q['kind'],lamp_votes=a['views'][0],pole_votes=a['views'][1],lamp_score=a['scores'][0],pole_score=a['scores'][1],mixed=a['mixed'],weak=a['weak'],
                 class_changed=a['changed'],within2m=';'.join(nearby),foot_xyz=q['foot_world'],prior_constrained=q['prior']['upstream_constrained'],axis_proxy_deg=deg(q['prior']['upstream_axis']),
                 original_optical_axis='unknown' if b else 'not_applicable',bar_before_mod180=deg(b['bar'])%180 if b else None,
                 candidate_deg=deg(r['normal']) if r else None,width=r and r['width'],run=r and r['run_m'],distance=r and r['distance'],
                 changed=q['changed'],reason=q['reason'],yaw_deg=q['yaw_delta_deg'],bar_after_mod180=deg(h['bar'])%180 if h else None,
                 inferred_aim_deg=deg(h['eccentricity']) if q['changed'] else None,head_offset_m=q['offset_m'],
                 probes_clear=sum(x['clear'] for x in q['rays']) if q['rays'] else None,blocked_by=';'.join(sorted({x['obstacle'] for x in q['rays'] if x['obstacle']})),
                 contacts=';'.join(q.get('staged_contacts',[])))
        ledger.append(row)
assert len(sites)==7 and len({key(r) for r in records})==len(records)==251
A=[x for x in records if x['kind']=='lamp'];B=[x for x in records if x['kind']=='pole'];E=[x for x in records if x['changed']]
assert (len(A),len(B))==(205,46) and not any(x['changed'] for x in B)
assert len(E)==len(checks)==len(independent) and set(map(key,E))==set(map(key,independent))
assert all(x['cgal'] for x in checks) and unchanged==all_objects-2*len(E)
views=lambda a:sum(sum(x['classification']['views']) for x in a)
mixed=lambda a:sum(x['classification']['mixed'] for x in a)
flags=lambda a:sum(not x['prior']['upstream_constrained'] for x in a)
M=dict(sites=sites,apply_sha256=receipt['apply_sha256'],lamps=len(A),poles=len(B),changed=len(E),unresolved=Counter(x['reason'] for x in A if not x['changed']),
       class_views=[views(A),views(B)],mixed_lamps=mixed(A),mixed_poles=mixed(B),mixed_changed=mixed(E),unconstrained_lamps=flags(A),unconstrained_poles=flags(B),unconstrained_changed=flags(E),
       sites_timing_total_apply_s=time,objects=all_objects,unchanged_objects=unchanged,
       horizontal_bar_baseline_min_agreement=min(x['before']['axis_abs_agreement'] for x in A),
       original_center_error_max_m=max(np.linalg.norm(x['before']['eccentricity']) for x in A),
       quantiles=['min','median','p90','max'],width_m=stat([x['road']['width'] for x in E]),distance_m=stat([x['road']['distance'] for x in E]),run_counts=Counter(x['road']['run_m'] for x in E),
       yaw_abs=stat([abs(x['yaw_delta_deg']) for x in E]),offset_m=stat([x['offset_m'] for x in E]),
       bar_error_after=stat([x['after']['bar_error_deg'] for x in E]),aim_error=stat([x['after']['error_deg'] for x in E]),
       source=Counter(x['rays'][0]['ground_source'] for x in E),clear=sum(a['clear'] for x in E for a in x['rays']),rays=sum(len(x['rays']) for x in E),
       checks=dict(valid=sum(x['cgal'] for x in checks),independent_n=len(independent),max_foot_err_m=max(x['base_err'] for x in checks),max_head_rigid_err_m=max(x['rigid_err'] for x in checks),independent_max_err_deg=max(x['independent_err_deg'] for x in checks)),
       paired={k:dict(center=sum(q[k]['point'] for q in independent),across=sum(q[k]['across'] for q in independent)) for k in ('prior_axis','motion','opposite')},
       flagged_objects_under2m=sum(bool(r['within2m']) for r in ledger),
       flagged_pairs_under2m=sum(len(r['within2m'].split(';')) for r in ledger if r['within2m'])//2)
for filename,rows in [('ledger.csv',ledger),('unresolved.csv',[r for r in ledger if r['kind']=='lamp' and not r['changed']]),('mixed.csv',[r for r in ledger if r['mixed']])]:
    with (L/filename).open('w') as f:
        w=csv.DictWriter(f,fieldnames=ledger[0].keys());w.writeheader();w.writerows(rows)
(L/'summary.json').write_text(json.dumps(M,allow_nan=False,indent=2))
print(json.dumps(M,ensure_ascii=False,indent=1))
