from core import *
from pathlib import Path
X=Path(__file__).resolve().parents[1];D=X/'review10';a=load(D/'perturb.json');rows=[];q={};codes={}
for s in sites:
 t=D/(s+'.veto.json');z=load(t);assert z['code']==sha(X/'join/roads10.py')==a['code'] and z['ref']==sha(X/'matched9'/s/'delta.json');q[s]=sha(t);rows.extend([(s,x)for x in z['items']]);codes[s]=z['code']
r=dict(legs=len(rows),different=[[s,t['id']]for s,t in rows if not t['same']],new_conflicts=[[s,t['id']]for s,t in rows if t['strong']and t['changed']and t['after']>70],strong_angles=sum(t['strong']and t['before']is not None for _,t in rows),max_yaw_change=max(abs(t['before']-t['after'])for _,t in rows if t['strong']and t['before']is not None),max_abs=max(t['err']or 0 for _,t in rows),by=q,**a);save(D/'route.json',r);print('VETO', {k:v for k,v in r.items()if k not in ('by','code')})
