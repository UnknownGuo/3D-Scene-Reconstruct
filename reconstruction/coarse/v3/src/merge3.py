from land import *
from membrane import membrane
from airspace import Evidence
d=inputs();f=d['f'];g=d['g']
gate=get('checks/membrane.json')
assert gate['src']==sha('src/membrane.py') and gate['plan']==sha('checks/extension.md')
prior=get('checks/fit.json')
assert prior['result']==sha('checks/estimates.npz') and prior['pilot']==sha('checks/pilot.json')
q=dict(np.load('checks/estimates.npz'))
r,c=q['r'],q['c']
holes=d['inside']&~d['block'];base=f['domain']&~d['block']
z=np.where(d['a'],d['z'],np.load(wk/'floor.npz')['z'])
pred,kind=membrane(holes,base,z,f['cat'],d['a'])
ok=np.isfinite(pred[r,c])
use=ok&(q['status']!=2)
print('supplement',ok.sum()/4,'extra',((q['status']==0)&use).sum()/4)
q['pred'][use]=pred[r[use],c[use]];q['kind'][use]=kind[r[use],c[use]]
q['status'][use]=3
q['membrane']=use
s=Evidence();assert (s.col[r,c]>=0).all()
p=q['pred'];pt=np.c_[g.xy(r,c),p]
bad=s.free(pt,hard=True)|s.free(pt-[0,0,.5],hard=True)
print('air conflict',((q['status']>0)&bad).sum()/4)
h=np.load(wk/'elevated.npz')['height']
near=abs(p-d['d']['terrain'][r,c])<=.85
q['status'][bad|~near|(h[r,c]<p+1.5)]=0
q['free']=bad
print('candidate',np.bincount(q['status'])/4)
np.savez('checks/merged.npz',**q)
dump('checks/merged.json',dict(result=sha('checks/merged.npz'),pilot=prior['pilot'],air=sha('checks/air.npz'),membrane=sha('checks/membrane.json')))
