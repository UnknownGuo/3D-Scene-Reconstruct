from core import *
import numpy as np,sys
from pathlib import Path
from rtmodel import readmesh
X=Path(__file__).resolve().parents[1];views=[];folder=X/'joined8';zones=load(X/'vision/zones.json');d8=[]
def add(family,key,i,xyz,width,**opts):
 views.append(dict(site=s,key=key,issue=sha(d/'verified.json'),family=family,feature=i,xyz=np.asarray(xyz).tolist(),width=float(width),support=[],**opts))
for s in sites:
 d=folder/s;delta=load(d/'delta.json');md=load(d/'carrier/rt/manifest.json');ar=load(X/'arch/approved'/(s+'.json'));keys={x['id']:x for x in md['objects']};count=len(views)
 for t in ar['extras']:
  v=np.array(t['v']);n=np.cross(v[1]-v[0],v[2]-v[0]);n=n/np.linalg.norm(n);add('glass','bay_'+s,t['id'],v.mean(0),np.ptp(v,axis=0).max()*1.85+2,elevation=.36,normal=n.tolist())
 for i,t in enumerate(ar['changes']):
  v,f=readmesh(d/'carrier/rt'/keys[t['id']]['mesh']);tri=v[f[t['faces']]].astype(float);q=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);xyz=np.average(tri.mean(1),weights=np.linalg.norm(q,axis=1),axis=0);n=np.sum(q,0);n/=np.linalg.norm(n);add('finish','roof_'+s+'_'+str(i),t['id'],xyz,np.clip(np.ptp(tri.reshape(-1,3),axis=0).max()*1.65,6,24),elevation=.83,normal=n.tolist())
 pool=[v for v in delta['lamp']['records']if v['changed'] and not v['classification']['mixed']];
 if pool:
  w=max(pool,key=lambda v:(v['offset_m'],-v['after']['error_deg']));add('lamp','aim_'+s,w['id'],w['test_origin'],5,elevation=.55,direction=np.r_[w['road']['tangent'],.25].tolist())
 trees=[(k,x)for k,x in delta['tree']['decisions'].items() if x.get('prototype')]
 if trees:
  k,x=sorted(trees,key=lambda t:np.linalg.norm(np.diff(np.asarray(t[1]['original_box']),axis=0)[0]))[len(trees)//2];a,b=np.asarray(x['original_box']);target=(a+b)*.5;target[2]=b[2]-.45;add('tree','crown_'+s,k,target,float(np.clip(np.max(b-a)*2.45,7,18)),elevation=.72)
 if delta['n']['ids'] and any(x.get('kind')=='water_tone'for x in load(Path('assembled_d5',s,'display.json'))['extras']):
  for i,patch in enumerate(sorted({t['patch']for t in zones['groups']})):
   t=max([x for x in zones['groups']if x['patch']==patch],key=lambda x:x['overlay_m2']);q=[z for z in zones['items'] if z['rc']in t['rc']];mu=np.mean([a['xyz']for a in q],0);near=min(q,key=lambda x:np.linalg.norm(np.array(x['xyz'])-mu));add('water','tuft_'+str(i),t['id'],near['xyz'],8,elevation=.8)
 if len(views)>count:d8.append(s)
save(X/'private/focus8.json',views);print(d8,len(views),flush=True)
