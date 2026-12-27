from core import *
from photo import bundle,depth
from pathlib import Path
from collections import Counter
from scipy import ndimage as ndi
from functools import lru_cache
import numpy as np
X=Path(__file__).resolve().parents[1];D=X/'private/initial';checks={};links={};hist=[];summary=Counter();st=load(X/'vision/water.json');inp={t['id']:t for t in load(D/'survey/records.json')};votes={t['id']:t for t in load(D/'survey/bound.json')}
for reg,name in [('water','survey'),('complement','complement')]:
 p,q=X/'private'/reg,D/name;assert sha(p/'records.json')==sha(q/'records.json')
 for t in load(p/'records.json'):assert sha(p/t['file'])==t['sha256']==sha(q/t['file'])
for f in ('water/records.json','complement/records.json','initial/survey/records.json','initial/survey/confirmation.json','initial/survey/bound.json','initial/complement/morphology.json','initial/complement/records.json','initial/bound_gpt-6.2-sol.json'):
 links['private/'+f]=sha(X/'private'/f)
for s in sites:
 src=P/'revision2/terrain/sample'/(s+'.npz');b=np.load(src);o=b['bounds'][:2];step=float(b['step']);old=load(Path('water/out',s,'audit.json'));assert sha(src)==old['sample_sha'];wet=b['m']==list(b['materials']).index('water');corn=b['corners'];height=corn.mean(-1);holes=ndi.binary_fill_holes(wet,structure=np.ones((3,3),bool))&~wet;lab,num=ndi.label(holes,np.ones((3,3)));assert num==len(old['islands']);islands=[];top=np.load(X/'motion'/s/'Terrain.npz');idx=top['mat']==load(Path('assembled_d5',s,'rt/manifest.json'))['material_names'].index('water');wv=top['v'][top['f'][idx]];base=np.load(Path('ground_d/out',s,'Terrain.npz'));assert np.array_equal(wv,base['v'].astype('f4')[base['f'][idx]])
 for j,sl in enumerate(ndi.find_objects(lab),1):
  a=slice(max(0,sl[0].start-1),sl[0].stop+1);b0=slice(max(0,sl[1].start-1),sl[1].stop+1);h=height[a,b0];mask=lab[a,b0]==j;dz=float(h[mask].max()-np.median(h[ndi.binary_dilation(mask)&wet[a,b0]]));assert dz==old['islands'][j-1]['max_dz_m'];islands.append(dz)
 checks[s]=dict(wet_cells=int(wet.sum()),nonflat=int((np.ptp(corn[wet],axis=1)>.001).sum()),bad_coordinates=int(np.sum(wet&~np.isfinite(corn).all(2))),water_triangles=len(wv),enclosed_dry=num,above2=sum(z>2 for z in islands),max_dz=max(islands,default=0),input_sha=sha(src),audit_sha=sha(Path('water/out',s,'audit.json')),sphere='land locked 8-connected, not a general object census');summary.update({k:v for k,v in checks[s].items() if type(v)is int and k!='max_dz'})
 if not old['rescanned_previous']:continue
 cams=bundle(s)[0];names={p['name']:p for p in cams};dep=lru_cache(20)(lambda name:depth(names[name]));js=load(P/'revision2/terrain/qa'/(s+'.json'));srcrows=[q for q in js['components']if not q.get('keep',True)];assert len(srcrows)==len(old['rescanned_previous'])
 for j,t in enumerate(srcrows):
  k='H%02d'%j;row=inp[k];c=st['rows'][k];vote=votes[k];assert vote['key']==c['batch_ticket'] and vote['choice']==c['group'];ids=np.asarray(t['cells']);coord=o+(ids[:,::-1]+.5)*step;assert (ids.tolist()==row['cells'] and wet[tuple(ids.T)].all() and np.max(abs(corn[tuple(ids.T)]-t['wl']))<.001);assert np.any(np.linalg.norm(coord-row['xyz'][:2],axis=1)<1e-7)
  support=0;occl=0;heights=[]
  for u in row['images']:
   cam=names[u['name']];assert cam['role']=='modeling';x=np.asarray(row['xyz']);C=cam['C'];R=cam['R'];K=cam['K'];v=R@(x-C);a=K@v;assert np.max(abs(a[:2]/a[2]-u['uv']))<1e-5;patch=dep(u['name']);p=np.rint(u['uv']).astype(int);z=patch[p[1],p[0]];support+=int(z>0 and abs(z-v[2])<.65);occl+=int(z>0 and z<v[2]-.65)
   # Probe original spike altitude as well as current water level. A high-altitude projection is not a detected object.
   high=[]
   for xy in coord:
    r=R@(np.r_[xy,t['wl']+t['peak']]-C);y=K@r;xx,yy=np.rint(y[:2]/y[2]).astype('i');z=float(patch[yy,xx])if r[2]>0 and 0<=xx<patch.shape[1]and 0<=yy<patch.shape[0]else None;high.append(None if not z else round(float(z-r[2]),4))
   heights.append(high)
  n=len(row['images']);sus=sum(1 for u in heights if any(z is not None and abs(z)<.65 for z in u));confirmed=bool(n>=3 and support>=2 and occl==0 and sus==0 and not t['entities']and not t['cloud_high'] and vote['choice'] in ('reflection','open_water'));hist.append(dict(id=k,site=s,cells=t['cells'],n=n,valid_depth=support,occluded=occl,visual=c['group'],confirmed=confirmed,high_residuals=heights,high_views=sus,disposition='unchanged D5; no new removal',ticket=c['batch_ticket']))
print('WET',dict(summary),Counter((t['n'],t['valid_depth'],t['high_views'],t['confirmed'])for t in hist));save(X/'vision/guardrails.json',dict(previous=sha(X/'vision/water.json'),checks=checks,total=dict(summary),links=links,prior=hist,scope='Overrides earlier group acceptance. Visual labels only when depth support is missing.'))
