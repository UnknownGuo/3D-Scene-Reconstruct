from core import *
import cv2,numpy as np,sys
from collections import defaultdict
p=Path(__file__).resolve().parents[1]/'private'/sys.argv[1]
for t in load(p/'registry.json'):
 key=t['key'];s=t['site'];z=np.load(Path('ground_d/out',s,'Terrain.npz'));F=z['f'];m=z['mat'];names=load(Path('assembled_d5',s,'rt/manifest.json'))['material_names'];R={}
 for folder,when in [(Path('private/clean5/after'),'before'), (p/'model','after')]:
  o=np.load(p/'line'/(key+'_'+when+'.npz'));im=folder/(key+'.png');reg=load(im.with_suffix('.json'));assert reg['model_sha']==str(o['model'])and t['pose_hash']==reg['pose_hash']==str(o['pose'])and sha(im)==reg['sha256'];o=o['hit'];rgb=cv2.imread(str(im)).astype('i2');vals=defaultdict(list)
  for axis in (0,1):
   l,r=[np.take(o,j,axis=axis)for j in [np.arange(o.shape[axis]-1),np.arange(1,o.shape[axis])]];y,x=np.nonzero((l>=0)&(r>=0)&(m[l]!=m[r])&(m[l]!=6)&(m[r]!=6));i,j=l[y,x],r[y,x];ok=(F[i,:,None]==F[j,None,:]).any(2).sum(1)==2;cr=np.abs(np.diff(rgb,axis=axis)).max(2)[y,x]
   for a,b,c in zip(m[i[ok]],m[j[ok]],cr[ok]):vals['/'.join(sorted([names[a],names[b]]))].append(c)
  for k,v in vals.items():R.setdefault(k,{})[when]=dict(n=len(v),p90=float(np.percentile(v,90)),median=float(np.median(v)),max=int(max(v)))
 save(p/'line'/(key+'_by_pair.json'),R);print(key,[(k,*(round(t['p90'],1) for t in q.values()))for k,q in R.items()if 'concrete' in k or k=='asphalt/grass'])
