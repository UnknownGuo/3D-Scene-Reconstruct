from core import *
import numpy as np,cv2,sys
from pathlib import Path
cv2.setNumThreads(1);X=Path(__file__).resolve().parents[1];D=X/'private'/sys.argv[1];out={}
for r in load(D/'registry.json'):
 k=r['key'];s=r['site'];z=np.load(Path('ground_d/out',s,'Terrain.npz'));F=z['f'];m=z['mat'];names=load(Path('assembled_d5',s,'rt/manifest.json'))['material_names'];w=names.index('water');a=D/'photo'/(k+'.png');assert sha(a)==r['photo_sha'] and r['photo_ncc']>.5;im=cv2.imread(str(a));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1.1),40,90,L2gradient=True);dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE);q=dict(raw=sha(a),pose=r['pose_hash'],site=s,photo_status=r['depth_status'],native_width=r['native_width'],edges=int((edges!=0).sum()));out[k]=q;masks=[]
 for label in ('before','after'):
  p=D/'line'/(k+'_'+label+'.npz');u=np.load(p);h=u['hit'];assert r['pose_hash']==str(u['pose']);dry=(h>=0)&(m[h]!=w);masks.append(dry);traces={}
  for ax in (0,1):
   z1,z2=(np.take(h,ix,axis=ax)for ix in (np.arange(h.shape[ax]-1),np.arange(1,h.shape[ax])));y,x=np.nonzero((z1>=0)&(z2>=0)&(z1!=z2));i,j=z1[y,x],z2[y,x];a0=(m[i]!=m[j])&(m[i]!=w)&(m[j]!=w)&((F[i,:,None]==F[j,None,:]).any(2).sum(1)==2);y,x,i,j=(b[a0]for b in (y,x,i,j));d=np.minimum(dist[y,x],dist[y+(ax==0),x+(ax==1)])
   for v,a,b in zip(d,m[i],m[j]):traces.setdefault('/'.join(sorted([names[a],names[b]])),[]).append(float(v))
  table={n:dict(n=len(v),at2=int((np.asarray(v)<=2.).sum()),med=float(np.median(v)),p90=float(np.percentile(v,90)))for n,v in traces.items()};q[label]=dict(first=sha(p),model=str(u['model']),dry=int(dry.sum()),samples=sum(v['n'] for v in table.values()),classes=table)
 q['common_dry']=int((masks[0]&masks[1]).sum());q['criterion']='Distance (px) of visible dry material seams to any photograph gradient. Shadows, vegetation and vehicles may also produce edges; not a truth label.'
save(D/'aligned.json',out);print(len(out),sum(q['common_dry']>0 for q in out.values()),sum(q['after']['samples']>0 for q in out.values()))
