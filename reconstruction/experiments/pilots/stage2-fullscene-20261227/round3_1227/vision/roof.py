from core import *
from pathlib import Path
import sys,cv2,numpy as np,itertools,functools,math
from collections import Counter
sys.path.insert(0,'arch');import arch as A
X=Path(__file__).resolve().parents[1];p=X/'private/facades';p.mkdir(exist_ok=True);out={};cv2.setNumThreads(1)
for s in sites:
 plan=load(X/'arch/approved'/(s+'.json'));base=load(X/'arch'/('release_'+s+'.json'));cs,obs=A.reopen(s,Path('arch/samples'))
 @functools.lru_cache(16)
 def photo(i):
  path,im=A.photo(cs[i]);return im,sha(path)
 for b in A.buildings(s):
  row=base['buildings'][b.id];plain=set(row['after'])=={'concrete'};was=not any(x['material']!='concrete'and x['id']==b.id for x in load(Path('assembled_d5',s,'display.json'))['assignments']);request=b.id in plan['hints'];r=dict(site=s,id=b.id,was_default=was,still_default=plain,requery=request,pairs=[],rejected=Counter());out[s+'/'+b.id]=r
  if not (request or plain):continue
  choices=[]
  for g in b.groups:
   if g.role not in ('roof','wall')or g.area<8:continue
   if row['segments'][g.role+'/'+str(g.key)][0]!='concrete':continue
   a,idx,data=obs(b,g)
   if len(idx)<2:r['rejected']['few_views']+=1;continue
   xyz=a.xyz;sel=np.linspace(0,len(xyz)-1,min(3400,len(xyz)),dtype=int);xyz=xyz[sel];tang=A.unit(np.stack([cs[i]['C']-xyz for i in idx]));val=(abs(data['dz'][:,sel])<(.35 if g.role=='roof' else .51))&((tang@g.n)>.45);tri=b.tri[g.faces];center=np.mean(xyz,0);cands=[]
   for i,j in itertools.combinations(np.flatnonzero(val.mean(1)>=.55),2):
    angle=np.degrees(np.arccos(np.clip((tang[i]*tang[j]).sum(1),-1,1)));fg=val[i]&val[j]&(angle>=10.);n=int(fg.sum());rate=n/len(fg)
    if rate<.55 or n<80:continue
    frames=[idx[i],idx[j]];pts=[A.project(cs[k],tri.reshape(-1,3))[0].reshape(-1,3,2) for k in frames];span=[np.ptp(a.reshape(-1,2),axis=0)for a in pts];px=[float(u.min())for u in span]
    if min(px)<32 or any((uv.min((0,1))<1).any()or (uv.max((0,1))>=np.array(cs[k]['shape'][::-1])-1).any()for uv,k in zip(pts,frames)):continue
    if max(u.max()/u.min()for u in span)>5:continue
    score=rate*min(px)*min(float(np.median(angle[fg]))/22,1.);cands.append((score,dict(seq=frames,deg=float(angle[fg].min()),n=n,tested=len(fg),common_ratio=rate,px=px,roles=[cs[k]['role']for k in frames],names=[cs[k]['name']for k in frames])))
   if not cands:r['rejected']['no_compact_pair']+=1;continue
   avail=sorted(cands,key=lambda x:-x[0]);pairs=[];used=set()
   for _,x in avail:
    if set(x['seq'])&used:continue
    pairs.append(x);used.update(x['seq'])
    if len(pairs)==2:break
   choices.append(((len(pairs),g.role=='roof',avail[0][0],g.area),g,pairs))
  if not choices:continue
  _,g,pairs=max(choices,key=lambda x:x[0]);r.update(role=g.role,group=int(g.key),area=g.area,faces=g.faces.tolist(),tri=b.obj['tri_sha256']);tri=b.tri[g.faces]
  for j,pair in enumerate(pairs):
   tiles=[];pics=[];ratios=[]
   for i in pair['seq']:
    im,stamp=photo(i);pics.append(stamp);uv=A.project(cs[i],tri.reshape(-1,3))[0].reshape(-1,3,2);span=np.ptp(uv.reshape(-1,2),axis=0);width=int(np.ceil(span.max()*1.20));origin=np.floor((uv.max((0,1))+uv.min((0,1))-width)*.5).astype(int);M=np.array([[1.,0.,-origin[0]],[0.,1.,-origin[1]]])*(350/width);a=cv2.warpAffine(im,M,(350,350),borderValue=(64,64,64));mask=np.zeros((350,350),'u1')
    for face in uv:cv2.fillConvexPoly(mask,np.rint((face-origin)*350/width).astype('i4'),255)
    ratios.append(float((mask!=0).mean()));a[mask==0]=(a[mask==0]*.18+26).astype('u1');cs0,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(a,cs0,-1,(6,200,251),1,cv2.LINE_AA);tiles.append(a)
   fname=f'{s}_{b.id}_{j}.png';assert cv2.imwrite(str(p/fname),np.hstack(tiles));pair.update(file=fname,sha=sha(p/fname),frames=pics,fill=ratios);r['pairs'].append(pair)
 print(s,Counter(len(x['pairs'])for x in out.values()if x['site']==s),flush=True)
save(p/'manifest.json',out)
