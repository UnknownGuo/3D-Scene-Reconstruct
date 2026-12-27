from core import *
from photo import bundle,sensor,depth,ModelingImages
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np,cv2,math,hashlib,itertools
cv2.setNumThreads(1); X=Path(__file__).resolve().parents[1];P=X/'private';D=P/'slabs';D.mkdir(exist_ok=False);sid='reservoir';cams={t['name']:t for t in bundle(sid)[0]};jobs=defaultdict(list);rows=[];img=ModelingImages();q=np.load('water/out/reservoir/votes.npz');idx={tuple(z):i for i,z in enumerate(q['rc'])};w=load('water/out/reservoir/audit.json')
for reg,arm in [('water','A'),('complement','B')]:
 for r in load(P/reg/'records.json'):
  if r['id'].startswith('H'):continue
  for y,x in r['cells']:
   a=idx[y,x];xyz=[.5*x+.25,.5*y+.25,r['xyz'][2]];z=np.array([cams[h['name']]['C']for h in r['images']])-xyz;z/=np.linalg.norm(z,axis=1,keepdims=True);ang=min(math.degrees(math.acos(u@v))for u,v in itertools.combinations(z,2));entry=dict(id=f'{arm}_{y:03}_{x:03}',patch=r['id'],rc=[y,x],cohort=arm,xyz=xyz,images=[],min_deg=ang,depth_count=int(q['depth_ok'][a]),occluded=int(q['occluded'][a]),registration=sha(P/reg/'records.json'),scope_m=1.5,target_m=.5,view_count=3);rows.append(entry)
   for h in r['images']:jobs[h['name']].append((entry,h))
size=216;Y,Xg=np.indices((size,size),dtype='f8');offsets=np.stack(((Xg+.5-size*.5)*1.5/size,(size*.5-Y-.5)*1.5/size,np.zeros_like(Y)),-1);tiles=defaultdict(dict)
for name,views in jobs.items():
 cam=cams[name];raw,project,hs,label,f0,delta=sensor(sid,cam);ref=depth(cam);R,K,C=(cam[k]for k in ('R','K','C'));R=np.asarray(R);K=np.asarray(K);C=np.asarray(C);path,rgb,mv=img.get(cam)
 for t,old in views:
  assert old['sensor']==hs and old['mvs']==mv and old['depth']==cam['sha256'] and cam['role']=='modeling';xyz=np.asarray(t['xyz']);cx=R@(xyz-C);u=K@cx;u=u[:2]/u[2];ray=R.T@np.linalg.solve(K,[*u,1]);back=C+ray*((xyz[2]-C[2])/ray[2]);err=float(np.linalg.norm(back-xyz));z=float(ref[tuple(np.rint(u[::-1]).astype('i'))]);gap=(z-float(cx[2]))if z>0 else None
  pos=(offsets+xyz-C)@R.T;rx,ry=project(pos[:,:,0]/pos[:,:,2],pos[:,:,1]/pos[:,:,2]);ok=bool(pos[:,:,2].min()>0 and rx.min()>3 and ry.min()>3 and rx.max()<raw.shape[1]-4 and ry.max()<raw.shape[0]-4);assert ok
  im=cv2.remap(raw,(rx-.5).astype('f4'),(ry-.5).astype('f4'),cv2.INTER_CUBIC);mid=size//2;d=size//6;span=float(np.minimum(np.hypot(rx[mid+d,mid]-rx[mid-d,mid],ry[mid+d,mid]-ry[mid-d,mid]),np.hypot(rx[mid,mid+d]-rx[mid,mid-d],ry[mid,mid+d]-ry[mid,mid-d])))
  t['images'].append(dict(name=name,sensor=hs,ncc=old['ncc'],mvs=mv,role=cam['role'],uv=u.tolist(),depth=cam['sha256'],in_frame=ok,gap=gap,roundtrip=err,pixels=span));tiles[t['id']][name]=im
for t in rows:
 q=t['images'];t['depth_ok']=sum(x['gap'] is not None and abs(x['gap'])<.65 for x in q);t['valid']=bool(t['depth_ok']>=2 and not any(x['gap']!=None and x['gap']<=-.65 for x in q) and t['depth_count']>=2 and t['occluded']<2 and t['min_deg']>=10 and min(x['pixels']for x in q)>=8);t['file']=t['id']+'.png';pic=np.concatenate([tiles[t['id']][v['name']]for v in q],axis=1);assert cv2.imwrite(str(D/t['file']),pic);t['sha256']=sha(D/t['file'])
rows=sorted(rows,key=lambda q:(q['cohort'],hashlib.sha256(q['id'].encode()).hexdigest()));save(D/'records.json',rows);print('SLAB',len(rows),len(jobs),Counter((t['cohort'],t['valid'])for t in rows),Counter((t['cohort'],t['depth_ok']) for t in rows),flush=True)
