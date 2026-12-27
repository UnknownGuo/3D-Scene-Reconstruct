"""Read-only D5 water evidence. Target at measured water plane, not old spike top."""
from core import *
from photo import bundle,sensor,ModelingImages,depth
from scipy import ndimage as nd
from itertools import combinations
from functools import lru_cache
import cv2, math, collections
cv2.setNumThreads(1)
root=Path(__file__).resolve().parents[1]/'private'/'complement';root.mkdir(parents=True,exist_ok=True)
s='reservoir';d=Path('water/out',s);a=load(d/'audit.json');b=np.load(P/'revision2/terrain/sample'/f'{s}.npz');wet=b['m']==list(b['materials']).index('water');h=b['corners'].mean(-1);org=b['bounds'][:2];step=float(b['step']);rec=[]
def add(tag,cells,z):
 pts=np.asarray(cells);point=pts[np.argmin(np.linalg.norm(pts-pts.mean(0),axis=1))];xy=org+(point[::-1]+.5)*step
 assert wet[tuple(point)];rec.append(dict(id=tag,cells=pts.tolist(),xyz=[*xy,float(z)],images=[]))
for j,ob in enumerate(a['rescanned_previous']):add(f'H{j:02}',ob['cells'],ob['wl'])
x=np.load(d/'votes.npz');rc=x['rc'];assert np.array_equal(rc,np.argwhere(wet));g0=x['ids']>=0;r,g,b=np.moveaxis(x['rgb'].astype(float),-1,0);valid=nd.distance_transform_edt(wet)[wet]>2.5
for kind,hits in [('floating_vegetation',(g-r>8)&(g-b>9)&((2*g-r-b)>a['green_threshold'])&(x['tex']>4.5)&(g>52)&g0),('shoal',(r>b+23)&(r>g+5)&(g>b+7)&(x['tex']>3)&(r>90)&g0)]:
 m=valid&(hits.sum(1)>=3)&(hits.sum(1)>=.66*g0.sum(1))&(x['occluded']<2);assert int(m.sum())==a['spectral_candidates'][kind];mask=np.zeros(wet.shape,'?');mask[wet]=m
 if kind=='floating_vegetation':
  for i,c in enumerate(rc[m]):add(f'G{i:02}',[c],h[tuple(c)])
 else:
  lab,n=nd.label(mask)
  for t in a['patches']:
   groups=[q for i in range(1,n+1) for q in [np.argwhere(lab==i)] if len(q)==t['cells'] and np.linalg.norm(org+(q.mean(0)[::-1]+.5)*step-t['xy'])<.0001];assert len(groups)==1;add(t['id'],groups[0],t['water_z'])
rec=[t for t in rec if not t['id'].startswith('H')];reserved={t['id']:{u['name']for u in t['images']}for t in load(root.parent/'water/records.json')};cams=bundle(s)[0];C,R,K,dim=[np.stack([c[k]for c in cams])for k in ['C','R','K','shape']];img=ModelingImages();cached=lru_cache(8)(lambda i:depth(cams[i]));jobs=collections.defaultdict(list)
for t in rec:
 dr=C-t['xyz'];norm=np.linalg.norm(dr,axis=1);u=dr/norm[:,None];q=np.einsum('nij,nj->ni',R,-dr);uv=np.einsum('nij,nj->ni',K,q);uv=uv[:,:2]/np.maximum(1.e-4,uv[:,2,None]);span=np.clip(np.round(K[:,0,0]*5.2/norm*.5),42,141).astype('i');ok=(q[:,2]>0)&(u[:,2]>.45)&(np.minimum(uv,dim[:,::-1]-uv)>span[:,None]+4).all(1);score=K[:,0,0]/norm*u[:,2];sel=[];pool=[]
 for i in np.argsort(-score*ok):
  if not ok[i] or cams[i]['name'] in reserved[t['id']]:continue
  X,Y=np.round(uv[i]).astype('i');z=float(cached(int(i))[Y,X]);gap=z-q[i,2] if z>0 else None;rate=score[i]*(.14 if gap!=None and gap<-.65 else 1.);pool.append((rate,int(i),gap))
  if len(pool)>=20:break
 for rate,i,gap in sorted(pool,reverse=True):
  if gap is not None and gap<=-.65:continue
  if any(u[j]@u[i]>math.cos(math.radians(13))for j in sel):continue
  sel.append(i);t['images'].append(None);jobs[i].append((t,len(sel)-1,uv[i],int(span[i]),gap))
  if len(sel)==3:break
 assert len(sel)>=2,(t['id'],len(sel));t['view_count']=len(sel);t['min_deg']=min(math.degrees(math.acos(u[i]@u[j]))for i,j in combinations(sel,2));t['has_three']=len(sel)==3
canv={t['id']:np.zeros((512,1536,3),'u1')for t in rec};
for i in sorted(jobs):
 cam=cams[i];path,rgb,checksum=img.get(cam);raw,project,hs,label,f0,delta=sensor(s,cam);k=K[i]
 for t,l,uv,half,gap in jobs[i]:
  X,Y=np.rint(uv).astype('i');yy,xx=np.indices((512,512),dtype='f4');x=(X-half+(xx+.5)*(2*half)/512-k[0,2])/k[0,0];y=(Y-half+(yy+.5)*(2*half)/512-k[1,2])/k[1,1];rx,ry=project(x,y);assert rx.min()>=.5 and ry.min()>=.5 and rx.max()<raw.shape[1]-.5 and ry.max()<raw.shape[0]-.5
  im=cv2.remap(raw,(rx-.5).astype('f4'),(ry-.5).astype('f4'),cv2.INTER_LANCZOS4);small=cv2.resize(im,(2*half,2*half),interpolation=cv2.INTER_AREA);ref=rgb[Y-half:Y+half,X-half:X+half,::-1];A,B=(cv2.GaussianBlur(cv2.cvtColor(j,cv2.COLOR_BGR2GRAY),(5,5),1).ravel() for j in [small,ref]);ncc=float(np.corrcoef(A,B)[0,1]);t['images'][l]=dict(name=cam['name'],role=cam['role'],mvs=checksum,sensor=hs,depth=cam['sha256'],uv=uv.tolist(),half=half,ncc=ncc,depth_minus_target_m=gap,view=cam['sequence']);canv[t['id']][:,l*512:l*512+512]=im
for t in rec:
 t['file']=t['id']+'.png';p=root/t['file'];assert cv2.imwrite(str(p),canv[t['id']]);t['sha256']=sha(p)
save(root/'records.json',rec);print(len(rec),len(jobs),'min_ncc',min(x['ncc']for t in rec for x in t['images']),min(t['min_deg']for t in rec))
