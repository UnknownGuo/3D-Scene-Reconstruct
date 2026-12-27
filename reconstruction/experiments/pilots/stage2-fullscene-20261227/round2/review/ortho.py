from core import *
import cv2,sys,math,shapely as sh
from observations import geometry,depth
from rtmodel import readmesh,FACETS
from scipy import ndimage as nd
cv2.setNumThreads(1)
def cases():
 for a in load('arch/welded_skylights.json'):
  if load(Path('arch/out',a['site'],'buildings',a['id']+'.json'))['prior']['category']=='roof_metal':yield a

def base(r):
 d=Path('../integrated',r['site'],'rt');m=load(d/'manifest.json');row=next(x for x in m['objects'] if x['id']==r['id']);v,f=readmesh(d/row['mesh']);v=v.astype('f8');tri=v[f];bank=np.memmap(d/'faces.bin',mode='r',dtype=FACETS,offset=row['face_start']*FACETS.itemsize,shape=(len(f),));roofs=np.isin(bank['role'],[m['roles'].index('roof'),m['roles'].index('skylight')]);return tri,roofs

def ortho(r,span=0.04):
 tri,roof=base(r);sel=tri[r['faces']].reshape(-1,3);lo=sel.min(0)[:2]-3;hi=sel.max(0)[:2]+3;W,H=np.ceil((hi-lo)/span).astype(int);Y,X=np.indices((H,W));idx=np.full((H,W),-1);Z=np.full((H,W),-np.inf);t=(tri[:,:,:2]-lo)/span
 for i in np.where(roof&(t.min(1)<[W,H]).all(1)&(t.max(1)>0).all(1))[0]:
  a,b,c=t[i];u=np.stack([b-a,c-a]);
  if np.linalg.det(u)<1.e-7:continue
  x,y=np.maximum(0,np.floor(t[i].min(0)).astype(int));xx,yy=np.ceil(t[i].max(0)).astype(int);slc=np.s_[y:yy+1,x:xx+1];uv=(np.stack((X[slc],Y[slc]),-1)-a)@np.linalg.inv(u);z0,z1,z2=tri[i,:,2];z=z0+uv@[z1-z0,z2-z0];hit=(uv.min(2)>-1e-7)&(uv.sum(2)<=1.0000001)&(z>Z[slc]);idx[slc][hit]=i;Z[slc][hit]=z[hit]
 I=idx>=0;p=np.c_[X[I]*span+lo[0],Y[I]*span+lo[1],Z[I]];cs=geometry(r['site']);votes=[];imgs=[];cameras=[]
 for c in r['views']:
  cam=cs[c['seq']];req(c['role']==cam['role']=='modeling' and c['camera']==cam['name'] and sha(c['original'])==c['photo_sha256']and c['depth_sha256']==cam['sha256'],'image drift');img=cv2.imread(c['original'],cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);D=depth(cam);h,w=D.shape;A=(p-cam['C'])@(cam['K']@cam['R']).T;x,y=np.rint(A[:,:2]/A[:,2:]).astype(int).T;valid=(x>0)&(x<w-1)&(y>0)&(y<h-1)&(A[:,2]>1);x=x.clip(0,w-1);y=y.clip(0,h-1);good=valid&(abs(D[y,x]-A[:,2])<=.35);pix=img[y,x];b,g,r0=pix.astype(float).T;cool=(b>1.06*r0)&(g>r0)&(b>45);gold=(r0>b*1.23)&(g>b*1.19)&(g>52);cls=np.zeros((H,W),'i1');cls[I]=np.where(good,cool.astype('i1')-gold.astype('i1'),0);votes.append(cls);view=np.zeros((H,W,3),'u1');view[I]=pix*valid[:,None];imgs.append(view);cameras.append(cam['C'])
 a=np.stack(votes);blue=(a>0).sum(0);gold=(a<0).sum(0);prior=np.isin(idx,r['faces']);mask=(blue>=2)&(blue>gold);other=(gold>=2)&(gold>blue);bgr=np.median(imgs,axis=0).astype('u1');bgr[mask]=[180,120,40];bgr[other]=[20,221,246];bgr[nd.binary_dilation(prior)^prior]=[20,20,220];return dict(span=span,Z=Z,idx=idx,lo=lo,prior=prior,votes=a,blue=mask,gold=other,bgr=bgr,cams=np.array(cameras))
if __name__=='__main__':
 root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
 for r in cases():
  t=ortho(r);p=root/r['id'];np.savez_compressed(str(p)+'.npz',**t);cv2.imwrite(str(p)+'.png',t['bgr'][::-1]);print(r['id'],[(k,t[k].sum()*.04**2)for k in ('prior','blue','gold')]);mask=t['blue'];a=nd.binary_closing(mask,iterations=6);labels,n=nd.label(a);bound=np.bincount(labels[t['prior']],minlength=n+1);part=labels==(1+np.argmax(bound[1:]));curves=cv2.findContours(part.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0];c=max(curves,key=cv2.contourArea);hull=cv2.convexHull(c);print(round(part.sum()*.04**2,2),round(cv2.contourArea(hull)*.04**2,2),cv2.approxPolyDP(hull,6,True).reshape(-1,2).tolist());
