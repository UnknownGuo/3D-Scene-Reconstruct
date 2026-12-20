"""Freeze development footprint and surface independent of downstream object tuning."""
from core import *
def grade(data):
 f,mid,cnt,num,agree=[data[k] for k in ['f','mid','cnt','num','agree']]
 valid=(num>=2)|(agree>=2)
 z=np.where(num>=2,f[1],mid)
 # Remove isolated, inconsistent negative depth before any grey opening.
 clean=valid&(z>np.nanpercentile(z[num>=2],.3)-2)
 z0=extend(z,clean)
 clean&=(z0>ndi.median_filter(z0,5)-1.3)
 z0=extend(z,clean)
 trend=ndi.percentile_filter(z0,23,size=5)
 for r in [7,15,29,51,81]:
  opened=ndi.grey_opening(trend,size=(r,r))
  bad=(trend-opened>min(.34+.033*r,1.85))
  trend=np.where(bad,opened,trend)
 trend=ndi.gaussian_filter(trend,2.)
 return z,clean,trend
def plane(s):
 out=folder(s);data=dict(np.load(out/'grid.npz'));d,mp,cloud,dp,fs=geo(s);o,shape=properties(rect(s))
 z,g,baseZ=grade(data);xyz=np.c_[cellxy(np.ones(shape,bool),o),baseZ.ravel()]
 N=len(xyz);votes=np.zeros((N,8),'u2');aux=np.zeros((N,7),'f');rgb=np.zeros((N,3),'f');best=np.zeros(N,'f');dep=np.full((len(mp),N),np.nan,'f')
 for j,(n,f) in enumerate(fs.items()):
  uv,t,ok=project(xyz,f);slope=(f[2][2]-xyz[:,2])/np.linalg.norm(f[2]-xyz,axis=1)
  ii=np.flatnonzero(ok&(slope>.43))
  if not len(ii):continue
  x,y=uv[ii].astype(int).T;v=depth(dp/(n+'.geometric.bin'))[y,x]
  votes[ii,0]+=1
  dv=t[ii]-v;front=(v>0)&(dv>1.15)
  votes[ii[front],1]+=1
  use=~front;ix=ii[use];y=y[use];x=x[use];v=v[use];dv=dv[use]
  good=(v>0)&(abs(dv)<1.15)
  votes[ix,2]+=1;votes[ix[good],3]+=1
  if len(ix)==0:continue
  pic=np.asarray(Image.open(d/'images'/n));p=np.load(work(s)/'aux'/(Path(n).stem+'.npz'))['p']
  det=masks(pic.shape[:2],dets(s,n));a=p[:,y*128//pic.shape[0],x*128//pic.shape[1]].T
  aux[ix]+=a
  mc=det[y,x]
  water=(a[:,5]>=140)|((mc&32)>0)
  conflict=(a[:,0]>160)|((mc&64)>0)|(a[:,6]>150)
  votes[ix[water&~conflict],4]+=1;votes[ix[conflict],5]+=1
  votes[ix[(mc&32)>0],6]+=1;votes[ix[a[:,5]>=140],7]+=1
  w=slope[ix]+.4*good;sel=w>best[ix];rgb[ix[sel]]=pic[y[sel],x[sel]];best[ix[sel]]=w[sel]
  dep[j,ix[good]]=xyz[ix[good],2]+dv[good]*(f[2][2]-xyz[ix[good],2])/t[ix[good]]
 aux=clip8(aux/np.maximum(1,votes[:,2,None])).reshape(*shape,7)
 rgb=clip8(rgb).reshape(*shape,3);vv=votes.reshape(*shape,8)
 v,occ,vis,n,water,conf,sam,ade=vv.transpose(2,0,1)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  zl=np.nanmedian(dep,axis=0).reshape(shape)
 distance=ndi.distance_transform_edt(~g)*.5
 # No invented exterior. Preserve original ROI as primary denominator.
 e=keep(((v>=2)&(distance<=6))|data['e']|((vis>=2)&(water>=2)&(water>=.5*vis)),40)
 e=ndi.binary_fill_holes(e)
 img(out/'ground.png',np.concatenate([rgb,np.stack([aux[:,:,0],np.maximum(aux[:,:,2],aux[:,:,3]),aux[:,:,5]],2),np.stack([np.minimum(255,conf*35),e*115+np.minimum(n*15,140),np.minimum(water*50,255)],2)],1))
 np.savez_compressed(out/'plane.npz',z=z,good=g,grade=baseZ,e=e,v=vv,aux=aux,rgb=rgb,zl=zl,dist=distance)
 q=dict(cells=e.size,area=int(e.sum()),seed=int(data['e'].sum()),plane=sha(out/'plane.npz'),grid=sha(out/'grid.npz'),e_sha=hashlib.sha256(e.tobytes()).hexdigest(),views=list(fs),height_m=np.percentile(baseZ,[1,25,75,99]))
 save(out/'domain.json',q);print(s,q['area'],q['height_m'])
if __name__=='__main__':
 for s in sites:plane(s)
