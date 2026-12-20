"""Per-cell water support. Exploratory estimates, never use levels of rejected domains."""
from vote3d import *
from scipy import ndimage as nd
def properties(r):
 x,X,y,Y=r
 return np.array([x,y]),(int((Y-y)*2),int((X-x)*2))
def count(g,shape,sel):
 return np.bincount(g[sel,1]*shape[1]+g[sel,0],minlength=np.prod(shape)).reshape(shape)
def planar(d,mp,dp,root,seg,xy,height,names):
 rec=pc.Reconstruction(str(d/'sparse'));ims={i.name:i for i in rec.images.values()}
 p=np.column_stack([xy,np.full(len(xy),height)])
 out=np.zeros((len(p),6),'u2')
 check(len(set(mp[n] for n in names))==len(names),'duplicate frames')
 for n in names:
  f=frame(ims[n]);uv,z,ok=project(p,f)
  idx=np.flatnonzero(ok&(z>0)&((f[2][2]-height)>np.linalg.norm(p-f[2],axis=1)*.22))
  if not len(idx):continue
  x,y=uv[idx].astype(int).T;w,h=f[-2:]
  D=depth(dp/(n+'.geometric.bin'))[y,x];surface=(D>0)&(D<z[idx]-.6)
  a,_,b=frame_data(root,n,(h,w),seg)
  aux=b[:,y*b.shape[1]//h,x*b.shape[2]//w];direct=(a[y,x]&32)>0;vote=direct|(aux[5]>=140)
  clash=(aux[0]>=180)|(aux[6]>=180)|((a[y,x]&64)>0)
  out[idx]+=np.column_stack([~surface,vote&~surface&~clash,clash&~surface,surface,direct&~surface,((aux[5]>=140)&~surface)])
 return out
def eligible(view,hit,conflict):
 return (hit>=2)&(hit*2>=view)&(conflict<2)
def estimate(s,mode='legacy_masks',batch='rc5-dev'):
 root=work(s,batch);out=root/mode;d,mp,c,dp=dense(s,root)
 v=np.load(out/'votes.npz');names=v['names'];p=v['xyz'];x,X,y,Y=rect(s);o,shape=properties(rect(s));g=grid(p[:,:2],o)
 seg=base(s)/'t07_r4/seg' if mode=='legacy_masks' and batch=='rc5-dev' else root/'seg'
 pp=cloud_xyz(c);pp=pp[roi(pp,[x-5,X+5,y-5,Y+5])]
 z=pp[:,2];l,u=np.percentile(z,[1,60]);hist,edges=np.histogram(z[(z>=l)&(z<=u)],bins=60);k=hist.argmax();peak=edges[k:k+2].mean()
 W=pp[abs(z-peak)<.45];a=grid(W[:,:2],o-5,1)
 dom,num=nd.label(count(a,(shape[0]//2+10,shape[1]//2+10),slice(None))>0,np.ones((3,3)))
 ids=dom[a[:,1],a[:,0]]
 field=dom[5:-5,5:-5].repeat(2,0).repeat(2,1)
 idx=np.indices(shape);xy=o+(np.column_stack([idx[1].ravel(),idx[0].ravel()])+.5)*.5
 solid=count(g,shape,np.isin(v['lab'],[1,7])&((v['aux']==1)|(v['lab']==7)))>=2
 result=np.zeros(shape,'u1');body=np.zeros(shape,'i4');levels=np.full(shape,np.nan,'f');reports=[];diag={}
 for k in np.argsort(-np.bincount(dom.ravel())):
  if k==0 or (dom==k).sum()<200:continue
  q=W[ids==k];h=np.median(q[:,2]);domain=field==k
  if not domain.any():continue
  rr=planar(d,mp,dp,root,seg,xy,h,names).reshape(*shape,6)
  view,yes,clash,occ,basehit,b0=rr.transpose(2,0,1)
  diag['projection_'+str(k)]=rr
  land=count(g,shape,(p[:,2]>h+.55)&(v['aux']!=3))>=3
  measured=count(g,shape,abs(p[:,2]-h)<.45)>=2
  ok=eligible(view,yes,clash)&~solid&~land
  fraction=(ok&domain).sum()/domain.sum()
  seed=ok&domain&measured
  a0=np.column_stack([q[:,:2]-q[:,:2].mean(0),np.ones(len(q))])
  co=np.linalg.lstsq(a0,q[:,2],rcond=None)[0]
  target=ok&~(body>0)
  labels,nc=nd.label(target)
  counts=np.bincount(labels[seed],minlength=nc+1);counts[0]=0
  supported=(counts[labels]>=12)&(fraction>=.30)
  # Require contact on distinct edges, no borrowed elevation for unmeasured patches.
  border=nd.binary_dilation(~supported)&supported&measured
  yx=np.argwhere(border);vals=[]
  if len(yx):
   cy,cx=yx.mean(0);m=border[g[:,1],g[:,0]]&(abs(p[:,2]-h)<.45)
   sectors=(np.arctan2(g[:,1]-cy,g[:,0]-cx)*4/np.pi).astype(int)
   for j in np.unique(sectors[m]):
    z0=p[m&(sectors==j),2]
    if len(z0)>=12:vals.append(float(np.median(z0)))
  trusted=len(vals)>=3 and np.ptp(vals)<=.45
  if not trusted:supported[:]=False
  result[supported]=2;result[supported&measured]=1;body[supported]=k
  if trusted:levels[supported]=np.median(vals)
  reports.append(dict(id=k,area1m=(dom==k).sum(),points=len(q),candidate_z=h,tilt_m_per_100=co[:2]*100,mad=np.median(abs(q[:,2]-h)),detrended_mad=np.median(abs(q[:,2]-a0@co)),coverage=fraction,margin=fraction-.3,original_support_fraction=np.mean(basehit[domain]>=2),b0_fraction=np.mean(b0[domain]>=2),views=quant(view[domain]),votes=quant(yes[domain]),shore_proxies=vals,accepted_cells=supported.sum(),height_inferred=trusted))
 rep=dict(mode=mode,bodies=reports,level_source='plane-edge sectors, independent shore confirmation pending',water_counts=np.bincount(result.ravel(),minlength=3))
 if batch=='rc5-dev':
  b=np.load(base(s)/'t08_fused_raster.npz');old=b['raster'];zero=(old==1)&(b['votes']==0)
  padded=np.pad(result,((0,old.shape[0]-shape[0]),(0,old.shape[1]-shape[1])))
  rep.update(legacy_zero=zero.sum(),zero_to=np.bincount(padded[zero],minlength=3),legacy_placeholder_to=np.bincount(padded[old==4],minlength=3))
  diag.update(old=old,old_zero=zero,new_domain=padded)
 np.savez_compressed(out/'water.npz',src=result,body=body,z=levels,domains=field,**diag)
 save(out/'water.json',rep);print(s,rep['water_counts'],[(i['area1m'],round(i['coverage'],3),i['accepted_cells']) for i in reports],flush=True)
if __name__=='__main__':
 for site in sys.argv[2:] or SITES:estimate(site,sys.argv[1])
