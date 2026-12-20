"""Second development hypothesis: a separate local low band per distinct multiview water patch."""
from t08_fuse import *
def refine(s,mode,batch='rc5-dev'):
 root=work(s,batch);out=root/mode;d,mp,c,dp=dense(s,root)
 v=np.load(out/'votes.npz');names=v['names'];p=v['xyz'];o,shape=properties(rect(s));g=grid(p[:,:2],o)
 seg=base(s)/'t07_r4/seg' if mode=='legacy_masks' and batch=='rc5-dev' else root/'seg'
 w=dict(np.load(out/'water.npz'));src=w['src'];z=w['z'];body=w['body'];rep=[]
 idx=np.indices(shape);xy=o+(np.column_stack([idx[1].ravel(),idx[0].ravel()])+.5)*.5
 mask=(v['aux']==6)&(v['an']>=2);seen=count(g,shape,mask)>=2
 proj,nn=nd.label(nd.binary_dilation(seen,iterations=3));gid=proj[g[:,1],g[:,0]]
 for j in np.argsort(-np.bincount(proj.ravel())):
  if not j:continue
  patch=(proj==j);test=patch&seen
  if test.sum()<80 or (src[test]>0).mean()>.3:continue
  q=p[mask&(gid==j)];h=np.median(q[:,2]);valid=q[abs(q[:,2]-h)<.45]
  if len(valid)<.5*len(q):continue
  h=np.median(valid[:,2]);id0=1000000+j
  ext=nd.binary_dilation(patch,iterations=18);ix=np.flatnonzero(ext)
  r=planar(d,mp,dp,root,seg,xy[ix],h,names);view,hit,clash=r[:,:3].T
  can=np.zeros(shape,bool);can.flat[ix]=eligible(view,hit,clash)
  land=count(g,shape,(p[:,2]>h+.55)&(v['aux']!=3))>=3
  use=can&~land&(src==0);meas=count(g,shape,abs(p[:,2]-h)<.45)>=2
  ids,n=nd.label(use);good=np.bincount(ids[meas&test],minlength=n+1);good[0]=0
  sel=good[ids]>=12;frac=use[test].mean()
  ring=nd.binary_dilation(~sel)&sel&meas
  iy,ix2=np.where(test);edges=ring[g[:,1],g[:,0]]&(abs(p[:,2]-h)<.45)
  sector=np.floor(np.arctan2(g[:,1]-iy.mean(),g[:,0]-ix2.mean())*4/np.pi).astype(int)
  levels=[np.median(p[edges&(sector==i),2]) for i in np.unique(sector[edges]) if (edges&(sector==i)).sum()>=12]
  ok=frac>=.30 and len(levels)>=3 and np.ptp(levels)<=.45
  A=np.c_[valid[:,:2]-valid[:,:2].mean(0),np.ones(len(valid))]
  slope=np.linalg.lstsq(A,valid[:,2],rcond=None)[0]
  if ok:
   src[sel]=2;src[meas&sel]=1;body[sel]=id0;z[sel]=np.median(levels)
  rep.append(dict(id=id0,points=len(q),local_band=len(valid),height=h,edges=levels,slope_m_per100=slope[:2]*100,coverage=frac,accepted=sel.sum() if ok else 0))
  w['local_'+str(j)]=np.column_stack([ix,r])
 for k in list(w):
  if k.startswith('old') or k=='new_domain':del w[k]
 np.savez_compressed(out/'surface.npz',**w)
 report=dict(bodies=rep,water=np.bincount(src.ravel(),minlength=3))
 if batch=='rc5-dev':
  old=np.load(out/'water.npz');target=np.pad(src,((0,1),(0,1)))
  report.update(transition={k:np.bincount(target[old['old']==k],minlength=3) for k in [1,2,4]},zero_to=np.bincount(target[old['old_zero']],minlength=3))
 save(out/'surface.json',report)
 print(s,report['water'],[(round(float(i['height']),2),round(i['coverage'],2),i['accepted']) for i in rep],flush=True)
if __name__=='__main__':
 for site in sys.argv[2:] or SITES:refine(site,sys.argv[1])
