"""Reproject registered geometric depth into the frozen grid, at most one vote per frame per cell."""
from core import *
def survey(s):
 d,mp,c,dp,fs=geo(s);out=folder(s);o,shape=properties(rect(s));sz=int(np.prod(shape))
 chk=load(work(s)/'dev_input.json')['dense']
 zstack=np.full((len(mp),sz),np.nan,'f');rgb=np.zeros((sz,3));aux=np.zeros((sz,7));dev=set(load(work(s)/'split.json')['dev']+load(work(s)/'split.json')['extra'])
 for j,(n,f) in enumerate(fs.items()):
  R,t,C,K,w,h=f;file=d/'images'/n;check(sha(file)==chk[n],'image')
  D=depth(dp/(n+'.geometric.bin'));a=np.load(work(s)/'aux'/(Path(n).stem+'.npz'));check(str(a['input_sha'])==chk[n],'aux input');v=a['p'];pic=np.asarray(Image.open(file))
  y,x=np.where(D[j%3::3,(j//3)%3::3]>0);y=3*y+j%3;x=3*x+(j//3)%3
  rays=(np.column_stack((x+.5,y+.5,np.ones(len(x))))@np.linalg.inv(K).T)@R
  p=C+rays*D[y,x,None];sel=roi(p,rect(s))&(rays[:,2]<-.22);p=p[sel];x=x[sel];y=y[sel]
  g=grid(p[:,:2],o);k=g[:,1]*shape[1]+g[:,0];u,cnt=np.unique(k,return_counts=True)
  zstack[j,u]=np.bincount(k,p[:,2],minlength=sz)[u]/cnt
  A=v[:,y*v.shape[1]//h,x*v.shape[2]//w].T
  for vals,tgt in [(pic[y,x],rgb),(A,aux)]:
   for i in range(vals.shape[1]):tgt[u,i]+=np.bincount(k,vals[:,i],minlength=sz)[u]/cnt
 cnt=np.isfinite(zstack).sum(0);den=np.maximum(cnt,1)[:,None]
 rgb=clip8(rgb/den).reshape(*shape,3);aux=clip8(aux/den).reshape(*shape,7)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  lo,mid,hi=np.nanpercentile(zstack,[20,50,80],axis=0).reshape(3,*shape).astype('f')
 agree=(abs(zstack-mid.ravel())<=.55).sum(0).reshape(shape)
 v=np.load(work(s)/'legacy_masks/votes.npz');p=v['xyz'];a=v['aux'];b=v['lab']
 k=grid(p[:,:2],o);k=k[:,1]*shape[1]+k[:,0];num=np.bincount(k,minlength=sz).reshape(shape)
 colors=PlyData.read(c)['vertex'];ii=v['indices'];check(np.allclose(colors['x'][ii],p[:,0]),'colors linkage')
 fused=np.stack([np.bincount(k,colors[q][ii],minlength=sz).reshape(shape)/np.maximum(num,1) for q in ('red','green','blue')],axis=2)
 rgb[num>0]=clip8(fused[num>0])
 fm=np.stack([heights(k,q,p[:,2],shape) for q in [.15,.5,.85]])
 vote=np.stack([np.bincount(k[(a==q)|(b==q)],minlength=sz).reshape(shape)/np.maximum(num,1) for q in range(1,8)],2).astype('f')
 cnt=cnt.reshape(shape);e=ndi.binary_closing((cnt>=2)|(num>0),disk(6),border_value=0)|((cnt>=2)|(num>0));e=keep(e,24)
 z=np.where(num>=2,fm[1],mid)
 color=cv2.applyColorMap(clip8((np.nan_to_num(z)-np.nanpercentile(z,5))*240/max(2,np.nanpercentile(z,96)-np.nanpercentile(z,5))),cv2.COLORMAP_TURBO)[:,:,::-1]
 color[~np.isfinite(z)]=0
 img(out/'survey.png',np.concatenate([rgb,color,np.stack([aux[:,:,0],aux[:,:,2],aux[:,:,5]],axis=2)],axis=1))
 np.savez_compressed(out/'grid.npz',f=fm,num=num,cnt=cnt,agree=agree,rgb=rgb,aux=aux,lo=lo,hi=hi,mid=mid,vote=vote,e=e)
 np.savez_compressed(out/'depth.npz',names=list(fs),z=zstack.reshape(-1,*shape))
 save(out/'grid.json',dict(extent=rect(s),n=sz,frames=len(fs),E=e.sum(),two_depth=(cnt>=2).sum(),fused=(num>0).sum(),valid=(agree>=2).sum(),grid=sha(out/'grid.npz')))
 print(s,load(out/'grid.json'))
if __name__=='__main__':
 for s in sites:survey(s)
